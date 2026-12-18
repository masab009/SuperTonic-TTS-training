#!/usr/bin/env bash
# End-to-end SupertonicTTS pipeline: data -> (port) -> tokenizer -> stage 1 -> stage 2 -> stage 3 -> samples.
# Every stage is resumable and idempotent: re-running a stage continues from its newest checkpoint
# (--resume auto) and a finished stage (ckpt_final.pt present) is skipped. That is what makes it
# safe to re-run the whole notebook after a Colab disconnect.
#
#   bash training/scripts/train_pipeline.sh <stage> [<stage> ...]
#
# stages: data model port tokenizer stage1 recon stage2 eval stage3 synth status all
#   all = data model port tokenizer stage1 recon stage2 eval stage3 synth   (finetune)
#         data tokenizer stage1 recon stage2 eval stage3 synth              (scratch)
#
# MODE=finetune (default): warm-start from Supertone/supertonic-3's public ONNX weights
#   (pretrained decoder frozen; new encoder trained to match it; text-to-latent and duration
#   predictor fine-tuned). Far cheaper than scratch and the right choice on a Colab budget.
# MODE=scratch: everything from random init (paper: 1.5M + 700k + 3k steps on 4 GPUs).
#
# Every setting below is an environment variable with a default; override any of them, e.g.
#   MODE=scratch CONFIG= S1_STEPS=200000 bash training/scripts/train_pipeline.sh stage1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PARENT="${REPO_PARENT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"   # the directory that contains training/
cd "$REPO_PARENT"
PY="${PY:-python}"

MODE="${MODE:-finetune}"
LANG_CODE="${LANG_CODE:-ur}"

# --- data ---
HF_DATASET="${HF_DATASET:-kaab4321/UrduTTS}"
HF_TRAIN_PATTERN="${HF_TRAIN_PATTERN:-train/*.arrow}"
HF_EVAL_PATTERN="${HF_EVAL_PATTERN:-eval/*.arrow}"
TEXT_COLUMN="${TEXT_COLUMN:-transcription}"
AUDIO_COLUMN="${AUDIO_COLUMN:-audio}"
TRAIN_SHARDS="${TRAIN_SHARDS:-0}"          # 0 = every train shard
N_EVAL="${N_EVAL:-64}"
DATA_DIR="${DATA_DIR:-$REPO_PARENT/data/urdutts}"
MIN_SECONDS="${MIN_SECONDS:-0.5}"
MAX_AUDIO_SECONDS="${MAX_AUDIO_SECONDS:-15}"   # clips longer than this are dropped at prep time

# --- model / outputs ---
MODEL_REPO="${MODEL_REPO:-Supertone/supertonic-3}"
MODEL_DIR="${MODEL_DIR:-$REPO_PARENT/supertonic-3}"
CONFIG="${CONFIG-$MODEL_DIR/onnx/tts.json}"    # set CONFIG= (empty) for the paper's smaller 44M config
RUNS="${RUNS:-$REPO_PARENT/runs}"
RUN_TAG="${RUN_TAG:-}"   # e.g. v2: stage 1-3 and samples go to ae_finetune_v2/... so an earlier run stays untouched
SUFFIX="${RUN_TAG:+_$RUN_TAG}"
PORTED="$RUNS/ported"
AE_DIR="$RUNS/ae_$MODE$SUFFIX"
TTL_DIR="$RUNS/ttl_$MODE$SUFFIX"
DP_DIR="$RUNS/dp_$MODE$SUFFIX"
TOKENIZER="$RUNS/tokenizer_${LANG_CODE}_${MODE}.json"
SAMPLES="$RUNS/samples_$MODE$SUFFIX"

# --- compute ---
NUM_WORKERS="${NUM_WORKERS:-8}"
KEEP_LAST="${KEEP_LAST:-2}"
S1_PRECISION="${S1_PRECISION:-fp32}"   # GAN stage: TF32 is on regardless; bf16 is opt-in
PRECISION="${PRECISION:-bf16}"         # stages 2/3

if [[ "$MODE" == "finetune" ]]; then
  S1_STEPS="${S1_STEPS:-30000}"; S2_STEPS="${S2_STEPS:-60000}"; S3_STEPS="${S3_STEPS:-3000}"
else
  S1_STEPS="${S1_STEPS:-1500000}"; S2_STEPS="${S2_STEPS:-700000}"; S3_STEPS="${S3_STEPS:-3000}"
fi
S1_BATCH="${S1_BATCH:-32}"
S1_CONTINUE_FROM="${S1_CONTINUE_FROM:-}"   # e.g. $RUNS/ae_finetune/ckpt_final.pt: keep training a finished stage 1 in $AE_DIR
S1_BAND_LIMIT_HZ="${S1_BAND_LIMIT_HZ:-}"   # e.g. 16000 for data with nothing above 16 kHz (MP3-sourced)
S1_CKPT_EVERY="${S1_CKPT_EVERY:-2000}"
S2_BATCH_SECONDS="${S2_BATCH_SECONDS:-120}"   # padded seconds of audio per step (x n_batch_expand=6 inside)
S2_MAX_BATCH="${S2_MAX_BATCH:-48}"
S2_LR="${S2_LR:-5e-4}"
S2_LR_HALVE_EVERY="${S2_LR_HALVE_EVERY:-300000}"
S2_CKPT_EVERY="${S2_CKPT_EVERY:-2000}"
S3_BATCH_SECONDS="${S3_BATCH_SECONDS:-400}"
S3_MAX_BATCH="${S3_MAX_BATCH:-128}"
S3_CKPT_EVERY="${S3_CKPT_EVERY:-500}"
EVAL_N="${EVAL_N:-6}"

CONFIG_ARGS=()
[[ -n "$CONFIG" ]] && CONFIG_ARGS=(--config "$CONFIG")

log() { printf '\n=== [%s] %s ===\n' "$(date -u +%H:%M:%S)" "$*"; }

latest_ckpt() {  # newest checkpoint in a run dir: ckpt_final.pt, else the highest ckpt_<step>.pt
  local dir="$1"
  if [[ -f "$dir/ckpt_final.pt" ]]; then echo "$dir/ckpt_final.pt"; return; fi
  ls "$dir"/ckpt_*.pt 2>/dev/null | sed -E 's/.*ckpt_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}

require() { [[ -e "$1" ]] || { echo "missing $1 -- run the '$2' stage first" >&2; exit 1; }; }

stage_data() {
  log "data: $HF_DATASET -> $DATA_DIR"
  "$PY" -m training.prepare_data --hf_repo "$HF_DATASET" --hf_pattern "$HF_TRAIN_PATTERN" \
    --max_shards "$TRAIN_SHARDS" --audio_column "$AUDIO_COLUMN" --text_column "$TEXT_COLUMN" \
    --lang "$LANG_CODE" --out_dir "$DATA_DIR" --name train \
    --min_seconds "$MIN_SECONDS" --max_seconds "$MAX_AUDIO_SECONDS"
  "$PY" -m training.prepare_data --hf_repo "$HF_DATASET" --hf_pattern "$HF_EVAL_PATTERN" \
    --max_shards 1 --max_items "$N_EVAL" --audio_column "$AUDIO_COLUMN" --text_column "$TEXT_COLUMN" \
    --lang "$LANG_CODE" --out_dir "$DATA_DIR" --name eval \
    --min_seconds "$MIN_SECONDS" --max_seconds "$MAX_AUDIO_SECONDS"
  mkdir -p "$RUNS/data_manifest"
  cp "$DATA_DIR"/train_stats.json "$DATA_DIR"/eval_stats.json "$DATA_DIR"/eval.txt "$RUNS/data_manifest/"
}

stage_model() {
  if [[ -f "$MODEL_DIR/onnx/vocoder.onnx" ]]; then log "model: $MODEL_DIR already present"; return; fi
  log "model: downloading $MODEL_REPO -> $MODEL_DIR"
  "$PY" - "$MODEL_REPO" "$MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["onnx/*", "voice_styles/*", "LICENSE"])
EOF
}

stage_port() {
  if [[ -f "$PORTED/ttl_ported.pt" && -f "$PORTED/tokenizer.json" ]]; then log "port: $PORTED already present"; return; fi
  require "$MODEL_DIR/onnx/vocoder.onnx" model
  log "port: ONNX weights -> $PORTED"
  "$PY" -m training.port_onnx_weights --onnx_dir "$MODEL_DIR/onnx" --out_dir "$PORTED" \
    --voice_style "$MODEL_DIR/voice_styles/M1.json"
}

stage_tokenizer() {
  require "$DATA_DIR/train.txt" data
  log "tokenizer -> $TOKENIZER"
  local base=()
  if [[ "$MODE" == "finetune" ]]; then require "$PORTED/tokenizer.json" port; base=(--base "$PORTED/tokenizer.json"); fi
  "$PY" -m training.extend_tokenizer ${base[@]+"${base[@]}"} --filelist "$DATA_DIR/train.txt" --filelist "$DATA_DIR/eval.txt" --out "$TOKENIZER"
}

stage_stage1() {
  require "$DATA_DIR/train.txt" data
  local init=()
  if [[ "$MODE" == "finetune" ]]; then
    require "$PORTED/autoencoder_ported.pt" port
    init=(--init_ckpt "$PORTED/autoencoder_ported.pt" --freeze_decoder)
  fi
  if [[ -n "$S1_CONTINUE_FROM" ]]; then require "$S1_CONTINUE_FROM" stage1; init+=(--continue_from "$S1_CONTINUE_FROM"); fi
  if [[ -n "$S1_BAND_LIMIT_HZ" ]]; then init+=(--band_limit_hz "$S1_BAND_LIMIT_HZ"); fi
  log "stage 1 (speech autoencoder, $MODE): $S1_STEPS steps -> $AE_DIR${S1_CONTINUE_FROM:+ (continuing $S1_CONTINUE_FROM)}${S1_BAND_LIMIT_HZ:+, band limit $S1_BAND_LIMIT_HZ Hz}"
  "$PY" -m training.train_autoencoder --filelist "$DATA_DIR/train.txt" --root_dir "$DATA_DIR" \
    --out_dir "$AE_DIR" ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} ${init[@]+"${init[@]}"} --resume auto \
    --iters "$S1_STEPS" --batch_size "$S1_BATCH" --ckpt_every "$S1_CKPT_EVERY" --keep_last "$KEEP_LAST" \
    --precision "$S1_PRECISION" --num_workers "$NUM_WORKERS" --log_every 100
}

stage_recon() {
  require "$AE_DIR/ckpt_final.pt" stage1
  local ref; ref="$DATA_DIR/$(head -1 "$DATA_DIR/eval.txt" | cut -d'|' -f1)"
  log "recon: copy-synthesis check of $ref"
  mkdir -p "$SAMPLES/recon"
  cp "$ref" "$SAMPLES/recon/original.wav"
  "$PY" -m training.reconstruct --ref_wav "$ref" ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} \
    --autoencoder_ckpt "$AE_DIR/ckpt_final.pt" --out_dir "$SAMPLES/recon"
}

stage_stage2() {
  require "$AE_DIR/ckpt_final.pt" stage1
  require "$TOKENIZER" tokenizer
  local init=()
  [[ "$MODE" == "finetune" ]] && init=(--init_ckpt "$PORTED/ttl_ported.pt")
  log "stage 2 (text-to-latent, $MODE): $S2_STEPS steps -> $TTL_DIR"
  "$PY" -m training.train_text_to_latent --filelist "$DATA_DIR/train.txt" --root_dir "$DATA_DIR" \
    --autoencoder_ckpt "$AE_DIR/ckpt_final.pt" --tokenizer "$TOKENIZER" --out_dir "$TTL_DIR" \
    ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} ${init[@]+"${init[@]}"} --resume auto \
    --iters "$S2_STEPS" --lr "$S2_LR" --lr_halve_every "$S2_LR_HALVE_EVERY" \
    --max_batch_seconds "$S2_BATCH_SECONDS" --batch_size "$S2_MAX_BATCH" \
    --max_audio_seconds "$MAX_AUDIO_SECONDS" --ckpt_every "$S2_CKPT_EVERY" --keep_last "$KEEP_LAST" \
    --precision "$PRECISION" --num_workers "$NUM_WORKERS" --log_every 100
}

stage_eval() {
  local ckpt; ckpt="$(latest_ckpt "$TTL_DIR")"
  [[ -n "$ckpt" ]] || { echo "no stage-2 checkpoint in $TTL_DIR yet" >&2; exit 1; }
  local tag; tag="$(basename "$ckpt" .pt)"
  log "eval: coherence metrics for $ckpt"
  "$PY" -m training.coherence_eval --eval_filelist "$DATA_DIR/eval.txt" --root_dir "$DATA_DIR" \
    ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --tokenizer "$TOKENIZER" --autoencoder_ckpt "$AE_DIR/ckpt_final.pt" \
    --ttl_ckpt "$ckpt" --n "$EVAL_N" --out_dir "$SAMPLES/eval_$tag" | tee "$SAMPLES/eval_$tag.txt"
}

stage_stage3() {
  require "$AE_DIR/ckpt_final.pt" stage1
  require "$TOKENIZER" tokenizer
  local init=()
  [[ "$MODE" == "finetune" ]] && init=(--init_ckpt "$PORTED/dp_ported.pt")
  log "stage 3 (duration predictor, $MODE): $S3_STEPS steps -> $DP_DIR"
  "$PY" -m training.train_duration_predictor --filelist "$DATA_DIR/train.txt" --root_dir "$DATA_DIR" \
    --autoencoder_ckpt "$AE_DIR/ckpt_final.pt" --tokenizer "$TOKENIZER" --out_dir "$DP_DIR" \
    ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} ${init[@]+"${init[@]}"} --resume auto \
    --iters "$S3_STEPS" --max_batch_seconds "$S3_BATCH_SECONDS" --batch_size "$S3_MAX_BATCH" \
    --max_audio_seconds "$MAX_AUDIO_SECONDS" --ckpt_every "$S3_CKPT_EVERY" --keep_last "$KEEP_LAST" \
    --precision "$PRECISION" --num_workers "$NUM_WORKERS" --log_every 50
}

stage_synth() {
  require "$AE_DIR/ckpt_final.pt" stage1
  local ttl; ttl="$(latest_ckpt "$TTL_DIR")"
  [[ -n "$ttl" ]] || { echo "no stage-2 checkpoint in $TTL_DIR yet" >&2; exit 1; }
  local ref text_file dp=()
  ref="$DATA_DIR/$(sed -n 1p "$DATA_DIR/eval.txt" | cut -d'|' -f1)"
  text_file="$SAMPLES/synth_text.txt"
  mkdir -p "$SAMPLES"
  sed -n 2p "$DATA_DIR/eval.txt" | cut -d'|' -f2 > "$text_file"
  local dp_ckpt; dp_ckpt="$(latest_ckpt "$DP_DIR")"
  if [[ -n "$dp_ckpt" ]]; then dp=(--dp_ckpt "$dp_ckpt"); else dp=(--duration_seconds "$(sed -n 2p "$DATA_DIR/eval.txt" | cut -d'|' -f4)"); fi
  log "synth: $(cat "$text_file")"
  "$PY" -m training.synthesize --text_file "$text_file" --lang "$LANG_CODE" --ref_wav "$ref" \
    ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --tokenizer "$TOKENIZER" --autoencoder_ckpt "$AE_DIR/ckpt_final.pt" \
    --ttl_ckpt "$ttl" ${dp[@]+"${dp[@]}"} --peak_normalize --seed 0 --out_wav "$SAMPLES/synth_$(basename "$ttl" .pt).wav"
}

stage_status() {
  for d in "$AE_DIR" "$TTL_DIR" "$DP_DIR"; do
    printf '%-40s ' "$(basename "$d")"
    if [[ -f "$d/ckpt_final.pt" ]]; then echo "finished"; elif [[ -f "$d/progress.txt" ]]; then tail -1 "$d/progress.txt"; else echo "not started"; fi
  done
}

run_stage() {
  case "$1" in
    data|model|port|tokenizer|stage1|recon|stage2|eval|stage3|synth|status) "stage_$1" ;;
    all)
      if [[ "$MODE" == "finetune" ]]; then
        for s in data model port tokenizer stage1 recon stage2 eval stage3 synth; do "stage_$s"; done
      else
        for s in data tokenizer stage1 recon stage2 eval stage3 synth; do "stage_$s"; done
      fi ;;
    *) echo "unknown stage: $1" >&2; exit 2 ;;
  esac
}

[[ $# -gt 0 ]] || { sed -n '2,20p' "$0"; exit 2; }
for stage in "$@"; do run_stage "$stage"; done
