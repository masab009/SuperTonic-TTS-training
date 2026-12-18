# SupertonicTTS training code

**Want to train a voice? Start with the [training guide](#training-guide).**

A from-scratch PyTorch training pipeline for [SupertonicTTS](https://arxiv.org/abs/2503.23108)
(Kim et al., Supertone Inc.), reconstructed from:

- `papers/2503.23108v3.pdf` — the paper (architecture: Section 3 + Appendix A; training
  setup / hyperparameters: Section 4.2; losses: Eq. 1-6, Appendix B.1).
- `supertonic-3-model/onnx/tts.json` — the config shipped with the public
  [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3) ONNX release,
  used to confirm exact dimensions.
- The four ONNX graphs (`onnx/*.onnx`) in that release, traced node-by-node (not just
  matched by weight shape) to pin down every place the paper's prose was ambiguous or
  wrong — op order, activation functions, padding mode, residual connections, and
  attention scaling were all corrected this way. See "Assumptions" below.

No pretrained weights ship with this repo — the public release only ships ONNX
inference graphs, not PyTorch training checkpoints. `port_onnx_weights.py` recovers
what *can* be recovered from those graphs (see "Weight porting" below); the rest is a
full reimplementation trained from scratch.

## Training guide

This trains a text-to-speech model by fine-tuning Supertone's public Supertonic 3 weights on
your language. The default setup trains Urdu on
[UrduTTS](https://huggingface.co/datasets/kaab4321/UrduTTS) (64 h), so you can run it as is first
and switch to your own data later.

Pick one:

- [Option A: Google Colab](#option-a-google-colab-easiest) (easiest, nothing to install)
- [Option B: your own Linux machine](#option-b-your-own-machine) with an NVIDIA GPU

### Option A: Google Colab (easiest)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/masab009/SuperTonic-TTS-training/blob/main/colab/SuperTonic_TTS_Colab.ipynb)

You need a Google account, about 8 GB free on Google Drive, and a GPU runtime. We used an L4,
which needs paid Colab credits.

1. Open the notebook with the button above and save your own copy (*File > Save a copy in Drive*).
2. Choose the GPU: *Runtime > Change runtime type > L4 GPU*.
3. **Do a quick test first.** In cell 1, tick `SMOKE_TEST`, then *Runtime > Run all*. Allow Google
   Drive access when asked. This runs every stage for a few hundred steps to show that everything
   works. The audio will be noise; that is expected.
4. Untick `SMOKE_TEST` and choose *Runtime > Run all* again. This is the real training.
5. When cell 9 finishes, compare `recon_A_copysynth.wav` with `original.wav`. You should clearly hear
   the same sentence, only less crisp. If it is noise or buzzing, stop: the later stages can't fix it.
6. The finished voice plays in cell 13.

**If Colab disconnects,** reconnect and choose *Runtime > Run all* again. Training continues from
the last checkpoint on your Drive. **When it is done,** use *Runtime > Disconnect and delete
runtime*, or Colab keeps charging credits.

How long it takes on an L4 with the default settings, from the speeds we measured:

| Stage | What it learns | Steps | Time |
|---|---|---|---|
| 1 | Turning audio into a compact code and back | 150,000 | about 6.5 h |
| 2 | Turning text into that code | 60,000 | about 4 h |
| 3 | How long each sentence should last | 3,000 | about 10 min |

That works out to about 30 Colab compute units, at the 2.7 units per hour Colab showed for an L4
in December 2026.

### Option B: your own machine

Run these from an empty folder. The repo must be cloned into a folder named `training`.

```bash
git clone https://github.com/masab009/SuperTonic-TTS-training.git training
pip install -r training/requirements-port.txt
```

Quick test of every stage (about a 2 GB download, a few hundred steps):

```bash
RUNS=runs_smoke DATA_DIR=data/smoke TRAIN_SHARDS=2 S1_STEPS=300 S2_STEPS=300 S3_STEPS=100 \
  bash training/scripts/train_pipeline.sh all
```

Real training, with the same settings as the notebook (about 20 GB download):

```bash
S1_STEPS=150000 S1_BAND_LIMIT_HZ=16000 S2_BATCH_SECONDS=80 \
  bash training/scripts/train_pipeline.sh all
```

Run the same command again to continue after an interruption. To see how far it is:

```bash
bash training/scripts/train_pipeline.sh status
```

On a GPU without bf16 support, add `PRECISION=fp32`.

### Use your own data

You need recordings and their exact transcripts. Clean audio with one speaker per clip, 2 to 15
seconds long, works best. Check these before a long run:

- Transcripts match the audio word for word. Wrong text teaches wrong speech.
- `LANG_CODE` is in `AVAILABLE_LANGS` in `text.py`. Add your code there if it is missing.
- The recordings are really high quality. A 44.1 kHz file made from a 16 kHz one still sounds like
  16 kHz. If yours have nothing above some frequency, set `S1_BAND_LIMIT_HZ` to it. Otherwise turn
  it off (`0` in the notebook; leave it out on your own machine).

**A dataset on Hugging Face** (Arrow or Parquet files): set these in cell 1 of the notebook, or as
environment variables in front of the Option B command.

| Setting | Meaning | Default |
|---|---|---|
| `HF_DATASET` | dataset name | `kaab4321/UrduTTS` |
| `HF_TRAIN_PATTERN` | files to train on | `train/*.arrow` |
| `HF_EVAL_PATTERN` | files to take 64 test clips from; must not overlap with the training files | `eval/*.arrow` |
| `TEXT_COLUMN` | column with the transcript | `transcription` |
| `LANG_CODE` | language code | `ur` |

The audio column must be called `audio`, or set `AUDIO_COLUMN` (environment variable only).

**Your own audio files** (Option B): make a folder with `train.txt`, `eval.txt` and the audio. Each
line is `path|transcript|language`, with the path relative to that folder:

```
wavs/clip_0001.wav|آج موسم بہت اچھا ہے|ur
```

Put a few clips that are not in `train.txt` into `eval.txt` (at least 6). Then run every stage
except `data`:

```bash
DATA_DIR=/path/to/folder S1_STEPS=150000 \
  bash training/scripts/train_pipeline.sh model port tokenizer stage1 recon stage2 eval stage3 synth
```

Clips longer than 15 seconds are cut off while their text is not, which harms training. Split them,
or raise `MAX_AUDIO_SECONDS`.

### Make it speak

Put your text in `say.txt` and choose a short clip of the voice to use, for example one from your
test clips:

```bash
export RUNS=runs MODEL_DIR=supertonic-3
python -m training.synthesize --text_file say.txt --lang ur --ref_wav voice.wav \
  --config $MODEL_DIR/onnx/tts.json --tokenizer $RUNS/tokenizer_ur_finetune.json \
  --autoencoder_ckpt $RUNS/ae_finetune/ckpt_final.pt --ttl_ckpt $RUNS/ttl_finetune/ckpt_final.pt \
  --dp_ckpt $RUNS/dp_finetune/ckpt_final.pt --peak_normalize --out_wav out.wav
```

In Colab, run it in a new cell that starts with `%%bash` and `cd /content/code`, leave out the
`export` line (the notebook has already set both), and use full paths for your files. Long text is
split into phrases for you; see [Synthesis](#synthesis).

### If something goes wrong

| Problem | What to do |
|---|---|
| `No GPU` in cell 2 | *Runtime > Change runtime type*, pick a GPU, run all again |
| Out of memory in stage 1 | Lower `S1_BATCH` (Colab: in cell 2) |
| Out of memory in stage 2 | Lower `S2_BATCH_SECONDS` (Colab: in cell 2) |
| Only buzzing or noise after the real training | Check `recon_A_copysynth.wav`. If that is noise too, stage 1 needs more steps |
| Copy sounds fine but the words are wrong | Check the transcripts, then train stage 2 for longer |
| `missing ... run the '...' stage first` | Run the stage it names |
| You changed settings but a stage is skipped | It already has a `ckpt_final.pt`. Set `RUN_TAG=v2` to train into new folders |

### Before you share or sell a model

UrduTTS is licensed CC BY-NC 4.0 (non-commercial), and Supertonic 3 has its own
[OpenRAIL licence](https://huggingface.co/Supertone/supertonic-3). Check both, and the licence of
any data you add. Only clone a voice with the speaker's permission.

The rest of this README explains how the pipeline works in detail.

## Three training stages, matching the paper's three modules

```
1. Speech autoencoder        train_autoencoder.py        (Section 3.1)
2. Text-to-latent module     train_text_to_latent.py     (Section 3.2, needs a stage-1 checkpoint)
3. Duration predictor        train_duration_predictor.py (Section 3.3, needs a stage-1 checkpoint)
```

Stage 1 must finish first: stages 2 and 3 freeze the trained speech-autoencoder
*encoder* and use it on the fly to turn training audio into target latents.

## Running the whole pipeline (locally or on Colab)

`scripts/train_pipeline.sh` runs every step below in order, with each stage resumable and
idempotent: a re-run continues from the stage's newest checkpoint (`--resume auto`) and a
stage whose `ckpt_final.pt` exists is skipped. Run it from the directory that contains
`training/`:

```bash
bash training/scripts/train_pipeline.sh all          # MODE=finetune (default) or MODE=scratch
bash training/scripts/train_pipeline.sh stage2 eval  # or any list of stages
bash training/scripts/train_pipeline.sh status
```

Stages: `data` (download + export a Hugging Face dataset, default
[kaab4321/UrduTTS](https://huggingface.co/datasets/kaab4321/UrduTTS)), `model` + `port`
(finetune only: fetch Supertone/supertonic-3 and port its weights), `tokenizer`, `stage1`,
`recon`, `stage2`, `eval`, `stage3`, `synth`, `status`. Every path, step count and batch
setting is an environment variable with a default; see the top of the script.

**Colab:** `colab/SuperTonic_TTS_Colab.ipynb` drives the same script. It mounts Google Drive,
clones this repo (or, with `CODE_SOURCE = "drive"`, takes the newest
`code/supertonic_training*.tar.gz` under its `DRIVE_ROOT`), exports the dataset to the runtime's local disk, writes checkpoints, logs and
samples to `DRIVE_ROOT/runs`, and sizes batches to the GPU it gets. After a disconnect, *Run
all* picks up where training stopped. Each run directory also gets `progress.txt` (latest
status line) and `train_log.jsonl`, so a run can be watched from Drive alone.

### Data format

A pipe-delimited filelist, one utterance per line:

```
relative/path/to/audio.wav|transcript text|en|4.250
```

`lang` is optional (defaults to `en`); any of the codes in `training/text.py`
(`AVAILABLE_LANGS`) works — it's wrapped around the text as `<lang>...</lang>`,
matching the released model's raw-character, G2P-free input scheme. The last column
(clip duration in seconds) is optional too; `prepare_data.py` writes it so the
length-bucketed batching (`--max_batch_seconds`) doesn't have to read every file header.

`prepare_data.py` builds this layout from any Hugging Face audio dataset (Arrow shards
written by `save_to_disk`, or Parquet) or local shard files: audio already at 44.1 kHz mono
16-bit is copied byte-for-byte, anything else is resampled, and clips outside
`[--min_seconds, --max_seconds]` are dropped rather than truncated.

```bash
python -m training.prepare_data --hf_repo kaab4321/UrduTTS --hf_pattern "train/*.arrow" \
  --text_column transcription --lang ur --out_dir data/urdutts --name train --max_seconds 15
```

### Training-loop options shared by all three scripts

- `--resume auto`: continue from the newest `ckpt_<step>.pt` in `--out_dir`, or start fresh;
  skip the stage if `ckpt_final.pt` is already there.
- `--keep_last N`: keep only the newest N step checkpoints (default 3; `ckpt_final.pt` is never pruned).
  Checkpoints are written to a `.tmp` file and renamed, so a dead runtime never leaves a truncated one.
- `--precision bf16`: bf16 autocast (A100/L4/H100). Spectrogram/STFT code always runs in fp32.
  TF32 matmuls are on in every case.
- `--max_batch_seconds S` (stages 2/3): length-bucketed batches holding up to S seconds of padded
  audio each, capped at `--batch_size` clips. With mean-5.7 s clips and a 15 s maximum, random
  fixed-size batches spend most of each step on padding.

Stage 1 only:

- `--band_limit_hz HZ` (`S1_BAND_LIMIT_HZ`): ignore everything above this frequency in every loss,
  for recordings that have nothing there (e.g. 16000 for MP3-sourced audio).
- `--continue_from CKPT` (`S1_CONTINUE_FROM`, with `RUN_TAG` for the new folder names): keep training
  a finished stage 1 in a new run directory, with its step count, optimizers and discriminators.

### Quickstart (training a fresh model from scratch)

```bash
pip install -r training/requirements.txt

python -m training.train_autoencoder \
  --filelist data/train.txt --root_dir data/wavs --out_dir runs/ae \
  --batch_size 128 --iters 1500000        # paper: 4x RTX4090, 1.5M steps

python -m training.train_text_to_latent \
  --filelist data/train.txt --root_dir data/wavs \
  --autoencoder_ckpt runs/ae/ckpt_final.pt --out_dir runs/ttl \
  --batch_size 64 --iters 700000          # paper: 4x RTX4090, 700k steps

python -m training.train_duration_predictor \
  --filelist data/train.txt --root_dir data/wavs \
  --autoencoder_ckpt runs/ae/ckpt_final.pt \
  --tokenizer runs/ttl/tokenizer.json --out_dir runs/dp \
  --batch_size 128 --iters 3000           # paper: 1x RTX4090, 3k steps
```

Pass `--config supertonic-3-model/onnx/tts.json` to any script to train at the
larger, publicly released model scale (~99M params) instead of the paper's
44M-parameter research checkpoint (the default, no `--config` needed). For a small
single-speaker set (a few hours) the 44M default often trains faster and overfits less;
the walkthrough below uses `--config` only to stay at the released scale.

## End-to-end walkthrough: training a voice from scratch on your own data

Practical guide for training a usable single-speaker voice from scratch on a few hours of
audio, distilled from a real Urdu run. `scripts/train_pipeline.sh` with `MODE=scratch` wraps
every command here; point it at your own filelists with `DATA_DIR` (containing `train.txt`
and `eval.txt`) and skip its `data` stage:

```bash
export MODE=scratch DATA_DIR=/path/to/data S1_STEPS=200000 S2_STEPS=200000
bash training/scripts/train_pipeline.sh tokenizer stage1
#   ...sanity-check reconstruction (see below) before spending hours downstream...
bash training/scripts/train_pipeline.sh recon stage2 eval stage3 synth
```

### The data flow, stage by stage

1. **Stage 1 — speech autoencoder** (`train_autoencoder.py`): learns waveform ⟷ 24-dim latent
   (spec → ConvNeXt encoder → latent → WaveNeXt decoder → waveform), adversarially, on short
   0.19 s segments. From scratch means encoder **and** decoder are learned from random. At the
   end it refits the latent normalization stats (`latent_mean`/`latent_std`) over the trained
   encoder and writes `ckpt_final.pt` — **the only stage-1 checkpoint stages 2/3 should use.**
2. **Stage 2 — text-to-latent** (`train_text_to_latent.py`): freezes the stage-1 encoder, uses
   it on the fly to turn each clip into a target latent, and learns to generate that latent from
   characters via conditional flow matching. Text conditions generation through cross-attention
   — this is where alignment is learned; there is no separate aligner. Builds a tokenizer from
   your corpus → `ttl_scratch/tokenizer.json`.
3. **Stage 3 — duration predictor** (`train_duration_predictor.py`): also freezes the stage-1
   encoder; learns one scalar — total utterance duration from text + a reference-speech latent.
   Tiny and fast. At synthesis it sets how many latent frames to generate.

Stages 2 and 3 are independent of each other but both need stage 1. Reuse stage 2's tokenizer
for stage 3 so the two share an identical character vocabulary.

### Things that silently ruin a run — be careful of these

- **Only `ckpt_final.pt` has correct latent stats.** Latent normalization stats live inside the
  autoencoder checkpoint, and intermediate stage-1 checkpoints (`ckpt_5000.pt`, …) carry stale
  ones (a previous/never-fit value), not the trained encoder's. Stages 2/3 normalize with these
  and synthesis de-normalizes with them; a mismatch feeds the decoder mis-scaled latents and you
  get **pure buzzing, no speech at all**. Always point stages 2/3 and synthesis at
  `ckpt_final.pt`. To reuse an earlier checkpoint, first bake correct stats in with
  `training/finalize_ae_stats.py`.
- **`--max_audio_seconds` must be ≥ your longest clip.** Longer clips get truncated. In stage 2
  that pairs a full transcript with partial audio (breaks alignment); in stage 3 the duration
  *target* is the truncated length, so you train systematically-too-short durations. Check your
  max clip length and set this to cover it (the Urdu set maxed at 18.0 s → `--max_audio_seconds 18`).
- **Text↔latent alignment uses length-aware RoPE.** The compressed latent runs at ~14 Hz
  (`Kc=6`) — only ~1.1 latent frames per character, nowhere near a 10:1 ratio. The text
  cross-attention normalizes query/key positions by each sequence's own length
  (`length_aware=True` in `Attention.forward`; arXiv:2509.11084) so the alignment prior is a
  correct monotonic diagonal. Absolute-index RoPE here silently maps the whole utterance onto
  the first ~10% of the text and alignment never forms.
- **Batch size vs. VRAM.** Stage 2's effective batch is `batch_size × n_batch_expand` (=6), each
  up to `max_audio_seconds` long: `--batch_size 8 --max_audio_seconds 18` ≈ 17 GB on a 24 GB
  card. Stage 3 encodes whole clips too — keep `--batch_size 16` or lower. Stage 1's 0.19 s
  segments make its default `--batch_size 32` cheap.
- **Sample rate.** The model runs at 44.1 kHz (`ae.sample_rate` in `tts.json`); the loader
  resamples anything else on the fly, so a 22 kHz source trains fine — but upsampling adds no
  real treble, so source rate caps final crispness.
- **Audio I/O.** Read/write with `soundfile`, not `torchaudio.save`: torchaudio's default
  TorchCodec/FFmpeg backend is missing/broken in many CUDA-wheel envs (`libnvrtc.so.*` errors).

### Sanity-check stage 1 before running stages 2/3

A bad autoencoder caps everything downstream, so verify it reconstructs speech first:

```bash
python -m training.reconstruct \
  --ref_wav <a real clip>.wav --config supertonic-3-model/onnx/tts.json \
  --autoencoder_ckpt runs/ae_scratch/ckpt_final.pt --out_dir tts_outputs
```

Writes `recon_A_copysynth.wav` (encode→decode of the real clip, no TTS). Intelligible ⇒
encoder/decoder are sound and any later garbage is the text-to-latent model; noise ⇒ train
stage 1 longer. It also prints the encoder's latent std next to the stored stats — same order
of magnitude is what you want.

### Synthesis

```bash
python -m training.synthesize \
  --text_file utterance.txt --lang ur --ref_wav <reference voice>.wav \
  --config supertonic-3-model/onnx/tts.json \
  --tokenizer runs/ttl_scratch/tokenizer.json \
  --autoencoder_ckpt runs/ae_scratch/ckpt_final.pt \
  --ttl_ckpt runs/ttl_scratch/ckpt_final.pt \
  --dp_ckpt runs/dp_scratch/ckpt_final.pt \
  --peak_normalize --out_wav out.wav
```

Use `--text_file` (not `--text`) for non-Latin/RTL scripts to dodge shell-quoting issues. Drop
`--dp_ckpt` and pass `--duration_seconds N` to bypass the duration predictor (handy before stage
3 exists, or to A/B a known length). `--peak_normalize` because the decoder reconstructs quiet.

Long text is synthesized phrase by phrase and joined with short pauses (`--pause_seconds`, default
0.25), because in one pass the model rushes it: few training clips are longer than 10 s. Phrases are
about `--phrase_chars` characters (default 50) and end at punctuation or line breaks where there are
any, otherwise between words, so add commas or line breaks where you want the pauses. The
punctuation itself is not passed to the model. `--phrase_chars 0` turns this off.

### Tracking progress objectively

Flow-matching loss barely moves and doesn't reflect intelligibility. Use
`training/coherence_eval.py` to synthesize a few held-out eval sentences at a checkpoint and
print spectral flatness (~0 = speech-structured, ~1 = noise), 2–10 Hz syllable modulation
(higher = clearer rhythm; real speech ≈ 0.97), and mel-envelope correlation to the real clip —
the content/alignment signal, which climbs off ~0 only once the model actually follows the text.

```bash
python -m training.coherence_eval \
  --eval_filelist training/data/eval.txt --root_dir <data> \
  --config supertonic-3-model/onnx/tts.json --tokenizer runs/ttl_scratch/tokenizer.json \
  --autoencoder_ckpt runs/ae_scratch/ckpt_final.pt --ttl_ckpt runs/ttl_scratch/ckpt_10000.pt \
  --n 6 --out_dir tts_outputs/eval
```

## Fine-tuning Supertone's released model for a new language

The recommended path if you want a model that actually speaks a new language, rather
than training one from nothing: port what's publicly recoverable from
Supertone/supertonic-3, then continue training each stage on your new-language data.

```bash
pip install -r training/requirements-port.txt   # adds onnx + onnxruntime

# 1. Recover every weight that's actually present in the public ONNX graphs.
python -m training.port_onnx_weights \
  --onnx_dir supertonic-3-model/onnx --out_dir runs/ported \
  --voice_style supertonic-3-model/voice_styles/F1.json

# 2. Stage 1: the speech autoencoder's ENCODER isn't public (see "Weight porting"), so
#    fine-tune a new one against Supertone's real, pretrained, frozen decoder instead of
#    training both from scratch -- converges far faster than a full 1.5M-step run.
python -m training.train_autoencoder \
  --filelist data/train.txt --root_dir data/wavs --out_dir runs/ae_ft \
  --config supertonic-3-model/onnx/tts.json \
  --init_ckpt runs/ported/autoencoder_ported.pt --freeze_decoder \
  --iters 50000

# 3. Stage 2: fine-tune the (mostly-ported) text-to-latent module. Reuse the tokenizer
#    port_onnx_weights.py built from the real model's unicode_indexer.json -- it's what
#    the ported char-embedding table's rows actually mean, and reusing it keeps every
#    known character's pretrained embedding aligned instead of starting the vocab over.
python -m training.train_text_to_latent \
  --filelist data/train.txt --root_dir data/wavs \
  --config supertonic-3-model/onnx/tts.json \
  --tokenizer runs/ported/tokenizer.json \
  --autoencoder_ckpt runs/ae_ft/ckpt_final.pt \
  --init_ckpt runs/ported/ttl_ported.pt --out_dir runs/ttl_ft \
  --iters 50000

# 4. Stage 3: same idea for the duration predictor.
python -m training.train_duration_predictor \
  --filelist data/train.txt --root_dir data/wavs \
  --config supertonic-3-model/onnx/tts.json \
  --tokenizer runs/ported/tokenizer.json \
  --autoencoder_ckpt runs/ae_ft/ckpt_final.pt \
  --init_ckpt runs/ported/dp_ported.pt --out_dir runs/dp_ft \
  --iters 2000
```

Notes:

- `--init_ckpt` warm-starts model weights only (fresh optimizer, step 0) — use it to
  start from a ported or otherwise pretrained checkpoint. `--resume` (all three
  scripts) instead restores a full training run, including optimizer/scheduler state
  and step count, to continue one that was interrupted.
- `--freeze_decoder` (stage 1 only) keeps the decoder's parameters out of the
  optimizer entirely; only pass it together with `--init_ckpt`/`--resume` pointing at
  a checkpoint that actually has a trained decoder in it.
- Iteration counts above are starting points, not tuned targets — a few 10s of
  thousands of steps is a reasonable place to start for fine-tuning vs. the paper's
  full pretraining run, but watch your own loss curves.
- The character vocabulary you fine-tune with must be able to represent the new
  language's script: `encode` maps unknown characters to id 0, which in the ported vocab
  is a real character, so missing letters are silently rewritten rather than rejected.
  For Urdu, ڈ ڑ ں ژ ۃ, the full stop ۔ and the digits ۰-۹ are all absent from
  `unicode_indexer.json`. Run `python -m training.extend_tokenizer --base
  runs/ported/tokenizer.json --filelist data/train.txt --out runs/ported/tokenizer_ur.json`
  (the pipeline's `tokenizer` stage does this), which uses `CharTokenizer.extend_with_texts` to append them after the ported
  tokenizer's existing ids (keeping every known character's pretrained embedding row
  aligned), save the result, and pass it as `--tokenizer` to stages 2 and 3.
  `train_text_to_latent.py`/`train_duration_predictor.py`'s `--init_ckpt` loading
  tolerates the resulting embedding-table size mismatch via
  `ckpt_utils.load_state_dict_grow_vocab`, leaving the newly appended rows at fresh
  initialization while every other row (and every other tensor) is loaded from the
  checkpoint unchanged. Note `normalize_text` applies NFKD first, so some
  precomposed characters (e.g. Arabic/Urdu presentation forms) decompose into
  base-letter + combining-mark sequences that may already be covered without adding
  a new id at all.

### What has been tested

This exact port → fine-tune sequence (all three stages, `--init_ckpt`, `--freeze_decoder`,
`--resume`) has been run end-to-end against the real `supertonic-3-model/onnx` release on
a handful of real utterances for a few hundred steps, confirmed to produce finite losses,
saveable/resumable checkpoints, and a valid Euler-sampled synthesis through the ported
vocoder. It has also been trained on 64 h of Urdu (UrduTTS) on a Colab L4 in two full runs, the
second continuing the first one's stage 1. The speech was judged by ear and with the metrics above on six held-out sentences only; there has been
no formal listening test, and results depend on your language and dataset.

## Weight porting (`port_onnx_weights.py`)

```bash
python -m training.port_onnx_weights \
    --onnx_dir supertonic-3-model/onnx --out_dir runs/ported \
    [--voice_style supertonic-3-model/voice_styles/F1.json]
```

Resolves every initializer in the four released ONNX graphs back to this codebase's
module names (handling both named initializers and the anonymous ones PyTorch's ONNX
exporter emits for some `nn.Linear` weights, tracing the consuming graph node to
recover their original path), copies what matches, and — unless `--skip_verify` is
passed — cross-checks the result against `onnxruntime` on identical input.

What gets ported, and how closely the result currently matches onnxruntime
(max|diff| over a full fp32 forward pass on one test sentence):

| Source graph | Destination | Match |
|---|---|---|
| `vocoder.onnx` | `SpeechAutoencoder.decoder` + `latent_mean`/`latent_std` | exact (~0.003) |
| `duration_predictor.onnx` | `DurationPredictor.text_encoder` + `.estimator` | exact (~4e-6) |
| `text_encoder.onnx` | `TextToLatentModel.text_encoder` | close (~0.4 on a ~1.9-range output, correlation >0.9) but not yet float32-exact |
| `vector_estimator.onnx` | `TextToLatentModel.vector_field`, except each block's rotary text-conditioning cross-attention | diverges as expected — that one sub-module isn't ported, see below |

**Not recoverable** — absent from every public ONNX graph, so these stay randomly
initialized regardless of porting and must be trained from scratch:

- `SpeechAutoencoder.encoder` (mel → latent) — this is why stage-1 fine-tuning
  (`--freeze_decoder`) exists; the decoder is real, the encoder has to be trained
  to match it.
- `TextToLatentModel.style_encoder` / `DurationPredictor.style_encoder` (reference
  audio → style tokens) — at inference the released model takes precomputed style
  vectors as direct graph inputs (see `voice_styles/*.json`), so no reference-encoder
  weights are ever exported.
- Each `VFBlock`'s rotary text-conditioning cross-attention (`main_blocks.*.attn`) —
  present in the graph but resolved through enough dynamic-shape ONNX ops that
  reverse-engineering its exact wiring wasn't done here. It trains fine from
  scratch alongside everything else during fine-tuning; it's just not warm-started.

## Testing

```bash
pip install pytest
pytest training/tests/
```

Unit tests cover shape/gradient-flow correctness of every module (attention variants,
ConvNeXt blocks including causal/masked behavior, the autoencoder, both flow-matching
and duration losses, the tokenizer, dataset/collate padding) and config loading against
the real `tts.json`. They use small hand-built configs, not the full model scale, so the
whole suite runs in well under a second and needs no audio data or GPU. Cross-checking
against the real released model (`test_config.py`'s `tts.json` test aside) is a separate,
slower step — see "Weight porting" above — since it requires the `supertonic-3-model`
release and `onnxruntime` to be present locally.

## Layout

```
training/
  config.py                    architecture dataclasses; paper defaults, or load tts.json
  text.py                      character tokenizer (built from your corpus, or from the
                                released model's unicode_indexer.json via port_onnx_weights.py)
  latent_utils.py               temporal latent (de)compression, channel normalizer, ref-crop sampling
  losses.py                    multi-res mel L1, LSGAN adv losses, feature matching (autoencoder GAN)
  datasets.py                  filelist-based Dataset/collate for both training regimes
  modules/
    layers.py                  ConvNeXt block, rotary attention, style-token pooling, time embedding
    autoencoder.py              mel(+linear)-spec -> ConvNeXt latent encoder/decoder (WaveNeXt head)
    discriminators.py           multi-period + multi-resolution discriminators
    text_to_latent.py           text encoder, style/reference encoder, VF estimator, CFG masking,
                                 flow-matching loss with context-sharing batch expansion
    duration_predictor.py       DP text/style encoders + 2-layer duration MLP
  train_autoencoder.py
  train_text_to_latent.py
  train_duration_predictor.py
  train_utils.py                resume/atomic-save/prune helpers, bf16 autocast, progress logging
  prepare_data.py               Hugging Face / local shards -> wavs + filelist with durations
  extend_tokenizer.py           make a (ported) tokenizer cover every character in a corpus
  port_onnx_weights.py          recover pretrained weights from the public ONNX release
  scripts/train_pipeline.sh     all stages end to end, resumable (MODE=finetune|scratch)
  colab/SuperTonic_TTS_Colab.ipynb   Colab driver for the pipeline script
  tests/                        pytest unit tests (see "Testing")
```

## Assumptions made where the paper/config were ambiguous

The paper and config are unusually detailed, but a few implementation choices aren't
fully pinned down by prose alone. Everything below was cross-checked (not just
shape-matched) against the actual released ONNX graphs via `port_onnx_weights.py`,
which is what caught most of these — the paper's descriptions of module *boundaries*
(what's in the text encoder vs. the VF estimator, etc.) are accurate, but several
*internal* details it either doesn't specify or states loosely turned out to differ
from what the shipped model actually computes:

- **Padding is edge/replicate, not zero.** Every `Pad` node feeding a depthwise or
  streaming conv in the released model (`ConvNeXtBlock1D`'s dwconv, the decoder's
  input conv, the decoder's output head conv) uses `mode="edge"` — replicating the
  boundary value — not PyTorch's zero-padding default. Getting this wrong doesn't
  change output shape, only values, so it's an easy thing to silently get wrong.
- **`ConvNeXtBlock1D` masks three times per block, not once.** The mask is applied to
  the input before the depthwise conv, again to the conv's output, and again after the
  residual add — and the residual branch itself is the *masked* input, not the raw
  one. A single mask multiply after the whole block (the more obvious way to write it)
  is not equivalent once any batch has real padding.
- **The self-attention FFN uses ReLU, not GELU**, and masks its input before *each*
  of its two conv layers (VITS/Glow-TTS's `FFN`, used by `RelPosTransformerEncoder`).
  The relative-position self-attention itself (`RelativePositionSelfAttention`) also
  scales the relative-position logits by the same `1/sqrt(k_channels)` factor as the
  main attention scores — scaling only the main scores and leaving the relative term
  unscaled is a subtle bug that still produces a plausible-looking (but wrong)
  attention distribution.
- **Two outer residual connections the paper's architecture figures don't show
  explicitly**: `TextEncoder` and `DPTextEncoder` (the duration predictor's sentence
  encoder) both add the ConvNeXt stack's output back in *after* the self-attention
  block, before the result is projected/pooled further. Easy to miss because each
  sub-layer already has its own internal residual.
- **`ConditionCrossAttention`** (the tanh-bounded style/reference cross-attention used
  throughout) scales attention scores by `1/sqrt(hidden)` — the full pre-head-split
  projection width — not `1/sqrt(head_dim)` as standard multi-head attention would.
  Also: `TextEncoder.proj_out` has no learned weight in the released model (it's
  `nn.Identity()` here, confirmed by tracing — the "proj_out" node in the graph is
  only a mask multiply), while `DPTextEncoder.proj_out` does have a real (bias-free)
  weight. Two modules with the same name in the paper's prose, two different
  realities in the shipped graph.
- **`DurationPredictor` concatenates text-then-style (not style-then-text)** before
  the final MLP, and that MLP predicts **log-duration** — its output needs `.exp()`
  before it's a duration in seconds. Getting either of these wrong produces a
  finite-but-nonsense duration, not a crash, so it's worth knowing this if you're
  cross-checking numbers.
- **Rotary position scale in text/latent cross-attention**
  (`vf.text_cond_layer.rotary_scale=10`). Text (character-rate) and latent
  (compressed, ~14 Hz) sequences run at very different effective rates.
  `RotaryEmbedding` divides the *key* (text) position by this scale so text and latent
  positions land on comparable units — a common trick for RoPE-based cross-modal
  alignment, but not spelled out in the paper.
- **`StyleTokenLayer`** (the NANSY++-style timbre-token block): implemented as two
  independent multi-head-attention-pooling passes (learnable seed queries attending
  over the reference sequence) producing `style_key` and `style_value`, matching
  Appendix A.2.1/A.3.1's description of two cross-attention layers with learnable
  queries. The duration predictor's reference encoder only uses the value branch
  (`style_key_dim=0`) — that branch's attention module isn't instantiated at all in
  that case, rather than being built and left unused.
- **`UncondMasker`** (classifier-free guidance dropout): the config exposes
  `prob_both_uncond` and `prob_text_uncond` separately; implemented as mutually
  exclusive per-sample sampling (both-uncond, text-only-uncond, or fully
  conditioned) replacing embeddings with learnable null vectors, per the paper's
  "conditioning variables are replaced with learnable parameters."
- **Reference-segment sampling.** Section 3.2.4 confirms the reference crop used
  during text-to-latent training is drawn from *within the same utterance's own
  target latent* (not a separately encoded clip), and that span is excluded from
  the flow-matching loss via a mask — this is exactly what `sample_reference_crop`
  + the `ref_time_mask` argument to `flow_matching_loss` implement.
- **Tokenizer id 0 is not padding when using the released vocab.** `CharTokenizer`
  reserves id 0 for padding when building its own vocab from a training corpus, but
  `unicode_indexer.json` (the released model's real vocab table) assigns id 0 to an
  actual character. The embedding layers here deliberately don't use
  `nn.Embedding`'s `padding_idx` — masking is fully position-based (`text_mask`), so
  `padding_idx` bought nothing except a landmine: it would have permanently zeroed
  the gradient for whatever real character happens to own id 0 in the released vocab.

None of these affect the overall parameter count enormously (a from-scratch build at
the paper's stated dimensions comes to ~71M vs. the paper's reported 44M — same
architecture, some projection widths inferred rather than exact), but if you have
access to Supertone's actual training source, cross-check these spots first.
