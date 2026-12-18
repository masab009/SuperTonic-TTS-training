"""Tests for the Colab/pipeline plumbing: duration-bucketed batching, checkpoint
resume/prune helpers, data preparation from Hub-style shards, and tokenizer extension."""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch

from training.datasets import DurationBatchSampler, TextAudioDataset, load_filelist, load_filelist_durations
from training.prepare_data import clean_text, iter_shard_rows, write_audio
from training.text import CharTokenizer, normalize_text
from training.train_utils import (
    TrainLogger,
    already_finished,
    atomic_save,
    prune_checkpoints,
    resolve_resume,
    step_checkpoints,
)

import training

# the directory `python -m training.<x>` must run from. Taken from the imported package,
# not __file__.resolve(), so a checkout symlinked in as training/ also works.
REPO_PARENT = Path(training.__file__).absolute().parent.parent


def _wav_bytes(seconds: float, sr: int, channels: int = 1, subtype: str = "PCM_16") -> bytes:
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((int(seconds * sr), channels)) * 0.1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


# --- DurationBatchSampler ---------------------------------------------------------------


def test_duration_sampler_respects_budget_and_covers_everything():
    rng = np.random.default_rng(1)
    durs = rng.uniform(1.0, 15.0, size=500).tolist()
    sampler = DurationBatchSampler(durs, max_seconds=60.0, max_batch_size=16)
    batches = list(sampler)
    seen = sorted(i for b in batches for i in b)
    assert seen == list(range(500))  # every utterance exactly once per epoch
    for b in batches:
        assert len(b) <= 16
        padded = len(b) * max(durs[i] for i in b)
        assert padded <= 60.0 or len(b) == 1


def test_duration_sampler_reshuffles_each_epoch():
    durs = np.linspace(1, 10, 200).tolist()
    sampler = DurationBatchSampler(durs, max_seconds=30.0)
    assert list(sampler) != list(sampler)


def test_duration_sampler_long_clip_gets_own_batch():
    sampler = DurationBatchSampler([20.0, 1.0, 1.0], max_seconds=10.0)
    batches = list(sampler)
    assert [0] in batches


def test_filelist_duration_column_and_dataset_durations(tmp_path):
    sr = 8000
    for name, secs in [("a.wav", 1.0), ("b.wav", 3.0)]:
        sf.write(tmp_path / name, np.zeros(int(secs * sr), dtype=np.float32), sr)
    fl = tmp_path / "list.txt"
    fl.write_text("a.wav|hello|en|1.000\nb.wav|world|en\n", encoding="utf-8")
    assert load_filelist(str(fl)) == [("a.wav", "hello", "en"), ("b.wav", "world", "en")]
    assert load_filelist_durations(str(fl)) == [1.0, None]
    tok = CharTokenizer.build_from_texts(["hello", "world"], ["en", "en"])
    ds = TextAudioDataset(str(fl), str(tmp_path), tok, sample_rate=sr, max_audio_seconds=2.5)
    assert ds.durations() == pytest.approx([1.0, 2.5])  # header-probed, then capped at max


# --- checkpoint helpers -----------------------------------------------------------------


def test_resume_auto_and_prune(tmp_path):
    assert resolve_resume("auto", tmp_path) is None
    assert resolve_resume(None, tmp_path) is None
    for step in (2000, 10000, 4000):
        atomic_save({"step": step}, tmp_path / f"ckpt_{step}.pt")
    (tmp_path / "ckpt_final.pt.tmp").write_text("partial write from a dead runtime")
    assert resolve_resume("auto", tmp_path).endswith("ckpt_10000.pt")
    assert resolve_resume("x.pt", tmp_path) == "x.pt"

    prune_checkpoints(tmp_path, keep_last=2)
    assert [s for s, _ in step_checkpoints(tmp_path)] == [4000, 10000]
    assert not already_finished("auto", tmp_path)
    atomic_save({"step": 10000}, tmp_path / "ckpt_final.pt")
    assert already_finished("auto", tmp_path)
    assert not already_finished(None, tmp_path)
    prune_checkpoints(tmp_path, keep_last=1)
    assert (tmp_path / "ckpt_final.pt").exists()
    assert torch.load(tmp_path / "ckpt_10000.pt")["step"] == 10000


def test_resume_auto_falls_back_to_continue_from(tmp_path):
    prev = tmp_path / "ae_finetune" / "ckpt_final.pt"
    prev.parent.mkdir()
    atomic_save({"step": 30000}, prev)
    new = tmp_path / "ae_finetune_v2"
    new.mkdir()
    # empty new run dir: continue the earlier run's final checkpoint
    assert resolve_resume("auto", new, fallback=str(prev)) == str(prev)
    # once the new run has its own checkpoint, an interrupted run resumes from that instead
    atomic_save({"step": 32000}, new / "ckpt_32000.pt")
    assert resolve_resume("auto", new, fallback=str(prev)).endswith("ckpt_32000.pt")
    # an explicit --resume path still wins, and a missing fallback is an error, not a silent fresh start
    assert resolve_resume("x.pt", new, fallback=str(prev)) == "x.pt"
    with pytest.raises(FileNotFoundError):
        resolve_resume("auto", tmp_path / "empty", fallback=str(tmp_path / "missing.pt"))


def test_train_logger_writes_jsonl_and_progress(tmp_path):
    logger = TrainLogger(tmp_path, "stage-x", total_iters=100, start_step=0)
    logger.log(10, loss=0.5)
    rec = json.loads((tmp_path / "train_log.jsonl").read_text().splitlines()[-1])
    assert rec["step"] == 10 and rec["loss"] == 0.5 and rec["stage"] == "stage-x"
    assert "step 10/100" in (tmp_path / "progress.txt").read_text()


# --- data preparation -------------------------------------------------------------------


def test_clean_text():
    assert clean_text("  a|b\n c\t ") == "a b c"
    assert clean_text(None) == ""


def test_write_audio_passthrough_and_resample(tmp_path):
    raw = _wav_bytes(1.0, 44100)
    dur = write_audio({"bytes": raw, "path": None}, tmp_path / "same.wav", 44100)
    assert dur == pytest.approx(1.0)
    assert (tmp_path / "same.wav").read_bytes() == raw  # copied as-is, no re-encode

    dur = write_audio({"bytes": _wav_bytes(0.5, 22050, channels=2), "path": None}, tmp_path / "rs.wav", 44100)
    info = sf.info(tmp_path / "rs.wav")
    assert info.samplerate == 44100 and info.channels == 1 and dur == pytest.approx(0.5, abs=1e-3)

    arr = {"array": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000}
    assert write_audio(arr, tmp_path / "arr.wav", 44100) == pytest.approx(1.0, abs=1e-3)
    assert write_audio({"bytes": b"not audio", "path": None}, tmp_path / "bad.wav", 44100) is None


def _audio_table(rows):
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    return pa.table(
        {
            "audio": pa.array([{"bytes": b, "path": None} for b, _ in rows], type=audio_type),
            "transcription": pa.array([t for _, t in rows]),
        }
    )


def test_iter_shard_rows_arrow_stream_and_parquet(tmp_path):
    table = _audio_table([(_wav_bytes(1.0, 44100), "پہلا جملہ"), (_wav_bytes(2.0, 44100), "دوسرا")])
    stream = tmp_path / "data-00000-of-00001.arrow"
    with pa.OSFile(str(stream), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)
    pq.write_table(table, tmp_path / "train-0.parquet")
    for path in (stream, tmp_path / "train-0.parquet"):
        rows = list(iter_shard_rows(str(path), ["audio", "transcription"], chunk_rows=1))
        assert [r["transcription"] for r in rows] == ["پہلا جملہ", "دوسرا"]
    with pytest.raises(KeyError):
        list(iter_shard_rows(str(stream), ["audio", "text"]))


def test_prepare_data_cli_end_to_end(tmp_path):
    rows = [
        (_wav_bytes(1.0, 44100), "پہلا جملہ ہے۔"),
        (_wav_bytes(0.2, 44100), "بہت چھوٹا"),  # dropped: shorter than --min_seconds
        (_wav_bytes(3.0, 44100), "لمبا|جملہ"),  # dropped: longer than --max_seconds; '|' must be scrubbed
        (_wav_bytes(1.5, 22050), ""),  # dropped: empty transcript
        (_wav_bytes(2.0, 22050), "ٹھیک ہے"),  # resampled 22.05 -> 44.1 kHz
    ]
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    table = _audio_table(rows)
    with pa.OSFile(str(shard_dir / "data-00000-of-00001.arrow"), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)
    out = tmp_path / "data"
    cmd = [
        sys.executable, "-m", "training.prepare_data", "--local_glob", str(shard_dir / "*.arrow"),
        "--text_column", "transcription", "--lang", "ur", "--out_dir", str(out), "--name", "train",
        "--min_seconds", "0.5", "--max_seconds", "2.5", "--workers", "1",
    ]
    subprocess.run(cmd, check=True, cwd=REPO_PARENT, capture_output=True)
    entries = load_filelist(str(out / "train.txt"))
    assert [e[1] for e in entries] == ["پہلا جملہ ہے۔", "ٹھیک ہے"]
    assert all(e[2] == "ur" for e in entries)
    assert load_filelist_durations(str(out / "train.txt")) == pytest.approx([1.0, 2.0], abs=1e-3)
    for rel, _, _ in entries:
        assert sf.info(out / rel).samplerate == 44100
    stats = json.loads((out / "train_stats.json").read_text())
    assert stats["utterances"] == 2
    assert stats["skipped"] == {"skipped_too_short": 1, "skipped_too_long": 1, "skipped_empty_text": 1}
    assert len(list((out / "wavs" / "train").glob("*.wav"))) == 2  # rejected clips are deleted

    # second run is a no-op unless --overwrite
    res = subprocess.run(cmd, check=True, cwd=REPO_PARENT, capture_output=True, text=True)
    assert "already exists" in res.stdout

    # ...but different export settings (a smoke export followed by the full run) force a rebuild
    wider = [*cmd[:-4], "--max_seconds", "3.5", "--workers", "1"]
    res = subprocess.run(wider, check=True, cwd=REPO_PARENT, capture_output=True, text=True)
    assert "different settings (max_seconds); rebuilding" in res.stdout
    assert [e[1] for e in load_filelist(str(out / "train.txt"))] == ["پہلا جملہ ہے۔", "لمبا جملہ", "ٹھیک ہے"]
    res = subprocess.run(wider, check=True, cwd=REPO_PARENT, capture_output=True, text=True)
    assert "already exists" in res.stdout


# --- tokenizer --------------------------------------------------------------------------


def test_urdu_full_stop_counts_as_sentence_final():
    assert normalize_text("ٹھیک ہے۔", "ur") == "<ur>ٹھیک ہے۔</ur>"
    assert normalize_text("ٹھیک ہے", "ur") == "<ur>ٹھیک ہے.</ur>"


def test_extend_tokenizer_cli_appends_missing_chars(tmp_path):
    base = CharTokenizer.build_from_texts(["abc"], ["ur"])
    (tmp_path / "base.json").write_text(json.dumps(base.to_dict()))
    fl = tmp_path / "train.txt"
    fl.write_text("x.wav|ڈڑ abc|ur|1.0\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "training.extend_tokenizer", "--base", str(tmp_path / "base.json"),
         "--filelist", str(fl), "--out", str(tmp_path / "ext.json")],
        check=True, cwd=REPO_PARENT, capture_output=True,
    )
    ext = CharTokenizer.from_dict(json.loads((tmp_path / "ext.json").read_text(encoding="utf-8")))
    for c, i in base.char2id.items():
        assert ext.char2id[c] == i  # pretrained rows keep their ids
    ids = ext.encode("ڈڑ abc", "ur")
    assert CharTokenizer.PAD_ID not in ids
    assert ext.char2id["ڈ"] > max(base.char2id.values())
