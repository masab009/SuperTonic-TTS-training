"""Turn a Hugging Face audio dataset (or local .arrow / .parquet shards) into this
repo's training layout: one wav per utterance plus a pipe-delimited filelist

    <out_dir>/wavs/<name>/<shard>_<row>.wav
    <out_dir>/<name>.txt          wavs/<name>/000_00000.wav|transcript|lang|duration_s
    <out_dir>/<name>_stats.json   counts, hours, length range, character inventory

Audio already at --target_sr, mono, 16-bit PCM WAV is written byte-for-byte (no
decode); anything else is decoded, downmixed, resampled and written as 16-bit PCM.
Clips outside [--min_seconds, --max_seconds] are dropped rather than truncated:
stage 2 pairs every transcript with its full audio and stage 3 learns the clip's
total duration, so a truncated clip is a mislabeled one.

Example (UrduTTS, 44.1 kHz studio Urdu, https://huggingface.co/datasets/kaab4321/UrduTTS):

    python -m training.prepare_data --hf_repo kaab4321/UrduTTS --hf_pattern "train/*.arrow" \\
        --text_column transcription --lang ur --out_dir data/urdutts --name train --max_seconds 15

    python -m training.prepare_data --hf_repo kaab4321/UrduTTS --hf_pattern "eval/*.arrow" \\
        --max_shards 1 --max_items 64 --text_column transcription --lang ur \\
        --out_dir data/urdutts --name eval --max_seconds 15
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf


def parse_args():
    p = argparse.ArgumentParser()
    src = p.add_argument_group("source (one of)")
    src.add_argument("--hf_repo", default=None, help="dataset repo id, e.g. kaab4321/UrduTTS")
    src.add_argument("--hf_pattern", default="*.parquet", help="glob over repo file paths, e.g. 'train/*.arrow'")
    src.add_argument("--hf_revision", default=None)
    src.add_argument("--local_glob", default=None, help="local shard files instead of the Hub, e.g. 'shards/*.parquet'")
    p.add_argument("--max_shards", type=int, default=0, help="use only the first N matching shards (0 = all)")
    p.add_argument("--cache_dir", default=None, help="huggingface_hub cache dir for downloaded shards")
    p.add_argument("--audio_column", default="audio")
    p.add_argument("--text_column", default="text")
    p.add_argument("--lang", default="en", help="language code written to the filelist (see text.AVAILABLE_LANGS)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--name", default="train", help="filelist name and wav subdirectory")
    p.add_argument("--target_sr", type=int, default=44100)
    p.add_argument("--min_seconds", type=float, default=0.5)
    p.add_argument("--max_seconds", type=float, default=15.0)
    p.add_argument("--max_items", type=int, default=0, help="stop after this many kept utterances (0 = all)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--overwrite", action="store_true", help="rebuild even if <out_dir>/<name>.txt exists")
    return p.parse_args()


_WS = re.compile(r"\s+")


def clean_text(text) -> str:
    """Filelists are '|'-delimited and line-based, so neither may appear in a transcript."""
    if not isinstance(text, str):
        return ""
    text = text.replace("|", " ")
    return _WS.sub(" ", text).strip()


def iter_shard_rows(path: str, columns: list[str], chunk_rows: int = 32):
    """Yields row dicts from a .parquet file or a `datasets` .arrow shard (Arrow IPC
    stream, as written by Dataset.save_to_disk; the IPC file format also works).
    Memory-mapped and sliced, so a 500 MB shard never sits in RAM as Python objects."""
    if path.endswith(".parquet"):
        pf = pq.ParquetFile(path)
        missing = [c for c in columns if c not in pf.schema_arrow.names]
        if missing:
            raise KeyError(f"{path}: no column(s) {missing}; available: {pf.schema_arrow.names}")
        for rb in pf.iter_batches(batch_size=chunk_rows, columns=columns):
            yield from rb.to_pylist()
        return

    source = pa.memory_map(path, "r")
    try:
        table = pa.ipc.open_stream(source).read_all()
    except pa.ArrowInvalid:
        source = pa.memory_map(path, "r")
        table = pa.ipc.open_file(source).read_all()
    missing = [c for c in columns if c not in table.column_names]
    if missing:
        raise KeyError(f"{path}: no column(s) {missing}; available: {table.column_names}")
    table = table.select(columns)
    for start in range(0, table.num_rows, chunk_rows):
        yield from table.slice(start, chunk_rows).to_pylist()


def _resample(wav: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    import torch
    import torchaudio

    return torchaudio.functional.resample(torch.from_numpy(wav), sr, target_sr).numpy()


def write_audio(cell, out_path: Path, target_sr: int) -> float | None:
    """Writes one `datasets` Audio cell ({'bytes','path'} or {'array','sampling_rate'})
    to out_path at target_sr. Returns its duration in seconds, None if unreadable."""
    if cell is None:
        return None
    raw, array, sr = None, None, None
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        if raw is None and cell.get("array") is not None:
            array, sr = np.asarray(cell["array"], dtype=np.float32), int(cell["sampling_rate"])
        if raw is None and array is None and cell.get("path") and os.path.exists(cell["path"]):
            raw = Path(cell["path"]).read_bytes()
    elif isinstance(cell, (bytes, bytearray)):
        raw = bytes(cell)
    if raw is None and array is None:
        return None

    if raw is not None:
        try:
            info = sf.info(io.BytesIO(raw))
        except Exception:
            return None
        if info.samplerate == target_sr and info.channels == 1 and info.format == "WAV" and info.subtype == "PCM_16":
            out_path.write_bytes(raw)  # already in the target format: no decode/re-encode
            return info.frames / info.samplerate
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        array = data.mean(axis=1)
    if array.ndim > 1:
        array = array.mean(axis=-1)
    if sr != target_sr:
        array = _resample(array.astype(np.float32), sr, target_sr)
    sf.write(str(out_path), np.clip(array, -1.0, 1.0), target_sr, subtype="PCM_16")
    return len(array) / target_sr


def process_shard(job) -> tuple[list[str], Counter, Counter]:
    shard_idx, path, args = job
    wav_dir = Path(args["out_dir"]) / "wavs" / args["name"]
    stats, chars = Counter(), Counter()
    lines = []
    for row_idx, row in enumerate(iter_shard_rows(path, [args["audio_column"], args["text_column"]])):
        if args["max_items"] and len(lines) >= args["max_items"]:
            break
        stats["seen"] += 1
        text = clean_text(row[args["text_column"]])
        if not text:
            stats["skipped_empty_text"] += 1
            continue
        rel = f"wavs/{args['name']}/{shard_idx:03d}_{row_idx:05d}.wav"
        out_path = wav_dir / Path(rel).name
        dur = write_audio(row[args["audio_column"]], out_path, args["target_sr"])
        if dur is None:
            stats["skipped_unreadable"] += 1
            continue
        if dur < args["min_seconds"] or dur > args["max_seconds"]:
            stats["skipped_too_short" if dur < args["min_seconds"] else "skipped_too_long"] += 1
            out_path.unlink(missing_ok=True)
            continue
        stats["kept"] += 1
        stats["kept_ms"] += int(round(dur * 1000))
        chars.update(text)
        lines.append(f"{rel}|{text}|{args['lang']}|{dur:.3f}")
    return lines, stats, chars


def resolve_shards(args) -> list[str]:
    if args.local_glob:
        files = sorted(glob.glob(args.local_glob))
    elif args.hf_repo:
        from huggingface_hub import HfApi, hf_hub_download

        repo_files = HfApi().list_repo_files(args.hf_repo, repo_type="dataset", revision=args.hf_revision)
        files = sorted(f for f in repo_files if fnmatch(f, args.hf_pattern))
        if args.max_shards:
            files = files[: args.max_shards]
        if not files:
            raise SystemExit(f"no files in {args.hf_repo} match {args.hf_pattern!r}")
        print(f"downloading {len(files)} shard(s) from {args.hf_repo} ...", flush=True)

        def fetch(f):
            return hf_hub_download(
                args.hf_repo, f, repo_type="dataset", revision=args.hf_revision, cache_dir=args.cache_dir
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(fetch, files))
    else:
        raise SystemExit("pass --hf_repo or --local_glob")
    if args.max_shards:
        files = files[: args.max_shards]
    if not files:
        raise SystemExit("no shard files found")
    return files


_EXPORT_KEYS = (
    "hf_repo", "hf_pattern", "hf_revision", "local_glob", "max_shards", "audio_column", "text_column",
    "lang", "target_sr", "min_seconds", "max_seconds", "max_items",
)


def export_settings(args) -> dict:
    """Everything that decides which utterances end up in the filelist."""
    return {k: getattr(args, k) for k in _EXPORT_KEYS}


def previous_export_settings(out_dir: Path, name: str):
    stats = out_dir / f"{name}_stats.json"
    try:
        return json.loads(stats.read_text(encoding="utf-8")).get("export_settings")
    except (OSError, ValueError):
        return None


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    filelist = out_dir / f"{args.name}.txt"
    settings = export_settings(args)
    if filelist.exists() and not args.overwrite:
        previous = previous_export_settings(out_dir, args.name)
        if previous == settings:
            n = sum(1 for line in filelist.read_text(encoding="utf-8").splitlines() if line.strip())
            print(f"{filelist} already exists ({n} utterances); pass --overwrite to rebuild.")
            return
        # e.g. a 2-shard smoke export left on the runtime's disk before the full run
        changed = sorted(k for k in settings if (previous or {}).get(k) != settings[k])
        print(f"{filelist} was exported with different settings ({', '.join(changed)}); rebuilding.", flush=True)
    (out_dir / "wavs" / args.name).mkdir(parents=True, exist_ok=True)

    shards = resolve_shards(args)
    job_args = {
        k: getattr(args, k)
        for k in ("out_dir", "name", "audio_column", "text_column", "lang", "target_sr", "min_seconds", "max_seconds", "max_items")
    }
    jobs = [(i, path, job_args) for i, path in enumerate(shards)]
    print(f"exporting {len(jobs)} shard(s) with {args.workers} worker(s) -> {out_dir}", flush=True)

    all_lines, stats, chars = [], Counter(), Counter()
    workers = max(1, min(args.workers, len(jobs)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (lines, s, c) in enumerate(pool.map(process_shard, jobs), start=1):
            all_lines.extend(lines)
            stats.update(s)
            chars.update(c)
            print(f"  shard {done}/{len(jobs)}: kept {s['kept']}/{s['seen']}", flush=True)
    if args.max_items:
        all_lines = all_lines[: args.max_items]

    tmp = filelist.with_name(filelist.name + ".tmp")
    tmp.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    os.replace(tmp, filelist)

    durs = [float(line.rsplit("|", 1)[1]) for line in all_lines]
    summary = {
        "source": args.hf_repo or args.local_glob,
        "pattern": args.hf_pattern if args.hf_repo else None,
        "shards": len(shards),
        "utterances": len(all_lines),
        "hours": round(sum(durs) / 3600, 3),
        "min_seconds": round(min(durs), 3) if durs else None,
        "max_seconds": round(max(durs), 3) if durs else None,
        "mean_seconds": round(float(np.mean(durs)), 3) if durs else None,
        "skipped": {k: v for k, v in stats.items() if k.startswith("skipped")},
        "lang": args.lang,
        "sample_rate": args.target_sr,
        "export_settings": settings,
        "characters": {
            f"U+{ord(ch):04X} {unicodedata.name(ch, '?')}": n for ch, n in chars.most_common()
        },
    }
    (out_dir / f"{args.name}_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"wrote {filelist}: {summary['utterances']} utterances, {summary['hours']} h, "
        f"{summary['min_seconds']}-{summary['max_seconds']} s (mean {summary['mean_seconds']} s); "
        f"skipped {summary['skipped']}"
    )


if __name__ == "__main__":
    main()
