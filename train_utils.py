"""Shared plumbing for the three training entry points: checkpoint discovery for
`--resume auto`, atomic saves (a Colab disconnect mid-write must not leave a
truncated checkpoint on Drive), pruning old checkpoints, mixed precision, and a
small metrics logger that also writes a human-readable `progress.txt` so a run can
be monitored from Google Drive without opening the notebook.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from pathlib import Path

import torch

_STEP_CKPT = re.compile(r"^ckpt_(\d+)\.pt$")


def setup_torch(seed: int | None = None, cudnn_benchmark: bool = False) -> None:
    """TF32 matmuls/convs on Ampere+ (A100/L4) are a free ~2x over strict fp32.
    cudnn.benchmark only pays off with fixed input shapes (stage 1's fixed-length
    crops); with variable-length batches it re-autotunes for every new shape."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = cudnn_benchmark
    if seed is not None:
        torch.manual_seed(seed)


def step_checkpoints(out_dir: str | Path) -> list[tuple[int, Path]]:
    """All `ckpt_<step>.pt` in out_dir, oldest first. Excludes ckpt_final.pt."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    found = []
    for p in out_dir.iterdir():
        m = _STEP_CKPT.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found)


def resolve_resume(resume: str | None, out_dir: str | Path, fallback: str | None = None) -> str | None:
    """`--resume auto` -> newest ckpt_<step>.pt in out_dir; if there is none, `fallback`
    (e.g. a finished run's ckpt_final.pt to keep training it in a new out_dir), else None
    so the run starts fresh. Any other value is returned unchanged."""
    if resume != "auto":
        return resume
    ckpts = step_checkpoints(out_dir)
    if ckpts:
        return str(ckpts[-1][1])
    if fallback:
        if not Path(fallback).is_file():
            raise FileNotFoundError(f"checkpoint to continue from does not exist: {fallback}")
        return str(fallback)
    return None


def already_finished(resume: str | None, out_dir: str | Path) -> bool:
    """With `--resume auto`, a stage whose ckpt_final.pt exists is done; re-running
    the notebook cell should skip it rather than retrain or re-save it. To train a
    finished stage further, pass that ckpt_final.pt explicitly as --resume."""
    return resume == "auto" and (Path(out_dir) / "ckpt_final.pt").exists()


def atomic_save(obj, path: str | Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def prune_checkpoints(out_dir: str | Path, keep_last: int) -> None:
    """Delete all but the newest `keep_last` ckpt_<step>.pt files (ckpt_final.pt is
    never touched). keep_last <= 0 keeps everything."""
    if keep_last <= 0:
        return
    for _, p in step_checkpoints(out_dir)[:-keep_last]:
        with contextlib.suppress(FileNotFoundError):
            p.unlink()


def autocast(device: torch.device, precision: str):
    """bf16 autocast (no GradScaler needed, unlike fp16) or a no-op for fp32."""
    if precision == "bf16" and device.type in ("cuda", "cpu"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def fp32_region(x: torch.Tensor):
    """Disable autocast around spectrogram/STFT code: cuFFT has no bf16 kernels, and
    log-magnitude features are precision-sensitive anyway."""
    return torch.autocast(device_type=x.device.type, enabled=False)


class TrainLogger:
    """Prints one line per logged step (with it/s and ETA), appends the same metrics
    as JSON to <out_dir>/train_log.jsonl, and overwrites <out_dir>/progress.txt with
    the latest status line."""

    def __init__(self, out_dir: str | Path, stage: str, total_iters: int, start_step: int):
        self.out_dir = Path(out_dir)
        self.stage = stage
        self.total_iters = total_iters
        self.last_time = time.time()
        self.last_step = start_step
        self.jsonl = self.out_dir / "train_log.jsonl"
        self.progress = self.out_dir / "progress.txt"

    def log(self, step: int, **metrics) -> None:
        now = time.time()
        steps = max(step - self.last_step, 1)
        its = steps / max(now - self.last_time, 1e-6)
        self.last_time, self.last_step = now, step
        remaining = max(self.total_iters - step, 0)
        eta_h = remaining / its / 3600 if its > 0 else float("inf")
        record = {"time": round(now), "stage": self.stage, "step": step, "it_s": round(its, 3), **metrics}
        if torch.cuda.is_available():
            record["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        parts = []
        for k, v in metrics.items():
            parts.append(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}")
        line = f"[{self.stage}] step {step}/{self.total_iters} | " + " ".join(parts) + f" | {its:.2f} it/s | ETA {eta_h:.2f}h"
        if "peak_mem_gb" in record:
            line += f" | peak {record['peak_mem_gb']}GB"
        print(line, flush=True)
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(record) + "\n")
        self.write_status(line)

    def write_status(self, line: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        tmp = self.progress.with_name(self.progress.name + ".tmp")
        tmp.write_text(f"{stamp}\n{line}\n")
        os.replace(tmp, self.progress)
