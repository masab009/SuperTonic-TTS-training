"""Filelist-based datasets. Expected filelist format, one utterance per line:

    relative/path/to/audio.wav|transcript text|lang_code|duration_seconds

`lang_code` is optional and defaults to "en" (see training.text.AVAILABLE_LANGS).
`duration_seconds` is optional too: `prepare_data.py` writes it so the
length-bucketing `DurationBatchSampler` doesn't have to probe every file; without
it, durations are read from the audio headers once at startup.
Paths are resolved relative to `root_dir`. Any soundfile-readable format works.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

from training.text import CharTokenizer


def load_audio(path: str) -> tuple[torch.Tensor, int]:
    """Returns mono waveform (T,) and sample rate. Uses soundfile directly to
    avoid torchaudio's torchcodec/ffmpeg I/O backend dependency."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, C)
    wav = torch.from_numpy(wav).mean(dim=1)
    return wav, sr


def load_filelist_durations(path: str) -> list[float | None]:
    """The optional 4th filelist column, aligned with `load_filelist`'s entries."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|")
        try:
            out.append(float(parts[3]) if len(parts) > 3 else None)
        except ValueError:
            out.append(None)
    return out


def load_filelist(path: str) -> list[tuple[str, str, str]]:
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|")
        wav_path, text = parts[0], parts[1]
        lang = parts[2] if len(parts) > 2 and parts[2] else "en"
        entries.append((wav_path, text, lang))
    return entries


class AutoencoderDataset(Dataset):
    """Stage 1: random fixed-length audio crops for the GAN-trained speech autoencoder."""

    def __init__(self, filelist: str, root_dir: str, sample_rate: int, segment_samples: int):
        self.entries = load_filelist(filelist)
        self.root_dir = Path(root_dir)
        self.sample_rate = sample_rate
        self.segment_samples = segment_samples

    def __len__(self):
        return len(self.entries)

    def _load(self, wav_path: str) -> torch.Tensor:
        wav, sr = load_audio(str(self.root_dir / wav_path))
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return wav

    def _load_segment(self, wav_path: str) -> torch.Tensor | None:
        """Reads only a random `segment_samples` window from disk when the file is
        already at the model rate (stage 1 crops ~0.19 s out of multi-second clips, so
        decoding whole files wastes most of the I/O). None -> caller falls back."""
        path = str(self.root_dir / wav_path)
        info = sf.info(path)
        n = self.segment_samples
        if info.samplerate != self.sample_rate or info.frames <= n:
            return None
        start = random.randint(0, info.frames - n)
        wav, _ = sf.read(path, start=start, frames=n, dtype="float32", always_2d=True)
        return torch.from_numpy(wav).mean(dim=1)

    def __getitem__(self, idx: int) -> torch.Tensor:
        wav_path, _, _ = self.entries[idx]
        seg = self._load_segment(wav_path)
        if seg is not None and seg.shape[0] == self.segment_samples:
            return seg
        wav = self._load(wav_path)
        n = self.segment_samples
        if wav.shape[0] < n:
            wav = torch.nn.functional.pad(wav, (0, n - wav.shape[0]))
        else:
            start = random.randint(0, wav.shape[0] - n)
            wav = wav[start : start + n]
        return wav


def autoencoder_collate(batch: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(batch, dim=0)


class TextAudioDataset(Dataset):
    """Stage 2/3: (audio, text) pairs for the text-to-latent module and duration
    predictor. Target latents are computed on the fly in the training loop by a
    frozen pretrained speech autoencoder, so this dataset just returns raw audio.
    """

    def __init__(self, filelist: str, root_dir: str, tokenizer: CharTokenizer, sample_rate: int, max_audio_seconds: float = 10.0):
        self.filelist = filelist
        self.entries = load_filelist(filelist)
        self.root_dir = Path(root_dir)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.max_audio_seconds = max_audio_seconds
        self.max_samples = int(max_audio_seconds * sample_rate)
        self._durations = None

    def __len__(self):
        return len(self.entries)

    def durations(self) -> list[float]:
        """Per-utterance seconds after truncation to max_audio_seconds, from the
        filelist's 4th column where present, else from the audio file header."""
        if self._durations is None:
            listed = load_filelist_durations(self.filelist)
            durs = []
            for (wav_path, _, _), d in zip(self.entries, listed):
                if d is None:
                    info = sf.info(str(self.root_dir / wav_path))
                    d = info.frames / info.samplerate
                durs.append(min(d, self.max_audio_seconds))
            self._durations = durs
        return self._durations

    def __getitem__(self, idx: int):
        wav_path, text, lang = self.entries[idx]
        wav, sr = load_audio(str(self.root_dir / wav_path))
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        if wav.shape[0] > self.max_samples:
            wav = wav[: self.max_samples]
        text_ids = torch.tensor(self.tokenizer.encode(text, lang), dtype=torch.long)
        return wav, text_ids


def text_audio_collate(batch: list[tuple[torch.Tensor, torch.Tensor]]):
    wavs, text_ids_list = zip(*batch)
    wav_lengths = torch.tensor([w.shape[0] for w in wavs], dtype=torch.long)
    text_lengths = torch.tensor([t.shape[0] for t in text_ids_list], dtype=torch.long)

    wav_padded = torch.zeros(len(wavs), int(wav_lengths.max()))
    for i, w in enumerate(wavs):
        wav_padded[i, : w.shape[0]] = w

    text_padded = torch.zeros(len(text_ids_list), int(text_lengths.max()), dtype=torch.long)
    for i, t in enumerate(text_ids_list):
        text_padded[i, : t.shape[0]] = t

    return wav_padded, wav_lengths, text_padded, text_lengths


class DurationBatchSampler(torch.utils.data.Sampler):
    """Length-bucketed batches with a budget on *padded* audio seconds per batch
    (len(batch) * longest clip in it), instead of a fixed batch size.

    With random batching, mean-5.7s clips get padded to the batch's ~15s maximum, so
    most of every step is spent on padding. Here each shuffled pool of
    `pool_batches` batches' worth of clips is sorted by length and packed greedily,
    and the resulting batches are shuffled. Memory per step stays roughly constant
    (bounded by `max_seconds`), and throughput on short clips goes up several-fold.
    A single clip longer than `max_seconds` still gets a batch of its own.
    """

    def __init__(
        self,
        durations: list[float],
        max_seconds: float,
        max_batch_size: int = 64,
        min_batch_size: int = 1,
        pool_batches: int = 50,
        seed: int = 0,
    ):
        self.durations = np.asarray(durations, dtype=np.float64)
        self.max_seconds = max_seconds
        self.max_batch_size = max_batch_size
        self.min_batch_size = min_batch_size
        self.pool_size = max(1, int(pool_batches * max_seconds / max(float(self.durations.mean()), 1e-3)))
        self.seed = seed
        self.epoch = 0

    def _pack(self, order: np.ndarray) -> list[list[int]]:
        batches = []
        for start in range(0, len(order), self.pool_size):
            pool = order[start : start + self.pool_size]
            pool = pool[np.argsort(self.durations[pool], kind="stable")]
            cur, cur_max = [], 0.0
            for i in pool.tolist():
                new_max = max(cur_max, self.durations[i])
                if cur and (new_max * (len(cur) + 1) > self.max_seconds or len(cur) >= self.max_batch_size):
                    batches.append(cur)
                    cur, new_max = [], self.durations[i]
                cur.append(i)
                cur_max = new_max
            if cur:
                batches.append(cur)
        return [b for b in batches if len(b) >= self.min_batch_size] or batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        batches = self._pack(rng.permutation(len(self.durations)))
        rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return len(self._pack(np.arange(len(self.durations))))


def build_text_audio_loader(dataset: TextAudioDataset, args, device) -> DataLoader:
    """Stage 2/3 loader: length-bucketed `DurationBatchSampler` when
    args.max_batch_seconds is set, else fixed-size random batches (args.batch_size)."""
    common = dict(
        num_workers=args.num_workers,
        collate_fn=text_audio_collate,
        persistent_workers=args.num_workers > 0,
        pin_memory=torch.device(device).type == "cuda",
    )
    if getattr(args, "max_batch_seconds", None):
        sampler = DurationBatchSampler(
            dataset.durations(),
            max_seconds=args.max_batch_seconds,
            max_batch_size=args.batch_size,
            min_batch_size=2,
            seed=args.seed or 0,
        )
        return DataLoader(dataset, batch_sampler=sampler, **common)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, **common)
