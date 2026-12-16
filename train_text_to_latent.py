"""Stage 2: train the text-to-latent module via conditional flow matching with
context-sharing batch expansion (Section 3.2, Section 4.2). Requires a speech
autoencoder checkpoint from `train_autoencoder.py` (frozen, used only to produce
target latents on the fly).

Example:
    python -m training.train_text_to_latent \
        --filelist data/train.txt --root_dir data/wavs \
        --autoencoder_ckpt runs/autoencoder/ckpt_final.pt --out_dir runs/ttl

Example (fine-tuning Supertone's real, pretrained text-to-latent module for a new
language -- see training/README.md "Fine-tuning for a new language"):
    python -m training.train_text_to_latent \
        --filelist data/train.txt --root_dir data/wavs \
        --config supertonic-3-model/onnx/tts.json \
        --tokenizer runs/ported/tokenizer.json --autoencoder_ckpt runs/autoencoder_ft/ckpt_final.pt \
        --init_ckpt runs/ported/ttl_ported.pt --out_dir runs/ttl_ft
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from training.ckpt_utils import load_state_dict_grow_vocab
from training.config import load_model_config
from training.datasets import TextAudioDataset, build_text_audio_loader, load_filelist
from training.latent_utils import normalize_and_compress, sample_reference_crop
from training.modules.autoencoder import SpeechAutoencoder
from training.modules.layers import sequence_mask
from training.modules.text_to_latent import TextToLatentModel, flow_matching_loss
from training.text import CharTokenizer
from training.train_utils import (
    TrainLogger,
    already_finished,
    atomic_save,
    autocast,
    prune_checkpoints,
    resolve_resume,
    setup_torch,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--filelist", required=True)
    p.add_argument("--root_dir", required=True)
    p.add_argument("--autoencoder_ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--tokenizer", default=None, help="existing tokenizer.json; built from the filelist otherwise")
    p.add_argument(
        "--max_audio_seconds",
        type=float,
        default=10.0,
        help="clips longer than this are truncated from the end while their full transcript is kept, "
        "which mispairs text with audio and hurts alignment. Set it >= your longest utterance.",
    )
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr_halve_every", type=int, default=300_000)
    p.add_argument("--iters", type=int, default=700_000)
    p.add_argument("--calibrate_batches", type=int, default=50, help="batches used to fit ae.latent_mean/std if not already fitted")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--ckpt_every", type=int, default=5000)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument(
        "--resume",
        default=None,
        help="full training-state checkpoint to continue an interrupted run, or 'auto' to pick the newest "
        "ckpt_<step>.pt in --out_dir (fresh start if there is none; skips the stage if ckpt_final.pt exists)",
    )
    p.add_argument(
        "--max_batch_seconds",
        type=float,
        default=None,
        help="length-bucketed batching: pack each batch up to this many seconds of padded audio "
        "(batch size then varies per step, capped by --batch_size). Default: fixed --batch_size random batches.",
    )
    p.add_argument("--keep_last", type=int, default=3, help="keep only the newest N ckpt_<step>.pt (0 = keep all)")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32", help="bf16 autocast for the trained model")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--init_ckpt",
        default=None,
        help="warm-start model weights only (e.g. runs/ported/ttl_ported.pt from port_onnx_weights.py); "
        "fresh optimizer/scheduler, step starts at 0. Ignored if --resume is set. The tokenizer used here "
        "must match the one the checkpoint was ported/trained with (pass --tokenizer runs/ported/tokenizer.json).",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_tokenizer(args) -> CharTokenizer:
    if args.tokenizer:
        return CharTokenizer.from_dict(json.loads(Path(args.tokenizer).read_text()))
    entries = load_filelist(args.filelist)
    texts = [e[1] for e in entries]
    langs = [e[2] for e in entries]
    return CharTokenizer.build_from_texts(texts, langs)


@torch.no_grad()
def encode_batch_raw(ae: SpeechAutoencoder, cfg, wav, wav_lengths, device):
    """Returns the raw (uncompressed, un-normalized) 24-dim latent + frame lengths."""
    wav = wav.to(device)
    raw_latent = ae.encoder(wav)  # (B, ldim, T)
    latent_lengths = (wav_lengths // cfg.ae.hop_length + 1).clamp(max=raw_latent.shape[-1]).to(device)
    return raw_latent, latent_lengths


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if already_finished(args.resume, out_dir):
        print(f"{out_dir}/ckpt_final.pt exists; stage2-text-to-latent already finished, skipping.")
        return
    args.resume = resolve_resume(args.resume, out_dir)
    setup_torch(args.seed)

    cfg = load_model_config(args.config)
    tokenizer = build_tokenizer(args)
    (out_dir / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict()))

    ae = SpeechAutoencoder(cfg.ae).to(device)
    ae_ckpt = torch.load(args.autoencoder_ckpt, map_location=device)
    ae.load_state_dict(ae_ckpt["generator"])
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    dataset = TextAudioDataset(args.filelist, args.root_dir, tokenizer, cfg.ae.sample_rate, args.max_audio_seconds)
    loader = build_text_audio_loader(dataset, args, device)

    model = TextToLatentModel(cfg.ttl, tokenizer.vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_halve_every, gamma=0.5)

    frame_rate = cfg.ae.sample_rate / cfg.ae.hop_length / cfg.ttl.chunk_compress_factor

    def infinite(loader):
        while True:
            yield from loader

    data_iter = infinite(loader)

    step = 0
    if args.resume:
        print(f"resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        step = ckpt["step"]
    else:
        if args.init_ckpt:
            load_state_dict_grow_vocab(model, torch.load(args.init_ckpt, map_location=device)["model"])
        if not bool(ae.latent_stats_fitted):
            print(f"ae.latent_mean/std not yet fitted; calibrating over {args.calibrate_batches} batches...")
            calib_latents = []
            for _ in range(args.calibrate_batches):
                wav, wav_lengths, _, _ = next(data_iter)
                raw_latent, _ = encode_batch_raw(ae, cfg, wav, wav_lengths, device)
                calib_latents.append(raw_latent.cpu())
            ae.fit_latent_stats(calib_latents)
            print("Calibration done. mean/std shape:", ae.latent_mean.shape)

    model.train()
    logger = TrainLogger(out_dir, "stage2-text-to-latent", args.iters, step)
    while step < args.iters:
        wav, wav_lengths, text_padded, text_lengths = next(data_iter)
        text_padded = text_padded.to(device)
        text_mask = sequence_mask(text_lengths.to(device), text_padded.shape[1])

        raw_latent, latent_lengths = encode_batch_raw(ae, cfg, wav, wav_lengths, device)
        z1 = normalize_and_compress(ae, raw_latent, cfg.ttl.chunk_compress_factor, cfg.ttl.normalizer_scale)
        z_lengths = (latent_lengths // cfg.ttl.chunk_compress_factor).clamp(min=1)
        latent_mask = sequence_mask(z_lengths, z1.shape[-1])
        ref_latent, ref_mask, ref_time_mask = sample_reference_crop(z1, z_lengths, frame_rate)

        with autocast(device, args.precision):
            loss = flow_matching_loss(
                model,
                z1,
                latent_mask,
                text_padded,
                text_mask,
                ref_latent,
                ref_mask,
                ref_time_mask,
                n_expand=cfg.ttl.n_batch_expand,
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0:
            logger.log(
                step,
                loss=loss.item(),
                grad_norm=float(grad_norm),
                lr=sched.get_last_lr()[0],
                batch=int(wav.shape[0]),
                audio_s=round(float(wav_lengths.sum()) / cfg.ae.sample_rate, 1),
            )
        step += 1
        if step % args.ckpt_every == 0:
            atomic_save(
                {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()},
                out_dir / f"ckpt_{step}.pt",
            )
            prune_checkpoints(out_dir, args.keep_last)

    atomic_save(
        {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()},
        out_dir / "ckpt_final.pt",
    )
    logger.write_status(f"[stage2-text-to-latent] finished at step {step}; wrote ckpt_final.pt")
    print(f"wrote {out_dir / 'ckpt_final.pt'}")


if __name__ == "__main__":
    main()
