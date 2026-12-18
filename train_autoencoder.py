"""Stage 1: train the speech autoencoder (Section 3.1, Section 4.2).

Example (training from scratch):
    python -m training.train_autoencoder \
        --filelist data/train.txt --root_dir data/wavs --out_dir runs/autoencoder

Example (fine-tuning a new encoder against Supertone's real, pretrained decoder --
see training/README.md "Fine-tuning for a new language"):
    python -m training.port_onnx_weights --onnx_dir supertonic-3-model/onnx --out_dir runs/ported
    python -m training.train_autoencoder \
        --filelist data/train.txt --root_dir data/wavs --out_dir runs/autoencoder_ft \
        --config supertonic-3-model/onnx/tts.json \
        --init_ckpt runs/ported/autoencoder_ported.pt --freeze_decoder
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.config import load_model_config
from training.datasets import AutoencoderDataset, autoencoder_collate
from training.losses import (
    MultiResolutionMelLoss,
    discriminator_lsgan_loss,
    feature_matching_loss,
    generator_lsgan_loss,
    lowpass_fft,
)
from training.modules.autoencoder import SpeechAutoencoder
from training.modules.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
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
    p.add_argument("--out_dir", required=True)
    p.add_argument("--config", default=None, help="path to tts.json; defaults to the paper's 44M config")
    p.add_argument("--segment_seconds", type=float, default=0.19)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--iters", type=int, default=1_500_000)
    p.add_argument("--lambda_recon", type=float, default=45.0)
    p.add_argument("--lambda_adv", type=float, default=1.0)
    p.add_argument("--lambda_fm", type=float, default=0.1)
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
        "--continue_from",
        default=None,
        help="with --resume auto and no checkpoint in --out_dir yet: continue this full training-state "
        "checkpoint (e.g. an earlier run's ckpt_final.pt) into --out_dir, keeping its step count, "
        "optimizers and discriminators, up to --iters",
    )
    p.add_argument(
        "--band_limit_hz",
        type=float,
        default=None,
        help="low-pass both the target and the output at this frequency before every loss (mel, "
        "adversarial, feature matching), and spread the mel bands over 0..this frequency. For data "
        "with nothing above it (e.g. 16000 for MP3-sourced audio), so training doesn't chase content "
        "the target doesn't have.",
    )
    p.add_argument("--keep_last", type=int, default=3, help="keep only the newest N ckpt_<step>.pt (0 = keep all)")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32", help="bf16 autocast for G/D forward passes")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--init_ckpt",
        default=None,
        help="warm-start generator weights only (e.g. runs/ported/autoencoder_ported.pt from "
        "port_onnx_weights.py); fresh optimizer/discriminators, step starts at 0. Ignored if --resume is set.",
    )
    p.add_argument(
        "--freeze_decoder",
        action="store_true",
        help="keep the decoder fixed and only train the encoder, e.g. to fine-tune a new encoder "
        "against Supertone's real (ported) decoder for a new language. Requires --init_ckpt or --resume.",
    )
    p.add_argument(
        "--calibrate_batches",
        type=int,
        default=50,
        help="batches used to refit generator.latent_mean/std from the final encoder before saving ckpt_final.pt",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def save_ckpt(path, step, generator, mpd, mrd, opt_g, opt_d):
    atomic_save(
        {
            "step": step,
            "generator": generator.state_dict(),
            "mpd": mpd.state_dict(),
            "mrd": mrd.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
        },
        path,
    )


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if already_finished(args.resume, out_dir):
        print(f"{out_dir}/ckpt_final.pt exists; stage 1 already finished, skipping.")
        return
    args.resume = resolve_resume(args.resume, out_dir, fallback=args.continue_from)
    setup_torch(args.seed, cudnn_benchmark=True)  # fixed-length crops: autotuning pays off

    cfg = load_model_config(args.config)
    segment_samples = int(round(args.segment_seconds * cfg.ae.sample_rate / cfg.ae.hop_length)) * cfg.ae.hop_length

    dataset = AutoencoderDataset(args.filelist, args.root_dir, cfg.ae.sample_rate, segment_samples)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=autoencoder_collate,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        pin_memory=device.type == "cuda",
    )

    generator = SpeechAutoencoder(cfg.ae).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResolutionDiscriminator().to(device)
    mel_loss_fn = MultiResolutionMelLoss(cfg.ae.sample_rate, f_max=args.band_limit_hz).to(device)
    if args.band_limit_hz:
        print(f"band limit: target and output low-passed at {args.band_limit_hz:.0f} Hz before every loss")

    step = 0
    if args.resume:
        print(f"resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        generator.load_state_dict(ckpt["generator"])
        mpd.load_state_dict(ckpt["mpd"])
        mrd.load_state_dict(ckpt["mrd"])
        step = ckpt["step"]
    elif args.init_ckpt:
        generator.load_state_dict(torch.load(args.init_ckpt, map_location=device)["generator"])
        # loaded stats (if any) describe whatever encoder produced them, not this run's encoder --
        # always recomputed from the actual trained encoder before saving ckpt_final.pt below.
        generator.latent_stats_fitted.fill_(False)

    if args.freeze_decoder:
        if not (args.resume or args.init_ckpt):
            print("warning: --freeze_decoder with a randomly-initialized decoder; pass --init_ckpt "
                  "with a ported checkpoint to freeze a real, pretrained decoder instead.")
        for p in generator.decoder.parameters():
            p.requires_grad_(False)

    trainable_g_params = [p for p in generator.parameters() if p.requires_grad]
    opt_g = torch.optim.AdamW(trainable_g_params, lr=args.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()), lr=args.lr, betas=(0.8, 0.99)
    )
    if args.resume:
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])

    def infinite(loader):
        while True:
            yield from loader

    data_iter = infinite(loader)

    def set_train_mode():
        generator.train()
        if args.freeze_decoder:
            # a frozen decoder must also keep its BatchNorm running stats frozen: in train
            # mode out_bn would normalize with batch statistics and keep overwriting the
            # pretrained running_mean/var, silently drifting the ported decoder.
            generator.decoder.eval()
        mpd.train()
        mrd.train()

    set_train_mode()
    logger = TrainLogger(out_dir, "stage1-autoencoder", args.iters, step)

    while step < args.iters:
        wav = next(data_iter).to(device, non_blocking=True)
        with autocast(device, args.precision):
            recon, _latent = generator(wav)
        recon = recon.float()
        min_len = min(wav.shape[-1], recon.shape[-1])
        wav, recon = wav[..., :min_len], recon[..., :min_len]
        if args.band_limit_hz:
            wav = lowpass_fft(wav, cfg.ae.sample_rate, args.band_limit_hz)
            recon = lowpass_fft(recon, cfg.ae.sample_rate, args.band_limit_hz)

        # --- discriminator step ---
        with autocast(device, args.precision):
            mpd_real, _ = mpd(wav)
            mpd_fake, _ = mpd(recon.detach())
            mrd_real, _ = mrd(wav)
            mrd_fake, _ = mrd(recon.detach())
            loss_d = discriminator_lsgan_loss(mpd_real, mpd_fake) + discriminator_lsgan_loss(mrd_real, mrd_fake)

        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        # --- generator step ---
        with autocast(device, args.precision):
            mpd_real, mpd_real_feats = mpd(wav)
            mpd_fake, mpd_fake_feats = mpd(recon)
            mrd_real, mrd_real_feats = mrd(wav)
            mrd_fake, mrd_fake_feats = mrd(recon)

            loss_recon = mel_loss_fn(recon, wav)
            loss_adv = generator_lsgan_loss(mpd_fake) + generator_lsgan_loss(mrd_fake)
            loss_fm = feature_matching_loss(mpd_real_feats, mpd_fake_feats) + feature_matching_loss(
                mrd_real_feats, mrd_fake_feats
            )
            loss_g = args.lambda_recon * loss_recon + args.lambda_adv * loss_adv + args.lambda_fm * loss_fm

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()

        if step % args.log_every == 0:
            logger.log(
                step,
                G=loss_g.item(),
                recon=loss_recon.item(),
                adv=loss_adv.item(),
                fm=loss_fm.item(),
                D=loss_d.item(),
            )
        step += 1
        if step % args.ckpt_every == 0:
            save_ckpt(out_dir / f"ckpt_{step}.pt", step, generator, mpd, mrd, opt_g, opt_d)
            prune_checkpoints(out_dir, args.keep_last)

    print(f"Refitting latent_mean/std over {args.calibrate_batches} batches before saving ckpt_final.pt...")
    generator.eval()
    calib_latents = []
    with torch.no_grad():
        for _ in range(args.calibrate_batches):
            wav = next(data_iter).to(device)
            calib_latents.append(generator.encoder(wav).cpu())
    generator.fit_latent_stats(calib_latents)

    save_ckpt(out_dir / "ckpt_final.pt", step, generator, mpd, mrd, opt_g, opt_d)
    logger.write_status(f"[stage1-autoencoder] finished at step {step}; wrote ckpt_final.pt")
    print(f"wrote {out_dir / 'ckpt_final.pt'}")


if __name__ == "__main__":
    main()
