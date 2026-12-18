import torch

from training.losses import (
    MultiResolutionMelLoss,
    discriminator_lsgan_loss,
    feature_matching_loss,
    generator_lsgan_loss,
    lowpass_fft,
)


def test_mel_loss_zero_for_identical_signals():
    torch.manual_seed(0)
    loss_fn = MultiResolutionMelLoss(sample_rate=8000, configs=((256, 16), (512, 32)))
    wav = torch.randn(1, 8000)
    loss = loss_fn(wav, wav)
    assert loss.item() < 1e-5


def test_mel_loss_positive_for_different_signals():
    torch.manual_seed(0)
    loss_fn = MultiResolutionMelLoss(sample_rate=8000, configs=((256, 16),))
    wav1 = torch.randn(1, 8000)
    wav2 = torch.randn(1, 8000)
    loss = loss_fn(wav1, wav2)
    assert loss.item() > 0


def test_discriminator_lsgan_loss_zero_at_optimum():
    real = [torch.ones(4, 1)]
    fake = [-torch.ones(4, 1)]
    loss = discriminator_lsgan_loss(real, fake)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_generator_lsgan_loss_zero_at_optimum():
    fake = [torch.ones(4, 1)]
    loss = generator_lsgan_loss(fake)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_feature_matching_loss_zero_for_identical_features():
    feats = [[torch.randn(2, 3), torch.randn(2, 5)]]
    loss = feature_matching_loss(feats, feats)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_feature_matching_loss_detaches_real():
    real = [[torch.randn(2, 3, requires_grad=True)]]
    fake = [[torch.randn(2, 3, requires_grad=True)]]
    loss = feature_matching_loss(real, fake)
    loss.backward()
    assert fake[0][0].grad is not None
    assert real[0][0].grad is None  # real branch is detached inside the loss


def _tone(freq, sr=8000, n=8000):
    # float64 phase: in float32, 2*pi*f*t loses precision and smears the tone into neighbouring bins
    t = torch.arange(n, dtype=torch.float64) / sr
    return torch.sin(2 * torch.pi * freq * t).unsqueeze(0).float()


def test_lowpass_fft_removes_only_content_above_cutoff():
    sr = 8000
    low, high = _tone(500, sr), _tone(3000, sr)
    out = lowpass_fft(low + high, sr, 2000)
    assert out.shape == low.shape
    assert torch.allclose(out, low, atol=1e-4)


def test_lowpass_fft_passes_gradients():
    x = torch.randn(2, 1024, requires_grad=True)
    lowpass_fft(x, 8000, 2000).pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_mel_loss_f_max_ignores_content_above_it():
    sr, cfg = 8000, ((256, 16), (512, 32))
    base = _tone(500, sr)
    with_hiss = base + 0.3 * _tone(3500, sr)
    full = MultiResolutionMelLoss(sample_rate=sr, configs=cfg)
    capped = MultiResolutionMelLoss(sample_rate=sr, configs=cfg, f_max=2500)
    assert full(with_hiss, base).item() > 0.05
    assert capped(with_hiss, base).item() < 0.01
    # how stage 1 uses it: both sides low-passed, mel bands only up to the cutoff
    assert capped(lowpass_fft(with_hiss, sr, 2500), lowpass_fft(base, sr, 2500)).item() < 1e-4
