"""Continuous signed patch metrics with spectral angles in original units."""

# external
import torch
from torch.nn.functional import conv2d


def _band_ssim(x, y, span):
    """Average valid 11x11 Gaussian SSIM over pixels, bands and examples."""
    offsets = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    kernel = torch.softmax(-0.5 * (offsets / 1.5).square(), 0)
    window = torch.outer(kernel, kernel)[None, None]
    values = torch.cat([x, y, x.square(), y.square(), x * y])
    means = conv2d(values.reshape(-1, 1, *x.shape[-2:]), window)
    a, b, aa, bb, ab = means.chunk(5)
    c1, c2 = (0.01 * span) ** 2, (0.03 * span) ** 2
    luminance = (2 * a * b + c1) / (a.square() + b.square() + c1)
    contrast = (2 * (ab - a * b) + c2) / (aa - a.square() + bb - b.square() + c2)
    return (luminance * contrast).mean()


def _limit(samples, bound):
    value = torch.as_tensor(bound, device=samples.device, dtype=samples.dtype)
    if value.numel() not in (1, len(samples)):
        raise ValueError("Expected scalar or per-example limits")
    return value.reshape(-1, 1, 1, 1, 1)


def _inverse(samples, metadata):
    """Undo per-example signed scaling without clipping model predictions."""
    low = _limit(samples, metadata["source_min"])
    high = _limit(samples, metadata["source_max"])
    if not (torch.isfinite(high - low) & (high > low)).all():
        raise ValueError("Invalid source range")
    return low + (samples + 1) * (high - low) / 2


@torch.no_grad()
def metrics(restored, clean, metadata, data_range=2.0):
    """Measure B1DHW patches, excluding undefined angles from mean SAM."""
    if restored.shape != clean.shape or clean.ndim != 5 or clean.size(1) != 1:
        raise ValueError("Expected paired B1DHW tensors")
    if min(clean.shape[-2:]) < 11 or data_range <= 0:
        raise ValueError("SSIM requires 11x11 images and a positive range")
    x, y = restored.double(), clean.double()
    if not (torch.isfinite(x) & torch.isfinite(y)).all():
        raise ValueError("Nonfinite patch")
    mse = (x - y).square().mean()
    raw_x, raw_y = _inverse(x, metadata), _inverse(y, metadata)
    product = raw_x.norm(dim=2) * raw_y.norm(dim=2)
    valid = product > 0
    cosine = (raw_x * raw_y).sum(dim=2)[valid] / product[valid]
    angles = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
    return {
        "mse": mse.item(),
        "rmse": mse.sqrt().item(),
        "psnr_db": (10 * torch.log10(data_range**2 / mse)).item(),
        "raw_rmse": (raw_x - raw_y).square().mean().sqrt().item(),
        "sam_deg": angles.mean().item() if angles.numel() else None,
        "sam_excluded": (~valid).sum().item(),
        "ssim": _band_ssim(x + 1, y + 1, data_range).item(),
        "out_of_range_fraction": (x.abs() > 1).double().mean().item(),
        "minimum": x.min().item(),
        "maximum": x.max().item(),
    }


@torch.no_grad()
def evaluate(model, observation, clean, metadata):
    """Compare restoration with identity and check distortion on clean input."""
    model.eval()
    return {
        "identity": metrics(observation, clean, metadata),
        "restored": metrics(model.reconstruct(observation), clean, metadata),
        "clean_input_rmse": (model.reconstruct(clean) - clean)
        .square()
        .mean()
        .sqrt()
        .item(),
    }
