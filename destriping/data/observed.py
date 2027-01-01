"""Single-patch, observation-only scaling and source-unit reconstruction."""

# external
import torch

from .normalization import SceneRange


def _validate(observed):
    if observed.ndim != 3 or observed.numel() == 0:
        raise ValueError("Expected one nonempty DHW patch")
    if (
        observed.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(observed).all()
    ):
        raise ValueError("Expected finite FP32 or FP64 observations")


def observed_scale(observed, method="N1"):
    """Estimate one signed affine transform across the complete DHW patch."""
    _validate(observed)
    if method not in ("N1", "N2"):
        raise ValueError("Expected N1 or N2")
    low, high = torch.aminmax(observed)
    if method == "N2":
        values = observed.flatten().double()
        limits = torch.quantile(values, values.new_tensor([0.005, 0.995]))
        low, high = limits.to(observed.dtype).unbind()
    lo, hi = low.item(), high.item()
    # Avoid exaggerating numerical jitter. If percentiles collapse despite
    # outliers, retain the observed range before applying the precision floor.
    floor = 32 * torch.finfo(observed.dtype).eps * max(1.0, abs(lo), abs(hi))
    if hi - lo <= floor:
        lo, hi = (v.item() for v in torch.aminmax(observed))
        floor = 32 * torch.finfo(observed.dtype).eps * max(1.0, abs(lo), abs(hi))
        if hi - lo <= floor:
            mid = (lo + hi) * 0.5
            lo, hi = mid - floor, mid + floor
    scale = SceneRange(lo, hi)
    signed = (observed.clamp(lo, hi) - lo) / (hi - lo) * 2 - 1
    if not torch.isfinite(signed).all():
        raise ValueError("Unrepresentable patch range")
    return signed, scale


def raw_identity(observed):
    """Return original measurements without a potentially lossy round trip."""
    _validate(observed)
    return observed.clone()


def restore_observed(observed, reconstruct, method="N1", *, subtract_residual=False):
    """Apply a signed DHW reconstruction callable and return source units.

    Subtracting the estimated correction from the unbounded input retains any intensity
    beyond the clipped limits, including stripe offsets.

    """
    signed, scale = observed_scale(observed, method)
    restored = reconstruct(signed.clone())
    if restored.shape != signed.shape or not torch.isfinite(restored).all():
        raise ValueError("Expected a finite aligned reconstruction")
    if subtract_residual:
        return observed - (signed - restored) * ((scale.high - scale.low) / 2)
    return scale.inverse(restored)
