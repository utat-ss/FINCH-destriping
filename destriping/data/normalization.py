"""Signed normalization using shared clean scene limits."""

# stdlib
import math
from dataclasses import dataclass

# external
import torch


@dataclass(frozen=True)
class SceneRange:
    """Fixed limits for a single scene or precomputed training-only bounds."""

    low: float
    high: float

    def __post_init__(self):
        if not math.isfinite(self.high - self.low) or self.high <= self.low:
            raise ValueError("Expected finite limits and a nonconstant scene")

    @classmethod
    def fit(cls, cube):
        """Compute limits before cropping or corruption."""
        low, high = torch.aminmax(cube)
        return cls(low.item(), high.item())

    def inverse(self, signed):
        """Recover unclipped intensities to floating-point precision."""
        return (signed + 1) * 0.5 * (self.high - self.low) + self.low

    def normalize_pair(self, clean, corrupted):
        """Return bounded targets, observations and pre-clamp counts."""
        if clean.shape != corrupted.shape or clean.device != corrupted.device:
            raise ValueError("Expected matching shapes and devices")
        pair = torch.stack((clean, corrupted))
        if not pair.is_floating_point() or not torch.isfinite(pair).all():
            raise ValueError("Expected finite floating-point samples")
        below = (pair < self.low).flatten(1).sum(1)
        above = (pair > self.high).flatten(1).sum(1)
        bounded = pair.clamp(self.low, self.high)
        signed = (bounded - self.low) / (self.high - self.low) * 2 - 1
        if not torch.isfinite(signed).all():
            raise ValueError("Nonfinite normalized samples")
        metadata = {
            "source_min": self.low,
            "source_max": self.high,
            "method": "signed_minmax",
        }
        for i, label in enumerate(("clean", "corrupted")):
            metadata[label + "_clipped_low"] = below[i]
            metadata[label + "_clipped_high"] = above[i]
            metadata[label + "_clipped_fraction"] = (
                below[i] + above[i]
            ) / clean.numel()
        return signed[0], signed[1], metadata
