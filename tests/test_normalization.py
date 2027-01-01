"""Shared signed normalization and clipping tests."""

# external
import pytest
import torch

# project
from destriping.data.normalization import SceneRange


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inverse_and_clipping(device):
    """Check signed endpoints, inverse and separate saturation counts."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source = torch.tensor([-3.0, 1.0, 5.0], device=device)
    observed = torch.tensor([-4.0, 2.0, 9.0], device=device)
    bounds = SceneRange.fit(source)
    clean, noisy, stats = bounds.normalize_pair(source, observed)
    assert clean.tolist() == [-1, 0, 1]
    assert noisy.tolist() == [-1, 0.25, 1]
    assert clean.device == source.device and noisy.device == observed.device
    assert stats["corrupted_clipped_low"] == stats["corrupted_clipped_high"] == 1
    assert stats["clean_clipped_fraction"] == 0
    assert stats["corrupted_clipped_fraction"].item() == pytest.approx(2 / 3)
    torch.testing.assert_close(bounds.inverse(clean), source)
    torch.testing.assert_close(bounds.inverse(noisy), observed.clamp(-3, 5))
    assert observed.tolist() == [-4, 2, 9]
    patch = source[1:2]
    assert bounds.normalize_pair(patch, patch)[0].item() == 0


def test_invalid_ranges():
    """Fail fast on undefined scaling or nonfinite samples."""
    for value in [1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            SceneRange.fit(torch.tensor([1.0, value]))
    with pytest.raises(ValueError):
        SceneRange(0, 1).normalize_pair(torch.ones(1), torch.tensor([float("nan")]))
