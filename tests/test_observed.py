"""Test patch scaling and common source-unit evaluation."""

# stdlib
import inspect

# external
import pytest
import torch

# project
from destriping.data.normalization import SceneRange
from destriping.data.observed import observed_scale, raw_identity, restore_observed
from destriping.restoration_metrics import metrics


def test_observed_interface():
    """No external bounds or target arguments can affect inference."""
    assert list(inspect.signature(observed_scale).parameters) == ["observed", "method"]
    assert list(inspect.signature(restore_observed).parameters) == [
        "observed",
        "reconstruct",
        "method",
        "subtract_residual",
    ]
    x = torch.arange(120, dtype=torch.float32).reshape(3, 5, 8) - 12
    original = x.clone()
    z, scale = observed_scale(x)
    assert z.shape == x.shape and z.dtype == x.dtype
    assert scale == SceneRange.fit(x)
    assert z[0].max() < 0 < z[-1].min()
    assert torch.equal(z, scale.normalize_pair(x, x)[0])
    torch.testing.assert_close(scale.inverse(z), x)
    out = raw_identity(x)
    assert torch.equal(x, out) and out.data_ptr() != x.data_ptr()
    assert torch.equal(x, original)


@pytest.mark.parametrize("method", ["N1", "N2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_flat_and_reproducible(method, dtype):
    """Keep flat and nearly flat patches finite and reversible."""
    x = torch.full((4, 6, 8), 7.0, dtype=dtype)
    for diff in (0, torch.finfo(dtype).eps * 8):
        x[0, 0, 0] += diff
        z, s = observed_scale(x, method)
        assert torch.isfinite(z).all() and z.abs().max() <= 1
        assert torch.equal(z, observed_scale(x, method)[0])
        torch.testing.assert_close(s.inverse(z), x)
        assert torch.equal(
            restore_observed(x, lambda t: t, method, subtract_residual=True), x
        )


def test_percentile_round_trip():
    """Distinguish hard tail clipping from an unclipped residual anchor."""
    x = torch.arange(1001, dtype=torch.float64).reshape(7, 11, 13)
    z, s = observed_scale(x, "N2")
    assert s == SceneRange(5, 995)
    assert z.min() == -1 and z.max() == 1
    torch.testing.assert_close(restore_observed(x, lambda t: t, "N2"), x.clamp(5, 995))
    torch.testing.assert_close(
        restore_observed(x, lambda t: t - 0.2, "N2", subtract_residual=True), x - 99
    )
    assert torch.equal(raw_identity(x), x)
    rare = torch.zeros_like(x)
    rare[-1, -1, -1] = 10
    assert observed_scale(rare, "N2")[1] == SceneRange(0, 10)


def test_raw_metric_equivalence():
    """Use common scene bounds for scoring after different input scales."""
    x = torch.arange(432, dtype=torch.float64).reshape(3, 12, 12)
    y = x + 10
    scores = []
    for method in ("N1", "N2"):
        z = restore_observed(y, lambda t: t, method, subtract_residual=True)
        result = metrics(
            (z / 500 - 1)[None, None],
            (x / 500 - 1)[None, None],
            dict(source_min=0, source_max=1000),
        )
        assert result["raw_rmse"] == pytest.approx(
            (z - x).square().mean().sqrt().item()
        )
        assert result["psnr_db"] == pytest.approx(40.0)
        scores.append(result)
    assert scores[0] == scores[1]


def test_invalid_patch():
    """Reject nonfinite data, integer inputs, batches and oracle labels."""
    x = torch.ones(3, 5, 8)
    for bad in (x.long(), x[None], x * float("nan"), x[:0]):
        with pytest.raises(ValueError):
            observed_scale(bad)
    with pytest.raises(ValueError):
        observed_scale(x, "N0")
