"""Observation-only inference and calibration checks."""

# stdlib
import importlib
import inspect

# external
import pytest
import torch


@pytest.fixture(name="api")
def adaptive_module():
    """Use the production supervised environment."""
    pytest.importorskip("diffusers")
    return importlib.import_module("destriping.adaptive")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_observed_only(api, dtype):
    """Flat and low contrast inputs remain finite for each candidate."""
    assert list(inspect.signature(api.restore).parameters) == [
        "observed",
        "predict",
        "rule",
    ]
    x = torch.full((1, 1, 32, 32, 32), 0.3, dtype=dtype)
    for diff in (0, 1e-6):
        x[..., 3] += diff
        for k in api.FEATURES:
            z, a = api.restore(x, lambda y: y.clone(), api.Rule(k, 0, 1))
            assert z.shape == x.shape and z.dtype == dtype and torch.isfinite(z).all()
            assert 0 <= a <= 1
            if not diff:
                assert torch.equal(x, z)


def test_convex_endpoints(api):
    """Verify exact endpoint predictions and skipped inference."""
    x = torch.ones(1, 1, 32, 32, 32)
    assert api.blend(x, -x, 0) is x
    assert torch.equal(api.blend(x, -x, 1), -x)
    assert torch.equal(api.blend(x, -x, 0.5), x * 0)
    z, a = api.restore(x, None, api.Rule("column", 0, 0))
    assert torch.equal(x, z) and a == 0
    rule = api.Rule("tail", 1, 3)
    assert [rule.weight(t) for t in (-1, 2, 4)] == [0, 0.5, 1]
    for invalid in (-0.2, 1.1, float("nan")):
        with pytest.raises(ValueError):
            api.blend(x, x, invalid)
    with pytest.raises(ValueError):
        api.restore(x * float("nan"), None, rule)


@pytest.mark.parametrize("continuous", [True, False])
def test_calibration(api, continuous):
    """Check repeatability and block non-training calibration records."""
    rows = [
        dict(scene="salinas", column=i, base=i * i, cross=-i, delta=1)
        for i in (0.0, 0.5, 1.0)
    ]
    rule = api.fit(rows, "column", continuous)
    assert rule == api.fit(rows, "column", continuous)
    if continuous:
        assert api.errors(rows, rule).max() == 0
    rows[0]["scene"] = "indian_pines"
    with pytest.raises(ValueError, match="Training scenes"):
        api.fit(rows, "column", continuous)
