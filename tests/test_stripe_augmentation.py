"""Stripe geometry, precision and reproducibility checks."""

# external
import numpy as np
import pytest
import torch

# project
from destriping.augmentation_pipeline.apply_stripes import add_stripes

SOLID = dict(
    stripe_frequency=0.4,
    stripe_intensity=0.1,
    fragmented=False,
    clusters=False,
    by_layers=False,
)
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


def test_layouts():
    """Use distinct axis lengths and an identifiable spectral channel."""
    scene = np.arange(7 * 15 * 3, dtype=np.float32).reshape(7, 15, 3)
    scene[:, :, 1] = 7
    original = scene.copy()
    tensor = torch.from_numpy(scene).permute(2, 0, 1).unsqueeze(0)
    actual = add_stripes(scene, SOLID, seed=5)
    expected = add_stripes(tensor, SOLID, seed=5)
    np.testing.assert_array_equal(scene, original)
    np.testing.assert_allclose(actual, expected[0].permute(1, 2, 0).numpy())
    np.testing.assert_array_equal(actual[:, :, 1], scene[:, :, 1])
    assert not np.shares_memory(scene, actual)
    assert actual.shape == (7, 15, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_columns_and_scale(device):
    """Preserve small offsets and affine equivariance without touching input."""
    scene = torch.linspace(0, 0.1, 315, device=device).reshape(1, 3, 7, 15)
    original = scene.clone()
    state = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
    result = add_stripes(scene, SOLID, seed=42)
    assert torch.equal(scene, original)
    assert result.data_ptr() != scene.data_ptr()
    assert result.device == scene.device and result.dtype == scene.dtype
    assert torch.equal(result, add_stripes(scene, SOLID, seed=42))
    assert not torch.equal(result, add_stripes(scene, SOLID, seed=43))
    assert torch.equal(
        state, torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
    )
    delta = result - scene
    assert 0 < delta.max() < 0.5
    assert torch.all((delta > 0).sum(-1) == 6)
    assert torch.equal(delta > 0, (delta[:, :1, :1] > 0).expand_as(delta))
    torch.testing.assert_close(delta, delta[:, :, :1].expand_as(delta))
    scaled = add_stripes(9 * scene - 1, SOLID, seed=42)
    torch.testing.assert_close(scaled, 9 * result - 1, atol=2e-6, rtol=1e-5)


def test_fragments():
    """Every chosen column has one segment and independent band masks."""
    x = torch.arange(4 * 11 * 20, dtype=torch.float32).reshape(1, 4, 11, 20)
    changed = add_stripes(x, seed=91) != x
    assert (changed.any(-2).sum(-1) == 10).all()
    assert not torch.equal(changed[0, 0], changed[0, 1])
    assert (changed.sum(-2) < 11).any()
    starts = changed.int().diff(
        dim=-2, prepend=torch.zeros_like(changed[..., :1, :], dtype=torch.int32)
    )
    assert ((starts == 1).sum(-2) <= 1).all()


@pytest.mark.parametrize("option", ["stripe_intensity", "stripe_frequency"])
def test_disabled(option):
    """Zero strength or frequency yields an independent identical output."""
    x = np.arange(120).reshape(5, 8, 3)
    np.testing.assert_array_equal(add_stripes(x, {option: 0}, seed=2), x)


def test_invalid():
    """Reject ambiguous layouts, nonfinite values and conflicting RNGs."""
    for bad in [
        torch.ones(2, 3, 4, 5),
        torch.ones(3, 4, 5),
        np.full((3, 4, 5), np.nan),
    ]:
        with pytest.raises(ValueError):
            add_stripes(bad)
    with pytest.raises(ValueError):
        add_stripes(torch.ones(1, 2, 3, 4), seed=2, generator=torch.Generator())
    with pytest.raises(ValueError):
        add_stripes(torch.ones(1, 2, 3, 4), {"snp_noise": True})


def _fixed_offsets(*shape, dtype, device, generator):
    assert generator.device == device
    return torch.full(shape, 0.125, dtype=dtype, device=device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_device_parity(monkeypatch):
    """Compare fixed offsets and a full mask without relying on RNG parity."""
    monkeypatch.setattr(torch, "randn", _fixed_offsets)
    cube = torch.arange(2 * 5 * 9, dtype=torch.float32).reshape(1, 2, 5, 9)
    config = dict(SOLID, stripe_frequency=1)
    expected = cube + 44 * 0.125 * 0.1
    for device in ("cpu", "cuda"):
        result = add_stripes(cube.to(device), config, seed=17)
        torch.testing.assert_close(result.cpu(), expected)


def test_legacy_and_explicit_layout():
    """Keep NumPy mixed noise opt-in and accept explicit DHW samples."""
    x = np.arange(72, dtype=np.float32).reshape(3, 4, 6)
    hw = np.moveaxis(x, 0, -1)
    y = add_stripes(x, layout="DHW", seed=101)
    np.testing.assert_array_equal(y, np.moveaxis(add_stripes(hw, seed=101), -1, 0))
    mixed = add_stripes(hw, {"gaussian_noise": True, "snp_noise": True})
    assert mixed.shape == hw.shape and np.isfinite(mixed).all()
