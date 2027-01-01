"""Matched normalization and clean-control training checks."""

# stdlib
import importlib

# external
import numpy as np
import pytest
import torch
from scipy.io import savemat

# project
from destriping.data.data_cube import HyperSpectralDataCube
from destriping.data.normalization import SceneRange


@pytest.fixture(name="experiment")
def training_module():
    """Import the supervised pipeline only with its genuine backbone."""
    pytest.importorskip("diffusers")
    return importlib.import_module("destriping.train_supervised")


def test_unbounded_pair(experiment):
    """An observed range of two to six must preserve a clean zero."""
    x = torch.tensor([[[0.0, 3.0, 6.0, 8.0]]])
    y = torch.tensor([[[2.0, 3.0, 6.0, 6.0]]])
    z, target, control, scale = experiment.matched_pair(x, y)
    assert scale == SceneRange(2, 6)
    assert target.flatten().tolist() == [-2, -0.5, 1, 2]
    assert torch.equal(z[x == y], target[x == y])
    assert torch.equal((z - target) * 2, y - x)
    assert torch.equal(scale.inverse(target), x)
    assert torch.equal(control, x / 4 - 1)
    with pytest.raises(ValueError):
        experiment.matched_pair(x, y[..., :2])


@pytest.mark.parametrize("delta", [0.0, 1e-6])
def test_flat_pair(delta, experiment):
    """A near-flat observation has a finite, invertible guarded span."""
    y = torch.full((2, 4, 3), 5.0)
    y[0, 0, 0] += delta
    x = y - 1
    z, target, control, scale = experiment.matched_pair(x, y)
    assert torch.isfinite(z - target).all() and torch.isfinite(control).all()
    torch.testing.assert_close(scale.inverse(z), y)
    torch.testing.assert_close(scale.inverse(target), x)


def test_matched_update(experiment):
    """Check both loss terms, finite gradients and checkpoint provenance."""
    x = torch.tensor([[[[0.0, 3.0, 6.0]]]])
    y = torch.tensor([[[[2.0, 3.0, 6.0]]]])
    a, b, meta = SceneRange(0, 8).normalize_pair(x, y)
    sample = dict(
        raw_clean=x, raw_observed=y, input=a, corrupted_input=b, normalization=meta
    )
    model = torch.nn.Conv3d(1, 1, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    stats = experiment.matched_update(
        model, torch.optim.Adam(model.parameters()), sample
    )
    assert stats["target_below"] == 1 and stats["weight_ratio"] == 4
    assert stats["stripe_loss"] == pytest.approx(5.25 / 3)
    assert stats["clean_loss"] == pytest.approx(2 / 3)
    assert stats["loss"] == pytest.approx(6.25 / 3)
    assert torch.isfinite(model.weight.grad).all()
    config = experiment.checkpoint(model, 1, dict(experiment.N1_CONFIG))["config"]
    assert config["normalization"] == "N1" and "standalone" in config["clean_control"]


def test_matched_sampling(tmp_path):
    """Requesting raw data keeps the N0 sample and random streams intact."""
    path = tmp_path / "synthetic.mat"
    savemat(path, {"data": np.arange(35**3, dtype=np.float32).reshape((35,) * 3)})
    options = dict(seed=123, percentage_of_empty_cubes=0)
    default = HyperSpectralDataCube(path, **options)[2]
    source = HyperSpectralDataCube(path, include_raw=True, **options)
    sample = source[2]
    assert "raw_clean" not in default
    for key in ("input", "corrupted_input"):
        assert torch.equal(sample[key], default[key])
    for key in ("raw_clean", "raw_observed"):
        assert torch.equal(sample[key], source[2][key])
    for key in ("origin_dhw", "stripe_seed"):
        assert default["normalization"][key] == sample["normalization"][key]
