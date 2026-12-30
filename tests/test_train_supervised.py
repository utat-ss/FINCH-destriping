"""Controlled run checks without invoking an optimizer."""

# stdlib
import importlib

# external
import numpy as np
import pytest
import scipy.io
import torch

# project
from destriping.data.data_cube import HyperSpectralDataCube


@pytest.fixture(name="experiment")
def experiment_module():
    """Require the supervised environment."""
    pytest.importorskip("diffusers")
    return importlib.import_module("destriping.train_supervised")


def test_positive_column_removal(experiment):
    """Correct isolated bright columns without changing a spatial row ramp."""
    clean = (
        torch.arange(12, dtype=torch.float32)
        .reshape(1, 1, 1, 12, 1)
        .expand(1, 1, 2, 12, 11)
    )
    noisy = clean.clone()
    noisy[..., 0, :, 5] += 4
    noisy[..., 1, :, 0] += 2
    assert torch.equal(experiment.column_bias(noisy), clean)
    assert not torch.equal(noisy, clean)


def test_origin_replay(tmp_path, experiment):
    """Saved zero-based starts must recover the exact unscaled target."""
    path = tmp_path / "fixed.mat"
    raw = np.arange(37 * 41 * 45, dtype=np.float32).reshape(37, 41, 45)
    scipy.io.savemat(path, {"data": raw})
    dataset = HyperSpectralDataCube(path, train=False, seed=42)
    patch = dataset[7]
    info = experiment.record(dict(patch, scene="fixed", patch_index=7))
    d, h, w = info["d"], info["h"], info["w"]
    expected = raw[d : d + 32, h : h + 32, w : w + 32] / raw.max() * 2 - 1
    np.testing.assert_allclose(patch["input"][0].numpy(), expected, atol=1e-6)
    dataset.set_epoch(2)
    assert torch.equal(dataset[7]["corrupted_input"], patch["corrupted_input"])


def test_pooled_validation(experiment, tmp_path):
    """Verify pooled RMSE, strict improvement and clean controls."""
    x = torch.zeros(1, 1, 32, 32, 32)
    fixed = [(x, x + v, dict(source_min=0, source_max=8)) for v in (0.25, 0.75)]
    rows = experiment.validate(lambda y: y, fixed, "identity", 0, tmp_path)
    result = experiment.summarize(rows)
    assert result["rmse"] == pytest.approx(np.sqrt(0.3125))
    assert result["raw_rmse"] == pytest.approx(4 * np.sqrt(0.3125))
    assert result["improved_pct"] == result["clean_rmse"] == 0
    with pytest.raises(FloatingPointError):
        experiment.validate(lambda y: y * float("nan"), fixed, "invalid", 0, tmp_path)


def test_step_limit_and_no_overwrite(experiment, tmp_path):
    """Fail before GPU setup for invalid budgets or existing destinations."""
    for steps in (0, 101, 1100):
        with pytest.raises(ValueError):
            experiment.run({}, tmp_path, steps)
    with pytest.raises(FileExistsError):
        experiment.run({}, tmp_path, 100)


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_penalty_and_gradients(experiment, weight):
    """Check loss, forward count, analytic gradient and SGD update."""
    layer = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(layer.weight)
    calls = []
    layer.register_forward_pre_hook(lambda _, args: calls.append(args[0]))
    opt = torch.optim.SGD(layer.parameters(), lr=0.01)
    y, x = torch.tensor([[3.0]]), torch.tensor([[2.0]])
    log = {}
    total, _ = experiment.optimization_step(layer, opt, y, x, weight, log=log)
    # At w=1, stripe loss is (3w-1)^2, clean loss is (2w)^2.
    assert total.item() == 4 + weight * 4
    assert log == dict(
        stripe_loss=4, clean_loss=4 if weight else None, total_loss=4 + weight * 4
    )
    assert calls == ([y, x] if weight else [y])
    assert layer.weight.grad.item() == 12 + weight * 8
    assert layer.weight.item() == pytest.approx(1 - 0.01 * (12 + weight * 8))


@pytest.mark.parametrize("weight", [-1, float("inf"), -float("inf"), float("nan")])
def test_invalid_weight(experiment, weight, tmp_path):
    """Reject invalid weights before touching the output folder or CUDA."""
    with pytest.raises(ValueError, match="clean_loss_weight"):
        experiment.run({}, tmp_path, clean_loss_weight=weight)


def test_checkpoint_replay(experiment, tmp_path):
    """Check seeded initialization and safe metadata round trip."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = torch.nn.Linear(4, 3)
        config = dict(
            seed=42,
            validation_seed=experiment.SEED,
            clean_loss_weight=0.5,
            initial_sha256=experiment.fingerprint(model),
        )
        path = tmp_path / "fixed.pt"
        torch.save(experiment.checkpoint(model, 600, config), path)
        saved = torch.load(path, weights_only=True)
        assert saved["step"] == 600 and saved["config"] == config
        torch.manual_seed(42)
        assert experiment.fingerprint(torch.nn.Linear(4, 3)) == config["initial_sha256"]
        assert experiment.fingerprint(torch.nn.Linear(4, 3)) != config["initial_sha256"]
