"""Controlled run checks with synthetic inputs and lightweight CPU models."""

# stdlib
import csv
import importlib
import json
import sys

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


def test_matched_validation(experiment, tmp_path):
    """Score raw targets across unequal spans with independent clean
    controls."""
    x = torch.tensor([[[[0.0, 4.0]]]])
    y = torch.tensor([[[[2.0, 4.0]]]])
    samples = [
        dict(raw_clean=x, raw_observed=y),
        dict(raw_clean=x * 10, raw_observed=y * 10),
    ]
    fixed = experiment.matched_validation_inputs(samples, "cpu")
    inputs, bounds, _ = fixed
    assert torch.equal(inputs[0], inputs[1])
    np.testing.assert_array_equal(bounds, [[[2, 2], [20, 20]], [[0, 4], [0, 40]]])
    _, identity = experiment.validate_matched(lambda t: t, fixed, 0, tmp_path)
    assert identity["raw"] == pytest.approx(np.sqrt(101))
    assert identity["clean"] == 0
    rows, result = experiment.validate_matched(lambda t: t - 2, fixed, 1, tmp_path)
    assert result["clean"] == pytest.approx(np.sqrt((16 + 1600) / 2))
    assert rows[1]["raw"] == pytest.approx(np.sqrt(200))
    assert np.load(tmp_path / "unet_1.npy").min() == -3
    with pytest.raises(FloatingPointError):
        experiment.validate_matched(lambda t: t * np.nan, fixed, 2, tmp_path)


def test_matched_archive(experiment, tmp_path):
    """Compare both validation arrays after the calibration prefix."""
    x = torch.tensor([[[[0.0, 4.0]]]])
    y = x + 1
    samples = [dict(raw_clean=x, raw_observed=y)]
    pairs = np.stack([y.numpy(), x.numpy()])
    for filename, values in (("raw.npy", pairs), ("N1.npy", pairs * 0 + [-1, 1])):
        np.save(tmp_path / filename, np.repeat(values, 385, axis=1))
    experiment.matched_validation_inputs(samples, "cpu", tmp_path)
    with pytest.raises(AssertionError):
        experiment.matched_validation_inputs(
            [dict(raw_clean=x, raw_observed=y + 1)], "cpu", tmp_path
        )


class _TinyResidual(torch.nn.Module):
    """One learned scalar in place of the U-Net for CLI routing checks."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x):
        """Predict a residual proportional to the signed input."""
        return self.weight * x

    def reconstruct(self, x):
        """Return the predicted clean measurement."""
        return x - self(x)


def _csv(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(name="cpu_threads")
def limited_threads():
    """Limit small synthetic CPU operations and restore the previous setting."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.usefixtures("cpu_threads")
def test_cli_matched_replay(experiment, tmp_path, monkeypatch):
    """Exercise both real CLI paths, loaders, update loops and checkpoint
    selection."""
    supervised = importlib.import_module("destriping.supervised")
    paths = {}
    shape = (33, 34, 35)
    for split in ("train", "validation"):
        for scene in experiment.SPLITS[split]:
            path = tmp_path / f"{scene}.mat"
            cube = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            scipy.io.savemat(path, {"data": cube})
            paths[scene] = str(path)
            monkeypatch.setitem(supervised.SHAPES, scene, shape)
    config = tmp_path / "paths.json"
    config.write_text(json.dumps({"paths": paths}), encoding="utf8")
    monkeypatch.setattr(experiment, "ResidualUNet", _TinyResidual)
    monkeypatch.setattr(experiment, "check_space", lambda path: None)
    histories = []
    for mode, weight in [("N0", 0.0), ("N1", 0.5)]:
        folder = tmp_path / mode
        args = ["train", str(config), str(folder), "--steps", "100", "--device", "cpu"]
        if mode == "N1":
            args.extend(["--normalization", mode])
        monkeypatch.setattr(sys, "argv", args)
        experiment.main()
        run_config = json.loads((folder / "config.json").read_text(encoding="utf8"))
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        final = torch.load(folder / "step100.pt", map_location="cpu", weights_only=True)
        assert final["step"] == 100
        assert best["config"] == final["config"]
        assert json.loads(json.dumps(best["config"])) == run_config
        assert run_config["clean_loss_weight"] == weight
        history = _csv(folder / "training.csv")
        assert len(history) == 100
        histories.append(history)
        scores = _csv(folder / "validation.csv")
        if mode == "N1":
            assert run_config["normalization"] == "N1"
            assert "limits" not in run_config
            assert history[0]["clean_loss"] and "target_below" in history[0]
            assert len(history[0]["stripe_hash"]) == 64
            assert float(history[0]["stripe_loss"]) == pytest.approx(
                float(history[0]["residual_rms"]) ** 2
            )
            assert [r["step"] for r in scores] == ["0", "100"]
            assert best["step"] == int(
                min(scores, key=lambda r: float(r["raw"]))["step"]
            )
            assert np.load(folder / "unet_0.npy").shape == (2, 64, 32, 32, 32)
        else:
            assert run_config["normalization"] == "signed clean scene minmax"
            assert history[0]["clean_loss"] == ""
            assert [r["method"] for r in scores] == [
                "identity",
                "column",
                "unet",
                "unet",
            ]
    assert _csv(tmp_path / "N0/coordinates.csv") == _csv(
        tmp_path / "N1/coordinates.csv"
    )
    for a, b in zip(*histories):
        for key in ("scene", "index", "d", "h", "w", "stripe_seed"):
            assert a[key] == b[key]
