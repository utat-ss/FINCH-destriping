"""Offline checks for continuous reconstruction, split policy and the U-Net."""

# stdlib
import importlib
import json
import math

# external
import numpy as np
import pytest
import scipy.io
import torch

# project
from destriping.data.scenes import CUPRITE_BANDS
from destriping.restoration_metrics import evaluate, metrics


@pytest.fixture(name="baseline")
def baseline_module():
    """Load the genuine backbone only in environments with Diffusers."""
    pytest.importorskip("diffusers")
    return importlib.import_module("destriping.supervised")


def test_identity_and_zero_vectors():
    """Undefined angles are counted and never assigned a perfect score."""
    x = torch.full((1, 1, 3, 12, 13), -1.0)
    meta = dict(source_min=0, source_max=10)
    result = metrics(x, x, meta)
    assert result["ssim"] == pytest.approx(1)
    assert result["psnr_db"] == math.inf
    assert result["sam_deg"] is None and result["sam_excluded"] == 156
    assert result["mse"] == result["rmse"] == 0


def test_physical_space_angle_and_range():
    """Signed opposites become orthogonal after inverse scaling."""
    clean = torch.ones(2, 1, 2, 11, 11)
    clean[:, :, 1] = -1
    meta = dict(source_min=[0, 1], source_max=[1, 2])
    result = metrics(-clean, clean, meta)
    assert result["sam_deg"] == pytest.approx((90 + math.degrees(math.acos(0.8))) / 2)
    assert result["raw_rmse"] == pytest.approx(1)
    assert result["psnr_db"] == 0
    assert result["rmse"] == 2 and result["mse"] == 4
    assert metrics(-clean, clean, meta, 4)["psnr_db"] == pytest.approx(6.0206)
    outside = metrics(clean * 2, clean, meta)
    assert outside["out_of_range_fraction"] == 1
    assert outside["rmse"] == 1
    with pytest.raises(ValueError):
        metrics(clean * float("nan"), clean, meta)


def test_band_average():
    """One unchanged and one changed constant band get equal weight."""
    clean = torch.zeros(1, 1, 2, 12, 13)
    restored = clean.clone()
    restored[:, :, 1] = 1
    score = metrics(restored, clean, dict(source_min=0, source_max=1))
    assert score["ssim"] == pytest.approx((1 + 4.0004 / 5.0004) / 2)


def test_balanced_fixed_splits(tmp_path, monkeypatch, baseline):
    """Use miniature scenes in one directory including an unmapped decoy."""
    paths = {}
    for i, name in enumerate(baseline.SHAPES):
        if name in ("ksc", "cuprite"):
            continue
        shape = (188 if name == "cuprite_188" else 34, 33, 35 + i)
        monkeypatch.setitem(baseline.SHAPES, name, shape)
        path = tmp_path / f"{name}.mat"
        scipy.io.savemat(
            path, {"data": np.arange(np.prod(shape), dtype=np.float32).reshape(shape)}
        )
        paths[name] = path
    paths["cuprite_188"].with_suffix(".bands.json").write_text(
        json.dumps({"source_bands_one_based": CUPRITE_BANDS}), encoding="utf8"
    )
    (tmp_path / "decoy.mat").touch()
    splits = baseline.build_splits(paths, 2)
    for split, dataset in splits.items():
        assert [patch["scene"] for patch in dataset] == list(baseline.SPLITS[split]) * 2
        before = list(dataset)
        dataset.set_epoch(1)
        for old, new in zip(before, dataset):
            assert not new["normalization"]["synthetic_empty"]
            assert torch.equal(old["corrupted_input"], new["corrupted_input"]) == (
                split != "train"
            )
            if split != "train":
                assert torch.equal(old["input"], new["input"])
    with pytest.raises(ValueError, match="Repeated"):
        baseline.build_splits(dict(paths, botswana=paths["indian_pines"]), 2)
    with pytest.raises(ValueError, match="shape"):
        baseline.build_splits(dict(paths, salinas=paths["botswana"]), 2)
    with pytest.raises(ValueError, match="exactly"):
        baseline.build_splits(dict(paths, ksc=paths["salinas"]), 2)
    paths["salinas"].with_suffix(".bands.json").write_text(
        json.dumps(
            {"source_bands_one_based": list(range(1, 35)), "parent": "indian_pines"}
        ),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="families"):
        baseline.build_splits(paths, 2)


def test_optimizer_guard(baseline):
    """Check update direction and reject NaNs before touching parameters."""
    layer = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(layer.weight)
    optimizer = torch.optim.Adam(layer.parameters(), lr=baseline.LEARNING_RATE)
    y = torch.ones(1, 1)
    loss, norm = baseline.optimization_step(layer, optimizer, y, -y)
    assert loss == 4 and norm == 4
    weight = layer.weight.detach().clone()
    assert weight.item() == pytest.approx(1e-4)
    with pytest.raises(FloatingPointError):
        baseline.optimization_step(layer, optimizer, y, y * float("nan"))
    assert torch.equal(weight, layer.weight)


def test_residual_contract(baseline):
    """Verify subtraction direction, no clipping and no broadcasting."""
    y = torch.tensor([1.0])
    x = -y
    assert baseline.residual_loss(2 * y, y, x) == 0
    assert baseline.residual_loss(3 * y, y, x) == 1
    with pytest.raises(ValueError):
        baseline.residual_loss(y, y, x[None])


def test_native_zero_head(baseline):
    """Exercise the native zero head and batched time embedding."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = baseline.ResidualUNet().to(device)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 41336641
    y = torch.rand(2, 1, 32, 32, 32, device=device)
    times = []
    hook = model.backbone.register_forward_pre_hook(
        lambda _, args: times.append(args[1])
    )
    result = evaluate(model, y, -y, dict(source_min=0, source_max=1))
    hook.remove()
    assert times[0].shape == (2,) and not times[0].any()
    assert result["clean_input_rmse"] == 0
    assert result["identity"] == result["restored"]
    with pytest.raises(ValueError):
        model(y[0])
