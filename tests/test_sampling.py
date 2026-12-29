"""Original band continuity, KSC quarantine and split protection."""

# stdlib
import importlib
import json

# external
import numpy as np
import pytest
import torch
from scipy.io import savemat

# project
from destriping.data.data_cube import HyperSpectralDataCube, check_split_files
from destriping.data.sampling import valid_starts
from destriping.data.scenes import CUPRITE_BANDS


def _scene(root, name, depth, bands=None):
    root.mkdir(exist_ok=True)
    path = root / f"{name}.mat"
    values = (
        np.arange(depth, dtype=np.float32)
        if bands is None
        else np.array(bands, dtype=np.float32)
    )
    savemat(path, {"data": np.broadcast_to(values[:, None, None], (depth, 32, 32))})
    if bands is not None:
        (root / "band_map.json").write_text(
            json.dumps({"source_bands_one_based": list(bands)}), encoding="utf8"
        )
    return path


def test_all_cuprite_starts():
    """Exactly 95 windows preserve continuous source measurements."""
    assert valid_starts(CUPRITE_BANDS, 188).tolist() == list(range(70)) + list(
        range(101, 104)
    ) + list(range(135, 157))


@pytest.mark.parametrize(
    "bands",
    [
        list(range(32)),
        list(range(1, 32)),
        [1] * 32,
        list(range(32, 0, -1)),
        [1.5] * 32,
        list(range(1, 17)) + list(range(18, 34)),
    ],
)
def test_broken_maps(bands):
    """Malformed or discontinuous coordinates cannot produce patches."""
    with pytest.raises(ValueError):
        valid_starts(bands, 32)


@pytest.mark.parametrize("mix", [False, True])
def test_real_sampler(tmp_path, mix):
    """A band-coded scene exposes any gap in the actual sampled targets."""
    _scene(tmp_path, "cuprite_188", 188, CUPRITE_BANDS)
    ds = HyperSpectralDataCube(
        tmp_path,
        train=mix,
        mix=mix,
        percentage_of_empty_cubes=0,
        val_len=128,
        train_len=128,
    )
    for index in range(128):
        clean = ds[index]["input"][0, :, 0, 0]
        recovered = (clean + 1) * 0.5 * 217 + 3
        torch.testing.assert_close(recovered.diff(), torch.ones(31), atol=3e-5, rtol=0)


def test_missing_map(tmp_path):
    """Refuse to treat filtered bands as adjacent without the map."""
    _scene(tmp_path, "cuprite_188", 188)
    with pytest.raises(ValueError, match="Missing Cuprite"):
        HyperSpectralDataCube(tmp_path)


def test_group_guard(tmp_path):
    """Prevent parent and derived scenes from crossing splits either way."""
    raw = _scene(tmp_path / "a", "cuprite", 224)
    derived = _scene(tmp_path / "b", "cuprite_188", 188, CUPRITE_BANDS)
    for left, right in [(raw, derived), (derived, raw)]:
        with pytest.raises(ValueError, match="disjoint"):
            check_split_files([left], [right])


def test_ksc_default(tmp_path):
    """Training excludes KSC even in mixed directories."""
    _scene(tmp_path, "KSC", 32)
    with pytest.raises(ValueError, match="KSC"):
        HyperSpectralDataCube(tmp_path)
    assert len(HyperSpectralDataCube(tmp_path, train=False)) == 1
    assert len(HyperSpectralDataCube(tmp_path, allow_ksc=True)) == 1
    other = _scene(tmp_path, "other", 32)
    assert HyperSpectralDataCube(tmp_path).files == [str(other)]


def test_lightning_split_guard(tmp_path):
    """Exercise the actual module setup where Lightning is available."""
    pytest.importorskip("pytorch_lightning")
    datamodule = importlib.import_module("destriping.data.datamodule")

    raw = _scene(tmp_path / "a", "cuprite", 224)
    variant = _scene(tmp_path / "b", "cuprite_188", 188, CUPRITE_BANDS)
    module = datamodule.DataModule(
        cubes_filename=raw.parent, val_cubes_filename=variant.parent
    )
    with pytest.raises(ValueError, match="disjoint"):
        module.setup()
