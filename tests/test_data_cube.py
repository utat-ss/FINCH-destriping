"""Offline tests for paired raw-scale augmentation and caching."""

# external
import numpy as np
import pytest
import scipy.io
import torch
from torch.utils.data import DataLoader

# project
from destriping.data.data_cube import (
    HyperSpectralDataCube,
    check_split_files,
    cutmix_augmentation,
)
from destriping.data.normalization import SceneRange


@pytest.fixture(name="folder")
def scene_folder(tmp_path):
    """Supply a non-cubic raw scene with negative samples."""
    cube = np.arange(33 * 38 * 40, dtype=np.float32).reshape(33, 38, 40) - 11
    scipy.io.savemat(tmp_path / "scene.mat", {"data": cube})
    return tmp_path


def test_loader(folder, monkeypatch):
    """Fit once, keep the cache clean and collate both sample dictionaries."""
    reads, fits = [], []
    load, fit = scipy.io.loadmat, SceneRange.fit
    monkeypatch.setattr(
        scipy.io, "loadmat", lambda *a, **kw: reads.append(1) or load(*a, **kw)
    )
    monkeypatch.setattr(SceneRange, "fit", lambda cube: fits.append(1) or fit(cube))
    dataset = HyperSpectralDataCube(folder, train=False, val_len=3, seed=18)
    cube = dataset.load_cube(dataset.files[0])
    snapshot = cube.clone()
    first = dataset[0]
    dataset.set_epoch(3)
    assert torch.equal(first["corrupted_input"], dataset[0]["corrupted_input"])
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert len(reads) == len(fits) == 1
    assert torch.equal(snapshot, cube)
    assert first["normalization"]["source_min"] == -11
    assert first["normalization"]["source_max"] == cube.max().item()
    assert 0.01 <= first["scale"] <= 0.1
    for key in ["input", "corrupted_input"]:
        assert batch[key].shape == (2, 1, 32, 32, 32)
        assert batch[key].dtype == torch.float32
        assert torch.isfinite(batch[key]).all() and batch[key].abs().max() <= 1
    assert not torch.equal(first["input"], first["corrupted_input"])
    assert torch.equal(cube, snapshot)


def test_seed_streams(folder):
    """Changing corruption leaves crop and conditioning scale unchanged."""
    options = dict(percentage_of_empty_cubes=0, seed=23)
    data = HyperSpectralDataCube(folder, **options)
    other = HyperSpectralDataCube(
        folder, stripe_config={"stripe_frequency": 0}, **options
    )
    first = data[0]
    assert torch.equal(first["input"], other[0]["input"])
    assert first["scale"] == other[0]["scale"]
    assert torch.equal(other[0]["input"], other[0]["corrupted_input"])
    data.set_epoch(1)
    assert (
        first["normalization"]["stripe_seed"] != data[0]["normalization"]["stripe_seed"]
    )
    data.set_epoch(0)
    assert torch.equal(first["corrupted_input"], data[0]["corrupted_input"])


def test_empty_and_mix(folder):
    """Keep deliberate empty samples zero and never mutate the source."""
    data = HyperSpectralDataCube(folder, percentage_of_empty_cubes=1)
    item = data[0]
    assert item["normalization"]["synthetic_empty"]
    assert item["input"].count_nonzero() == item["corrupted_input"].count_nonzero() == 0
    x = torch.zeros_like(item["input"])
    assert cutmix_augmentation(x, x + 1).count_nonzero() == 16**3
    assert x.count_nonzero() == 0


def test_split_limits(folder):
    """A held-out scene can use frozen training bounds without refitting."""
    held = HyperSpectralDataCube(folder, train=False, bounds=(0, 100))
    meta = held[0]["normalization"]
    assert meta["source_max"] == 100 and meta["clean_clipped_high"] > 0
    with pytest.raises(ValueError):
        HyperSpectralDataCube(folder, stripe_config={"gaussian_noise": True})


def test_split_isolation(folder):
    """Different scenes fit independently and aliased scenes are rejected."""
    train = HyperSpectralDataCube(folder, train=True)
    with pytest.raises(ValueError):
        check_split_files(train.files, train.files)
    separate = folder / "held"
    separate.mkdir()
    scipy.io.savemat(
        separate / "held.mat", {"data": np.arange(32**3).reshape(32, 32, 32)}
    )
    held = HyperSpectralDataCube(separate, train=False)
    check_split_files(train.files, held.files)
    assert held[0]["normalization"]["source_min"] == 0
    assert train[0]["normalization"]["source_min"] == -11


def test_worker_replay(folder):
    """Worker scheduling does not change a crop or its stripe stream."""
    data = HyperSpectralDataCube(folder, train=False, val_len=2)
    expected = next(iter(DataLoader(data, batch_size=2)))
    actual = next(iter(DataLoader(data, batch_size=2, num_workers=1)))
    for key in ("input", "corrupted_input", "scale"):
        assert torch.equal(expected[key], actual[key])


def test_scene_streams(folder):
    """Separate scene names get independent streams even at index zero."""
    first = HyperSpectralDataCube(folder, train=False)[0]
    separate = folder / "second"
    separate.mkdir()
    scipy.io.savemat(
        separate / "second.mat", {"data": np.arange(32**3).reshape(32, 32, 32)}
    )
    second = HyperSpectralDataCube(separate, train=False)[0]
    assert (
        first["normalization"]["stripe_seed"] != second["normalization"]["stripe_seed"]
    )
