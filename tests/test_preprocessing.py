"""Offline tests for FINCH preprocessing."""

# stdlib
import hashlib
import importlib.util
from pathlib import Path

# external
import h5py
import numpy as np
import pytest
from scipy.io import loadmat, savemat

# project
from destriping.data.preprocessing import prepare_cube, read_icvl, write_mat
from destriping.data.scenes import Scene


@pytest.fixture(name="cli")
def cli_module():
    """Load the preparation script without running its command line."""
    path = (
        Path(__file__).resolve().parents[1] / "datasets" / "prepare_finch_datasets.py"
    )
    spec = importlib.util.spec_from_file_location("prepare_finch_datasets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_round_trip(tmp_path):
    """Check float32 values and axis order after saving and loading."""
    src = np.arange(32 * 33 * 34, dtype=np.uint16).reshape(32, 33, 34)
    target = tmp_path / "cube.mat"
    write_mat(target, prepare_cube(src))
    cube = loadmat(target)["data"]
    assert cube.dtype == np.float32
    np.testing.assert_array_equal(cube, src.transpose(2, 0, 1))


@pytest.mark.parametrize("shape", [(32, 32), (31, 32, 32), (32, 31, 32), (32, 32, 31)])
def test_invalid_shape(shape):
    """Reject missing or undersized axes."""
    with pytest.raises(ValueError):
        prepare_cube(np.zeros(shape))


@pytest.mark.parametrize("value", [np.inf, np.nan, 1j])
def test_invalid_values(value):
    """Reject complex and nonfinite data."""
    with pytest.raises(ValueError):
        prepare_cube(np.full((32, 32, 32), value))


def test_normalization():
    """Scale across all bands without mutating the source."""
    src = np.zeros((32, 32, 32))
    with pytest.raises(ValueError):
        prepare_cube(src, normalize=True)
    src[:, :, 0] = -3
    src[:, :, 1] = 1
    result = prepare_cube(src, normalize=True)
    np.testing.assert_array_equal(result[:3, 0, 0], [0, 1, 0.75])
    assert src[0, 0, 0] == -3


def test_cached_scene_and_labels(cli, tmp_path):
    """Convert cached scenes and keep the class map separate."""
    cache = tmp_path / "mat_sources"
    cache.mkdir()
    cli.SCENES = []
    src = np.ones((33, 34, 32))
    labels = np.arange(10).reshape(2, 5)
    for key, arr, name in [
        ("paviaU", src, "pavia_university"),
        ("paviaU_gt", labels, "pavia_university_gt"),
    ]:
        path = cache / (key + ".mat")
        savemat(str(path), {key: arr})
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cli.SCENES.append(Scene(name, path.name, "unused", key, arr.shape, digest))
    cli.prepare_satellite(tmp_path, False)
    cubes = list((tmp_path / "cubes").rglob("*.mat"))
    assert len(cubes) == 1
    assert loadmat(cubes[0])["data"].shape == (32, 33, 34)
    np.testing.assert_array_equal(
        loadmat(tmp_path / "labels" / "pavia_university_gt.mat")["paviaU_gt"], labels
    )


def test_bad_cache(cli, tmp_path):
    """Leave a failed checksum for manual inspection."""
    path = tmp_path / "bad.mat"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        cli.download(path, "unused", "0" * 64)
    assert path.read_bytes() == b"bad"


def test_icvl(tmp_path):
    """Check ICVL orientation and the 32-band patch constraint."""
    path = tmp_path / "icvl.mat"
    with h5py.File(path, "w") as handle:
        handle["bands"] = np.arange(400, 701, 10)
        rad = handle.create_dataset(
            "rad", shape=(31, 1392, 1300), dtype="u1", chunks=(1, 32, 32)
        )
        rad[2, 3, 4] = 7
    scene = read_icvl(path)
    assert scene.shape == (1300, 1392, 31)
    assert scene[4, 3, 2] == 7
    with pytest.raises(ValueError):
        prepare_cube(scene)
