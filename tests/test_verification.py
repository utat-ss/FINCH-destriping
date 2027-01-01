"""Offline D2.3 checks for raw data, provenance and publication."""

# stdlib
import json
from dataclasses import replace

# external
import numpy as np
import pytest
from scipy.io import loadmat, savemat

# project
from destriping.data import verification as verify_data
from destriping.data.scenes import CUPRITE_BANDS, OFFLINE
from destriping.data.verification import (
    array_digest,
    checksum,
    convert,
    derive_cuprite,
    read_source,
    verify,
    write_checked,
)


def test_roundtrip(tmp_path):
    """Round-trip signed data without changing axis order or values."""
    src = np.arange(-60, 60, dtype=np.int16).reshape(4, 5, 6)
    target = tmp_path / "example.mat"
    cube = write_checked(src, target)
    saved = loadmat(target)["data"]
    assert saved.dtype == np.float32
    assert saved.shape == (6, 4, 5)
    assert array_digest(saved) == array_digest(cube)
    np.testing.assert_array_equal(saved.transpose(1, 2, 0), src)


def test_reject_bad_input(tmp_path):
    """Reject modified sources before attempting a MATLAB decode."""
    path = tmp_path / "Pavia.mat"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        read_source(path, OFFLINE["pavia_centre"])


def test_no_overwrite(tmp_path):
    """Leave existing output folders and individual files intact."""
    with pytest.raises(FileExistsError):
        convert(tmp_path, tmp_path)
    target = tmp_path / "old.mat"
    target.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        write_checked(np.zeros((3, 4, 5)), target)
    assert target.read_bytes() == b"keep me"


def test_lossy_float_conversion(tmp_path):
    """Reject rounding that would silently remove integer precision."""
    target = tmp_path / "lossy.mat"
    with pytest.raises(ValueError, match="Changed data"):
        write_checked(np.full((2, 3, 4), 16777217, dtype=np.int32), target)
    assert not target.exists()


def test_band_map():
    """Keep the three documented source intervals in their original order."""
    assert list(CUPRITE_BANDS) == list(range(3, 104)) + list(range(114, 148)) + list(
        range(168, 221)
    )
    assert len(CUPRITE_BANDS) == 188


@pytest.fixture(name="sources")
def offline_sources(tmp_path, monkeypatch):
    """Register synthetic inputs with independent HWD source references."""
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("indian_pines", "ksc", "cuprite"):
        depth = 224 if name == "cuprite" else 35
        signed = name == "cuprite"
        values = np.arange(
            4 * 6 * depth, dtype=np.int16 if signed else np.uint16
        ).reshape(4, 6, depth)
        if signed:
            values -= 50
        if name == "ksc":
            values[0, 0, 0] = 65535
        spec = OFFLINE[name]
        path = inputs / spec.filename
        if spec.key is None:
            np.save(path, values)
        else:
            savemat(path, {spec.key: values})
        cube = values.transpose(2, 0, 1).astype(np.float32)
        monkeypatch.setitem(
            OFFLINE,
            name,
            replace(
                spec,
                shape=values.shape,
                sha256=checksum(path),
                data_sha256=array_digest(cube),
            ),
        )
        if signed:
            filtered = cube[np.array(CUPRITE_BANDS) - 1]
            monkeypatch.setattr(verify_data, "VARIANT_DIGEST", array_digest(filtered))
    return inputs


def test_bundle(sources, tmp_path):
    """Keep NPY coordinates, KSC anomalies and negative Cuprite values."""
    root = tmp_path / "out"
    names = ["indian_pines", "ksc", "cuprite"]
    convert(sources, root, names)
    assert verify(root) == names
    for name in names:
        raw = read_source(sources / OFFLINE[name].filename, OFFLINE[name])
        saved = loadmat(root / "cubes" / name / f"{name}.mat")["data"]
        np.testing.assert_array_equal(saved, raw.transpose(2, 0, 1))
    variant = tmp_path / "derived"
    derive_cuprite(root, variant)
    assert verify(variant) == ["cuprite_188"]
    derived = loadmat(variant / "cuprite_188.mat")["data"]
    master = loadmat(root / "cubes/cuprite/cuprite.mat")["data"]
    np.testing.assert_array_equal(derived, master[np.array(CUPRITE_BANDS) - 1])
    map_path = variant / "band_map.json"
    data = json.loads(map_path.read_text(encoding="utf8"))
    data["source_bands_one_based"][0] = 1
    map_path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="band map"):
        verify(variant)


@pytest.mark.parametrize(
    "field", ["shape_dhw", "data_sha256", "negative", "path", "source_sha256", "dtype"]
)
def test_manifest(sources, tmp_path, field):
    """Recompute metadata and refuse arbitrary file paths."""
    root = tmp_path / "out"
    convert(sources, root, ["ksc"])
    path = root / "manifest.json"
    report = json.loads(path.read_text(encoding="utf8"))
    report["scenes"]["ksc"][field] = "invalid"
    path.write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="Manifest mismatch"):
        verify(root)


def test_corrupt_output(sources, tmp_path):
    """A fresh hash in a modified manifest cannot authorize altered data."""
    root = tmp_path / "out"
    convert(sources, root, ["cuprite"])
    path = root / "cubes/cuprite/cuprite.mat"
    actual = loadmat(path)["data"]
    actual[0, 0, 0] += 1
    savemat(path, {"data": actual})
    with pytest.raises(ValueError, match="digest"):
        verify(root)
    with pytest.raises(ValueError, match="digest"):
        derive_cuprite(root, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_failure_is_atomic(sources, tmp_path):
    """Do not publish a partial bundle after a later source fails."""
    (sources / "KSC.mat").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        convert(sources, tmp_path / "out", ["indian_pines", "ksc"])
    assert not (tmp_path / "out").exists()


def test_invalid_source(sources):
    """Reject a mismatched key, HWD shape or dtype even with a valid hash."""
    spec = OFFLINE["ksc"]
    for bad in [
        replace(spec, key="bad"),
        replace(spec, shape=(6, 4, 35)),
        replace(spec, dtype="int16"),
    ]:
        with pytest.raises(ValueError):
            read_source(sources / spec.filename, bad)


def test_reject_invalid_samples(tmp_path):
    """Nonfinite or non-real samples cannot reach the final path."""
    for value in [np.nan, np.inf, 1j]:
        with pytest.raises(ValueError):
            write_checked(np.full((2, 3, 4), value), tmp_path / "bad.mat")
        assert not (tmp_path / "bad.mat").exists()


def test_legacy_manifest(sources, tmp_path, monkeypatch):
    """Read the original flat manifest with all registered offline scenes."""
    monkeypatch.delitem(OFFLINE, "pavia_centre")
    out = tmp_path / "external"
    convert(sources, out)
    path = out / "manifest.json"
    records = json.loads(path.read_text(encoding="utf8"))["scenes"]
    path.write_text(json.dumps(records), encoding="utf8")
    assert verify(out) == list(OFFLINE)
    records.pop("ksc")
    path.write_text(json.dumps(records), encoding="utf8")
    with pytest.raises(ValueError, match="Incomplete"):
        verify(out)
