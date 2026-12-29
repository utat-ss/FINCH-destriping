"""Offline FINCH conversion and verification of raw spectral-first bundles."""

# stdlib
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

# external
import numpy as np
from scipy.io import loadmat, whosmat

from .preprocessing import prepare_cube, write_mat
from .scenes import CUPRITE_BANDS, OFFLINE, VARIANT_DIGEST


def checksum(path):
    """Return a streaming file SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_digest(cube):
    """Ignore MATLAB header timestamps by hashing little-endian DHW samples."""
    digest = hashlib.sha256()
    for band in cube:
        digest.update(np.ascontiguousarray(band, dtype="<f4"))
    return digest.hexdigest()


def read_source(path, scene):
    """Read a local, checksum-verified MATLAB or non-pickled NumPy source."""
    if checksum(path) != scene.sha256:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return load_source(path, scene)


def load_source(path, scene):
    """Load an already verified file and enforce the registry layout."""
    if scene.key is None:
        values = np.load(path, allow_pickle=False)
    else:
        values = loadmat(path, variable_names=[scene.key]).get(scene.key)
    if values is None or values.shape != scene.shape:
        raise ValueError(f"{path}: expected {scene.key} with shape {scene.shape}")
    if scene.dtype and str(values.dtype) != scene.dtype:
        raise ValueError(f"Unexpected source dtype for {path}")
    return values


def write_checked(hwd, path):
    """Reject lossy float32 conversions before publishing a raw cube."""
    if path.exists():
        raise FileExistsError(path)
    cube = prepare_cube(hwd, min_size=1)
    for index, band in enumerate(cube):
        if not np.array_equal(band.astype(hwd.dtype, copy=False), hwd[:, :, index]):
            raise ValueError(f"Changed data in band {index + 1}")
    write_mat(path, cube, verify=True, overwrite=False)
    return cube


def _load(path, expected_shape, expected_digest):
    if whosmat(path) != [("data", expected_shape, "single")]:
        raise ValueError(
            f"Expected a float32 data cube of shape {expected_shape} in {path}"
        )
    cube = loadmat(path)["data"]
    if (
        cube.dtype != np.float32
        or not np.isfinite(cube).all()
        or array_digest(cube) != expected_digest
    ):
        raise ValueError(f"Invalid values or array digest for {path}")
    return cube


def _record(scene, cube):
    return dict(
        source=scene.filename,
        drive_id=scene.drive_id,
        source_sha256=scene.sha256,
        source_key=scene.key,
        shape_hwd=list(scene.shape),
        path=f"cubes/{scene.name}/{scene.name}.mat",
        shape_dhw=list(cube.shape),
        data_sha256=scene.data_sha256,
        verified_mismatches=0,
        count=cube.size,
        dtype=scene.dtype,
        min_p01_median_p99_max=np.percentile(cube, [0, 1, 50, 99, 100]).tolist(),
        negative=int((cube < 0).sum()),
        above_32767=int((cube > 32767).sum()),
        at_65535=int((cube == 65535).sum()),
        at_negative_50=int((cube == -50).sum()),
    )


def _save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


@contextmanager
def _new_bundle(out):
    """Keep partial conversions private until all files have passed
    validation."""
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp) / "bundle"
        work.mkdir()
        yield work
        if out.exists():
            raise FileExistsError(out)
        work.rename(out)


def convert(folder, out, names=None):
    """Convert a selected set of offline scenes without replacing an old
    bundle."""
    names = list(OFFLINE if names is None else names)
    if not names or len(set(names)) != len(names) or set(names) - OFFLINE.keys():
        raise ValueError("Expected distinct registered offline scenes")
    with _new_bundle(out) as work:
        entries = {}
        for name in names:
            scene = OFFLINE[name]
            source = read_source(folder / scene.filename, scene)
            cube = write_checked(source, work / "cubes" / name / f"{name}.mat")
            if array_digest(cube) != scene.data_sha256:
                raise ValueError(f"Unexpected numeric digest for {name}")
            entries[name] = _record(scene, cube)
            del source, cube
        _save(
            work / "manifest.json",
            dict(
                version=1,
                layout="DHW",
                output_dtype="float32",
                scale="raw",
                scenes=entries,
            ),
        )


def _variant_info():
    return dict(
        source_bands_one_based=list(CUPRITE_BANDS),
        data_sha256=VARIANT_DIGEST,
        shape_dhw=[len(CUPRITE_BANDS), *OFFLINE["cuprite"].shape[:2]],
    )


def _parent():
    return dict(parent="cuprite", parent_sha256=OFFLINE["cuprite"].data_sha256)


def derive_cuprite(root, out):
    """Make a separate 188-band bundle from a verified 224-band master."""
    with _new_bundle(out) as work:
        scene = OFFLINE["cuprite"]
        raw = _load(
            root / "cubes/cuprite/cuprite.mat", scene.cube_shape, scene.data_sha256
        )
        selected = raw[np.array(CUPRITE_BANDS) - 1]
        del raw
        info = _variant_info()
        if array_digest(selected) != info["data_sha256"]:
            raise ValueError("Cuprite mask or source mismatch")
        write_mat(work / "cuprite_188.mat", selected, verify=True, overwrite=False)
        _save(work / "band_map.json", {**info, **_parent()})


def verify(root):
    """Verify registered hashes and recompute metadata without trusting file
    paths."""
    if (root / "band_map.json").exists():
        if (root / "manifest.json").exists() or {
            p.name for p in root.glob("*.mat")
        } != {"cuprite_188.mat"}:
            raise ValueError("Expected an isolated Cuprite variant")
        info = json.loads((root / "band_map.json").read_text(encoding="utf8"))
        expected = _variant_info()
        if info not in (expected, {**expected, **_parent()}):
            raise ValueError("Incorrect Cuprite band map or provenance")
        _load(root / "cuprite_188.mat", tuple(expected["shape_dhw"]), VARIANT_DIGEST)
        return ["cuprite_188"]

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    if not isinstance(manifest, dict):
        raise ValueError("Expected a scene manifest")
    if "scenes" in manifest:
        scenes = manifest.pop("scenes")
        if manifest != dict(
            version=1, layout="DHW", output_dtype="float32", scale="raw"
        ):
            raise ValueError("Invalid bundle metadata")
    else:
        # The external D23 manifest is a flat mapping of all four masters.
        scenes = manifest
        if scenes.keys() != OFFLINE.keys():
            raise ValueError("Incomplete legacy manifest")
    if not isinstance(scenes, dict) or not scenes or set(scenes) - OFFLINE.keys():
        raise ValueError("Invalid scene list")
    if {p.relative_to(root).as_posix() for p in (root / "cubes").rglob("*.mat")} != {
        f"cubes/{s}/{s}.mat" for s in scenes
    }:
        raise ValueError("Scene files disagree with manifest")
    for name, item in scenes.items():
        scene = OFFLINE[name]
        cube = _load(
            root / "cubes" / name / f"{name}.mat", scene.cube_shape, scene.data_sha256
        )
        if _record(scene, cube) != item:
            raise ValueError(f"Manifest mismatch for {name}")
        del cube
    return list(scenes)
