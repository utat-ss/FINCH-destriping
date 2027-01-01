"""Convert HWC scenes to FINCH spectral-first MATLAB arrays."""

# stdlib
import os
import tempfile
from pathlib import Path

# external
import h5py
import numpy as np
from scipy.io import loadmat, savemat


def prepare_cube(hwc, *, normalize=False, min_size=32):
    """Validate an HWD scene and return a float32 DHW cube."""
    arr = np.asarray(hwc)
    if arr.ndim != 3 or min(arr.shape) < min_size:
        raise ValueError(
            f"Expected three dimensions of at least {min_size}, got {arr.shape}"
        )
    if arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError("Expected finite real samples")
    if normalize:
        arr = arr.astype(np.float64)
        low, high = arr.min(), arr.max()
        if high == low:
            raise ValueError("Cannot normalize a constant cube")
        arr -= low
        arr /= high - low
    result = np.moveaxis(arr, -1, 0).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("Values outside float32 range")
    return result


def write_mat(path, array, key="data", *, verify=False, overwrite=True):
    """Replace a generated file only after writing a complete MATLAB v5 file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        candidate = Path(stream.name)
    try:
        savemat(str(candidate), {key: array}, appendmat=False)
        if verify:
            saved = loadmat(candidate)[key]
            if saved.shape != array.shape or saved.dtype != array.dtype:
                raise ValueError("MATLAB shape or dtype changed during export")
            for expected, actual in zip(array, saved):
                if not np.array_equal(expected, actual):
                    raise ValueError("MATLAB values changed during export")
        if overwrite:
            candidate.replace(path)
        else:
            # Atomically fail if another file appeared during verification.
            os.link(candidate, path)
    finally:
        candidate.unlink(missing_ok=True)
    print(path, key, array.shape, array.dtype)


def read_icvl(path):
    """Read a supported ICVL radiance cube in height, width, band order."""
    with h5py.File(path, "r") as f:
        wavelengths = f["bands"][...].ravel()
        if wavelengths.size != 31 or not np.allclose(
            wavelengths, np.arange(400, 701, 10)
        ):
            raise ValueError(f"{path}: unexpected spectral channels")
        rad = f["rad"]
        if rad.shape == (31, 1392, 1300):
            return rad[...].transpose(2, 1, 0)
        if rad.shape == (1300, 1392, 31):
            return rad[...]
        raise ValueError(f"{path}: unrecognized rad layout {rad.shape}")
