"""Scene grouping and original-band-aware patch selection."""

# stdlib
import json
from pathlib import Path

# external
import numpy as np
from scipy.io import whosmat

from .scenes import CUPRITE_BANDS, OFFLINE, VARIANT_DIGEST


def valid_starts(bands, depth, size=32):
    """Return zero-based starts whose one-based source bands are consecutive."""
    if size <= 0 or depth < size:
        raise ValueError(f"No contiguous window of {size} original bands")
    ids = np.asarray(bands)
    if (
        ids.shape != (depth,)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 1)
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Expected one increasing positive integer per band")
    # With strictly increasing integer IDs, the endpoint difference suffices.
    starts = np.flatnonzero(ids[size - 1 :] - ids[: depth - size + 1] == size - 1)
    if starts.size == 0:
        raise ValueError(f"No contiguous window of {size} original bands")
    return starts


def scene_info(path, label="data"):
    """Identify registered scenes even when a full-size copy was renamed."""
    path = Path(path)
    shape = next((s for k, s, _ in whosmat(path) if k == label), None)
    if not shape or len(shape) != 3:
        raise ValueError(f"{path} must contain a 3D {label} variable")
    stem = path.stem.lower()
    known = {spec.cube_shape: name for name, spec in OFFLINE.items()}
    known[(len(CUPRITE_BANDS), *OFFLINE["cuprite"].shape[:2])] = "cuprite_188"
    name = known.get(shape, stem)
    group = name if name in OFFLINE else None
    if name in ("cuprite_224", "cuprite_188"):
        group = "cuprite"
    sidecar = path.with_suffix(".bands.json")
    if not sidecar.exists():
        sidecar = path.with_name("band_map.json")
    if not sidecar.exists():
        if name == "cuprite_188":
            raise ValueError(f"Missing Cuprite band map for {path}")
        return group, None
    mapping = json.loads(sidecar.read_text(encoding="utf8"))
    if not isinstance(mapping, dict) or "source_bands_one_based" not in mapping:
        raise ValueError(f"Invalid band map for {path}")
    bands = mapping["source_bands_one_based"]
    starts = valid_starts(bands, shape[0])
    if "shape_dhw" in mapping and mapping["shape_dhw"] != list(shape):
        raise ValueError(f"Band map shape mismatch for {path}")
    parent = mapping.get("parent")
    if parent is not None:
        if parent not in OFFLINE or group not in (None, parent):
            raise ValueError(f"Invalid parent scene for {path}")
        group = parent
    if (
        name == "cuprite_188"
        or parent == "cuprite"
        or mapping.get("data_sha256") == VARIANT_DIGEST
    ):
        if group not in (None, "cuprite") or tuple(bands) != CUPRITE_BANDS:
            raise ValueError("Unexpected Cuprite source band map")
        if (
            mapping.get("data_sha256", VARIANT_DIGEST) != VARIANT_DIGEST
            or mapping.get("parent_sha256", OFFLINE["cuprite"].data_sha256)
            != OFFLINE["cuprite"].data_sha256
        ):
            raise ValueError("Incorrect Cuprite digest in band map")
        group = "cuprite"
    return group, starts
