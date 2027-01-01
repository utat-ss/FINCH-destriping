"""Deterministic sampling checks and retrospective matched comparisons."""

# external
import numpy as np


def check_window(origin, shape, bands, seen, size=32):
    """Validate a distinct DHW start and return consecutive source bands."""
    if isinstance(size, np.integer) and size.dtype.kind in "iu":
        size = int(size)
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("Window size must be a positive integer")
    if len(origin) != 3 or len(shape) != 3 or len(bands) != shape[0]:
        raise ValueError("Invalid cube or band map")
    if any(i < 0 or i + size > n for i, n in zip(origin, shape)):
        raise ValueError("Window outside cube")
    if origin in seen:
        raise ValueError("Duplicate crop")
    window = tuple(bands[origin[0] : origin[0] + size])
    if not np.all(np.diff(window) == 1):
        raise ValueError("Window crosses a source band gap")
    seen.add(origin)
    return window


def severity_groups(errors):
    """Assign 21 weak, 21 medium and 22 strong ranks within a scene."""
    values = np.asarray(errors)
    if values.shape != (64,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected 64 finite nonnegative corruption errors")
    ranks = np.argsort(np.argsort(values, kind="stable"))
    return np.select([ranks < 21, ranks < 42], ["weak", "medium"], default="strong")


def representative_indices(identity, primary):
    """Rank gains over identity using mean errors across seeds."""
    baseline, errors = np.asarray(identity), np.asarray(primary)
    if baseline.shape != (64,) or errors.shape != (3, 64):
        raise ValueError("Expected 64 patches and three matched runs")
    gains = baseline - errors.mean(axis=0)
    if not np.isfinite(gains).all():
        raise ValueError("Nonfinite patch gains")
    order = np.argsort(-gains, kind="stable")
    return tuple(map(int, order[[0, 31, 63]]))
