"""Synthetic independent-scene checks without test imagery."""

# stdlib
import json

# external
import numpy as np
import pytest
from scipy.io import savemat

# project
from destriping.data.data_cube import HyperSpectralDataCube
from destriping.independent import check_window, representative_indices, severity_groups


@pytest.mark.parametrize(
    "size",
    [
        0,
        -1,
        True,
        False,
        np.bool_(True),
        np.int32(-3),
        np.uint64(0),
        1.0,
        1.5,
        np.float32(2),
        np.timedelta64(1, "D"),
        "2",
        None,
    ],
)
def test_invalid_size(size):
    """Reject invalid sizes before registering the candidate origin."""
    seen = {(1, 1, 1)}
    with pytest.raises(ValueError, match="positive integer"):
        check_window((0, 0, 0), (3, 3, 3), [1, 2, 3], seen, size)
    assert seen == {(1, 1, 1)}


@pytest.mark.parametrize("size", [2, np.int32(2), np.int64(2), np.uint64(2)])
def test_integer_size(size):
    """Accept integer scalars at the upper cube boundary."""
    seen = set()
    origin = (1, 1, 1)
    assert check_window(origin, (3, 3, 3), [1, 2, 3], seen, size) == (2, 3)
    assert seen == {origin}


def test_mapped_draw_order(tmp_path):
    """Preserve the discarded depth draw and the independent stripe stream."""
    path = tmp_path / "fixture.mat"
    cube = np.arange(39 * 41 * 45, dtype=np.float32).reshape(39, 41, 45)
    savemat(path, {"data": cube})
    bands = list(range(1, 36)) + list(range(40, 44))
    path.with_suffix(".bands.json").write_text(
        json.dumps({"source_bands_one_based": bands}), encoding="utf8"
    )
    source = HyperSpectralDataCube(path, train=False, seed=20261228, include_raw=True)
    sample = source[7]
    meta = sample["normalization"]
    # choice([0, 1, 2, 3]) gives 1, followed by the vector [5, 6, 2].
    assert meta["origin_dhw"] == (1, 6, 2)
    assert meta["stripe_seed"] == 183615361708824835
    np.testing.assert_array_equal(
        sample["raw_clean"][0].numpy(), cube[1:33, 6:38, 2:34]
    )


def test_windows():
    """Reject gaps, duplicates and out-of-range crops."""
    seen = set()
    bands = [3, 4, 5, 8, 9, 10]
    shape = (6, 7, 8)
    assert check_window((3, 4, 5), shape, bands, seen, 3) == (8, 9, 10)
    for start in [(3, 4, 5), (2, 1, 1), (0, 5, 0), (-1, 0, 0)]:
        with pytest.raises(ValueError):
            check_window(start, shape, bands, seen, 3)
        assert seen == {(3, 4, 5)}


def test_rank_ties():
    """Break tied severity and gain by original index."""
    values = np.ones(64)
    groups = severity_groups(values)
    assert groups.tolist() == ["weak"] * 21 + ["medium"] * 21 + ["strong"] * 22
    assert representative_indices(values, np.ones((3, 64))) == (0, 31, 63)
    predictions = np.stack([np.arange(64), values, values])
    assert representative_indices(values, predictions) == (0, 31, 63)
    assert severity_groups(np.arange(64)[::-1])[0] == "strong"
    with pytest.raises(ValueError):
        severity_groups(values * np.nan)
    with pytest.raises(ValueError):
        representative_indices(values, predictions[:2])
