"""Output safety for the legacy augmentation exporter."""

# stdlib
import argparse
import importlib

# external
import numpy as np
import pytest
from scipy.io import savemat


@pytest.fixture(name="pipeline")
def pipeline_module():
    """Use the legacy plotting stack where it is installed."""
    pytest.importorskip("spectral")
    pytest.importorskip("torchvision")
    return importlib.import_module("destriping.augmentation_pipeline.pipeline")


def test_refuse_existing_output(pipeline, tmp_path):
    """Refuse existing paths before loading inputs or touching existing
    files."""
    out = tmp_path / "existing"
    out.mkdir()
    args = argparse.Namespace(output_directory=out)
    with pytest.raises(FileExistsError, match="fresh output"):
        pipeline.main(args)
    nested = out / "unrelated"
    nested.mkdir()
    for file in (out / "1.png", nested / "keep.txt"):
        file.write_bytes(b"preserve")
    with pytest.raises(FileExistsError, match="fresh output"):
        pipeline.main(args)
    assert (out / "1.png").read_bytes() == b"preserve"
    assert (nested / "keep.txt").read_bytes() == b"preserve"


def test_fresh_output(pipeline, tmp_path):
    """A new destination receives both clean and striped examples."""
    source = tmp_path / "synthetic.mat"
    savemat(source, {"data": np.arange(128).reshape(8, 8, 2)})
    out = tmp_path / "new" / "images"
    args = argparse.Namespace(
        output_directory=str(out),
        hypercube_path=str(source),
        hyperspectral_label="data",
        alpha=0.5,
        size=2,
        mixup_images=0,
        cutmix_images=0,
        striping_configs=None,
    )
    pipeline.main(args)
    assert {p.name for p in out.iterdir()} == {"1.png", "1s.png", "2.png", "2s.png"}
