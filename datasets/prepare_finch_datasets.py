"""Prepare FINCH data.

Existing generated files in the output folder are replaced.

"""

# stdlib
import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

# external
import numpy as np
from scipy.io import loadmat

# Prefer this checkout when the CLI is run directly.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    # project
    from destriping.data.preprocessing import prepare_cube, read_icvl, write_mat
finally:
    if __name__ == "__main__":
        sys.path.pop(0)

BASE = "https://huggingface.co/datasets/"
# Filename, public mirror, MATLAB variable, expected array shape, verified SHA-256.
SCENES = [
    (
        "PaviaU.mat",
        "wefab/Hyperspectral_Image_Dataset",
        "paviaU",
        (610, 340, 103),
        "28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb",
    ),
    (
        "PaviaU_gt.mat",
        "wefab/Hyperspectral_Image_Dataset",
        "paviaU_gt",
        (610, 340),
        "23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829",
    ),
    (
        "Salinas_corrected.mat",
        "wefab/Hyperspectral_Image_Dataset",
        "salinas_corrected",
        (512, 217, 204),
        "5ec1c0d22f56d18ecd336f8e35735863c0f160682e04e0c18ef3f89a3334d87d",
    ),
    (
        "Botswana.mat",
        "danaroth/botswana",
        "Botswana",
        (1476, 256, 145),
        "f1603903c844cdc2980550b0180688e8e1a72d4292595d1120e1dec2a80a91c7",
    ),
]
OUTPUT_NAMES = ("pavia_university", "pavia_university_gt", "salinas", "botswana")


def checksum(path):
    """Return the SHA-256 digest of a cached file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(path, repo, digest):
    """Verify a cached source or download and verify it before publication."""
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            candidate = Path(tmp.name)
        try:
            url = f"{BASE}{repo}/resolve/main/{path.name}?download=true"
            with urlopen(url, timeout=120) as src, candidate.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if checksum(candidate) != digest:
                raise ValueError(f"Unexpected download for {path.name}")
            os.replace(candidate, path)
        finally:
            candidate.unlink(missing_ok=True)
    elif checksum(path) != digest:
        raise ValueError(f"Existing {path} differs from verified source")


def prepare_satellite(out, normalize):
    """Convert the verified satellite scenes and preserve the Pavia labels."""
    cache = out / "mat_sources"
    cache.mkdir(parents=True, exist_ok=True)
    for (name, repo, key, shape, digest), stem in zip(SCENES, OUTPUT_NAMES):
        path = cache / name
        download(path, repo, digest)
        values = loadmat(path, variable_names=[key])
        if key not in values or values[key].shape != shape:
            raise ValueError(f"{path}: expected {key} with shape {shape}")
        a = values[key]
        if key == "paviaU_gt":
            if a.dtype.kind not in "iu" or set(np.unique(a)) != set(range(10)):
                raise ValueError("Expected Pavia University labels 0 through 9")
            write_mat(out / "labels" / f"{stem}.mat", a, key)
        else:
            # FINCH reuses crop coordinates for augmentation, so isolate unequal scenes.
            cube = prepare_cube(a, normalize=normalize)
            write_mat(out / "cubes" / stem / f"{stem}.mat", cube)


def main():
    """Parse command-line options and prepare the selected datasets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--satellite",
        action="store_true",
        help="Download Pavia University, labels, Salinas and Botswana",
    )
    parser.add_argument(
        "--icvl",
        type=Path,
        help="Local folder of ICVL HDF5 .mat files (31 bands, separate from training cubes)",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Dedicated output directory"
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Apply min-max scaling per cube across all bands (default keeps source scale)",
    )
    args = parser.parse_args()
    if not (args.satellite or args.icvl):
        parser.error("select --satellite and/or --icvl")
    if args.satellite:
        prepare_satellite(args.out, args.normalize)
    if args.icvl:
        files = sorted(args.icvl.glob("*.mat"))
        if not files:
            parser.error(f"No .mat scenes in {args.icvl}")
        for path in files:
            dest = args.out / "icvl_31_bands" / path.name
            if dest.resolve() == path.resolve():
                parser.error("Output would overwrite ICVL source")
            cube = prepare_cube(read_icvl(path), normalize=args.normalize, min_size=31)
            write_mat(dest, cube)


if __name__ == "__main__":
    main()
