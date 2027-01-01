"""Prepare FINCH data.

Satellite and ICVL commands replace generated files. Offline conversions require a new
destination.

"""

# stdlib
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

# external
import numpy as np

# Prefer this checkout when the CLI is run directly.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    # project
    from destriping.data.preprocessing import prepare_cube, read_icvl, write_mat
    from destriping.data.scenes import OFFLINE
    from destriping.data.scenes import SATELLITE as SCENES
    from destriping.data.verification import (
        checksum,
        convert,
        derive_cuprite,
        load_source,
        verify,
    )
finally:
    if __name__ == "__main__":
        sys.path.pop(0)

BASE = "https://huggingface.co/datasets/"


def download(path, repo, digest):
    """Verify a cached source or download and verify it before publication."""
    if path.exists():
        if checksum(path) != digest:
            raise ValueError(f"Existing {path} differs from verified source")
    else:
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


def prepare_satellite(out, normalize):
    """Convert the verified satellite scenes and preserve the Pavia labels."""
    cache = out / "mat_sources"
    cache.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        path = cache / scene.filename
        download(path, scene.mirror, scene.sha256)
        a = load_source(path, scene)
        stem, key = scene.name, scene.key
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
    parser.add_argument("--out", type=Path, help="Dedicated output directory")
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Apply min-max scaling per cube across all bands (default keeps source scale)",
    )
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument(
        "--sources", type=Path, help="Local D2.3 originals, without downloads"
    )
    offline.add_argument(
        "--derive-cuprite", type=Path, help="Root with a verified Cuprite master"
    )
    offline.add_argument(
        "--verify", type=Path, help="Check a D2.3 bundle or standalone variant"
    )
    parser.add_argument(
        "--scenes", nargs="+", choices=sorted(OFFLINE), help="Subset for --sources"
    )
    args = parser.parse_args()
    if args.scenes and not args.sources:
        parser.error("--scenes requires --sources")
    if args.sources or args.derive_cuprite or args.verify:
        if args.satellite or args.icvl or args.normalize:
            parser.error("D2.3 operations are separate and preserve raw intensities")
    if args.verify:
        if args.out:
            parser.error("--verify does not write output")
        print("Verified", ", ".join(verify(args.verify)))
        return
    if not args.out:
        parser.error("--out is required for conversion")
    if args.sources:
        convert(args.sources, args.out, args.scenes)
        return
    if args.derive_cuprite:
        derive_cuprite(args.derive_cuprite, args.out)
        return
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
