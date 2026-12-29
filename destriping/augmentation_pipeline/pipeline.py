"""Export examples from the legacy band-first augmentation dataset."""

# stdlib
import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

# external
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    # project
    from destriping.augmentation_pipeline.apply_stripes import add_stripes
    from destriping.data.loader import AugmentedDataset, HyperSpectralCube
finally:
    if __name__ == "__main__":
        sys.path.pop(0)


def main(args):
    """Convert stacked bands to HWD for the legacy NumPy interface."""
    hyper_dataset = HyperSpectralCube(args.hypercube_path, args.hyperspectral_label)
    aug = AugmentedDataset(
        hyper_dataset,
        alpha=args.alpha,
        size=args.size,
        mixup_images=args.mixup_images,
        cutmix_images=args.cutmix_images,
    )
    aug_striped = copy.deepcopy(aug)

    striping_configs = None
    if args.striping_configs:
        with open(args.striping_configs, encoding="utf-8") as f:
            striping_configs = json.load(f)

    scene = np.moveaxis(np.float32(aug.cube), 0, -1)
    aug_striped.images = np.moveaxis(add_stripes(scene, striping_configs), -1, 0)

    output_directory = args.output_directory
    # create a different thing

    # remove existing output directory and create a new one
    if os.path.exists(output_directory):
        shutil.rmtree(output_directory)
    os.makedirs(output_directory)

    # for i in range(aug.__len__()):
    for i in range(2):
        output_path = f"{output_directory}/{i + 1}.png"
        aug.plot(i, save_to=output_path)
        output_path = f"{output_directory}/{i + 1}s.png"
        aug_striped.plot(i, save_to=output_path)
    print(f"Saved augmented dataset to {output_directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate and save augmented images from a hypercube."
    )
    parser.add_argument(
        "--hypercube_path", type=str, help="Path to the hypercube file."
    )
    parser.add_argument(
        "--hyperspectral_label",
        type=str,
        default="paviaU",
        help="The label of the hyperspectral cube in the .mat file.",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.5, help="Alpha value for AugmentedDataset."
    )
    parser.add_argument(
        "--size", type=int, default=128, help="Size parameter for AugmentedDataset."
    )
    parser.add_argument(
        "--mixup_images",
        type=int,
        default=15,
        help="Number of mixup images for AugmentedDataset.",
    )
    parser.add_argument(
        "--cutmix_images",
        type=int,
        default=15,
        help="Number of cutmix images for AugmentedDataset.",
    )
    parser.add_argument(
        "--output_directory",
        type=str,
        default="output_images",
        help="Directory to save augmented images.",
    )
    parser.add_argument(
        "--striping_configs",
        type=str,
        default=None,
        help="Configuration list of apply stripes from a json/text file",
    )

    main(parser.parse_args())
