"""Paired residual baseline with the FINCH U-Net and stripe sampler."""

# stdlib
import math
from pathlib import Path

# external
import torch
from scipy.io import whosmat
from torch import nn
from torch.utils.data import Dataset

from .data.data_cube import HyperSpectralDataCube, check_split_files
from .data.observed import observed_scale
from .data.scenes import CUPRITE_BANDS, OFFLINE, SATELLITE
from .hsi_diffusion.model import get_model

SEED = 20261228
LEARNING_RATE = 1e-4
SPLITS = {
    "train": ("pavia_university", "pavia_centre", "salinas"),
    "validation": ("indian_pines",),
    "test": ("botswana", "cuprite_188"),
}
SHAPES = {
    scene.name: scene.cube_shape
    for scene in (*SATELLITE, *OFFLINE.values())
    if len(scene.shape) == 3
}
SHAPES["cuprite_188"] = (len(CUPRITE_BANDS), *OFFLINE["cuprite"].shape[:2])


class ResidualUNet(nn.Module):
    """Predict signed observation minus target at a fixed zero timestep."""

    def __init__(self):
        super().__init__()
        self.backbone = get_model({"condition_on_scale": False})

    def forward(self, observation):
        """Return an unrestricted residual in B1DHW order."""
        if observation.ndim != 5 or observation.shape[1:] != (1, 32, 32, 32):
            raise ValueError("Expected batch of single-channel 32 cubed patches")
        time = observation.new_zeros((observation.shape[0],), dtype=torch.long)
        return self.backbone(observation, time).sample

    def reconstruct(self, observation):
        """Subtract the predicted stripe without clipping."""
        return observation - self(observation)


def residual_loss(prediction, observation, clean):
    """Train against the observed stripe after shared normalization."""
    if prediction.shape != clean.shape or clean.shape != observation.shape:
        raise ValueError("Paired patch shapes must agree")
    return nn.functional.mse_loss(prediction, observation - clean)


def check_weight(weight):
    """Reject invalid penalties before starting an update."""
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Expected finite non-negative clean_loss_weight")


def matched_pair(clean, observed):
    """Scale a raw DHW pair by observed extrema and the control separately.

    Keep targets outside the observed range. The stripe MSE weights source errors by
    four divided by the squared observed span.

    """
    if (
        clean.shape != observed.shape
        or clean.dtype != observed.dtype
        or clean.device != observed.device
    ):
        raise ValueError("Expected aligned raw measurements")
    signed, limits = observed_scale(observed)
    target = (clean - limits.low) / (limits.high - limits.low) * 2 - 1
    control, _ = observed_scale(clean)
    if not torch.isfinite(target).all():
        raise ValueError("Nonfinite paired target")
    return signed, target, control, limits


def optimization_step(
    model,
    optimizer,
    observation,
    clean,
    clean_loss_weight=0.0,
    *,
    log=None,
    clean_control=None,
):
    """Run one FP32 paired update and retain gradients for inspection."""
    check_weight(clean_loss_weight)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(observation)
    stripe = residual_loss(prediction, observation, clean)
    loss = stripe
    penalty = None
    if clean_loss_weight:
        control = clean if clean_control is None else clean_control
        if control.shape != clean.shape:
            raise ValueError("Misaligned clean control")
        penalty = nn.functional.mse_loss(model(control), torch.zeros_like(control))
        loss = stripe + clean_loss_weight * penalty
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite residual loss")
    loss.backward()
    # Check the global norm without rescaling any finite gradients.
    norm = nn.utils.clip_grad_norm_(
        model.parameters(), float("inf"), error_if_nonfinite=True
    )
    optimizer.step()
    if log is not None:
        log.update(
            stripe_loss=stripe.item(),
            clean_loss=None if penalty is None else penalty.item(),
            total_loss=loss.item(),
        )
    return loss.detach(), norm.detach()


class BalancedScenes(Dataset):
    """Interleave equal numbers of patches from one loader per scene."""

    def __init__(self, sources, count):
        if not sources or not isinstance(count, int) or count < 1:
            raise ValueError("Specify scenes and a positive patch count per scene")
        self.sources = tuple(sources.items())
        self.count = count

    def __len__(self):
        return len(self.sources) * self.count

    def set_epoch(self, epoch):
        """Only the training samplers advance their random streams."""
        for _, source in self.sources:
            source.set_epoch(epoch)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        patch, scene = divmod(index, len(self.sources))
        name, source = self.sources[scene]
        return dict(source[patch], scene=name, patch_index=patch)


def build_splits(
    paths,
    patches_per_scene,
    seed=SEED,
    *,
    include_test=True,
    validation_seed=None,
    include_raw=False,
):
    """Check registered scene shapes and optionally omit all test access."""
    groups = {k: v for k, v in SPLITS.items() if include_test or k != "test"}
    names = {name for group in groups.values() for name in group}
    if set(paths) != names:
        raise ValueError(f"Expected exactly these scenes: {sorted(names)}")
    seen = set()
    previous = []
    result = {}
    for split, group in groups.items():
        sources = {}
        for name in group:
            path = Path(paths[name]).resolve(strict=True)
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            if identity in seen:
                raise ValueError(f"Repeated scene file: {path}")
            seen.add(identity)
            shapes = [shape for key, shape, _ in whosmat(path) if key == "data"]
            if shapes != [SHAPES[name]]:
                raise ValueError(f"Unexpected scene shape for {name}: {shapes}")
            sources[name] = HyperSpectralDataCube(
                path,
                train=split == "train",
                percentage_of_empty_cubes=0,
                include_raw=include_raw,
                mix=False,
                seed=validation_seed
                if split == "validation" and validation_seed is not None
                else seed,
            )
        files = [source.files[0] for source in sources.values()]
        if previous:
            check_split_files(previous, files)
        previous.extend(files)
        result[split] = BalancedScenes(sources, patches_per_scene)
    return result
