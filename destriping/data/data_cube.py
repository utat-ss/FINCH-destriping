"""Sample paired clean and striped patches from split-local raw MATLAB cubes."""

# stdlib
import os
import zlib
from collections import OrderedDict

# external
import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset

from ..augmentation_pipeline.apply_stripes import add_stripes
from .normalization import SceneRange
from .sampling import scene_info


def _identities(paths):
    for path in paths:
        info = os.stat(path)
        yield info.st_dev, info.st_ino


def check_split_files(training, evaluation):
    """Reject shared files, aliases and registered parent/variant overlap."""
    if not set(_identities(training)).isdisjoint(_identities(evaluation)):
        raise ValueError("Training and evaluation files must be disjoint")
    train_groups = {scene_info(path)[0] for path in training}
    eval_groups = {scene_info(path)[0] for path in evaluation}
    overlap = (train_groups & eval_groups) - {None}
    if overlap:
        raise ValueError(f"Scene families must be disjoint across splits: {overlap}")


def cutmix_augmentation(cube1, cube2, size=16, *, rng=None):
    """Copy a subvolume without writing into a view of the source cube."""
    rng = np.random.default_rng() if rng is None else rng
    starts = rng.integers(0, np.array(cube1.shape[-3:]) - size + 1)
    region = (slice(None),) + tuple(slice(i, i + size) for i in starts)
    result = cube1.clone()
    result[region] = cube2[region]
    return result


def mixup_augmentation(cube1, cube2, alpha=0.5, *, rng=None):
    """Blend two patches without modifying either source."""
    rng = np.random.default_rng() if rng is None else rng
    weight = rng.beta(alpha, alpha)
    return weight * cube1 + (1 - weight) * cube2


def _crop(cube, rng, spectral_start=None):
    starts = rng.integers(0, np.array(cube.shape) - 31)
    if spectral_start is not None:
        starts[0] = spectral_start
    patch = cube[tuple(slice(i, i + 32) for i in starts)].unsqueeze(0)
    return patch, tuple(map(int, starts))


class HyperSpectralDataCube(Dataset):
    """Sample raw DHW cubes from one directory or a single explicit MAT file."""

    def __init__(
        self,
        directory,
        label="data",
        train=True,
        percentage_of_empty_cubes=0.6,
        percent_of_scene=(0.01, 0.1),
        val_len=None,
        train_len=None,
        *,
        seed=0,
        stripe_config=None,
        cache_size=1,
        bounds=None,
        mix=False,
        allow_ksc=False,
        include_raw=False,
    ):
        self.include_raw = include_raw
        self.directory = directory
        self.train = train
        self.percentage_of_empty_cubes = percentage_of_empty_cubes
        self.percent_of_scene = percent_of_scene
        self.files = []
        self._starts = {}
        if os.path.isfile(directory):
            directory, filename = os.path.split(directory)
            filenames = [filename]
        else:
            filenames = sorted(os.listdir(directory))
        for filename in filenames:
            if not filename.lower().endswith(".mat"):
                continue
            path = os.path.join(directory, filename)
            group, starts = scene_info(path, label)
            if self.train and group == "ksc" and not allow_ksc:
                continue
            self.files.append(path)
            self._starts[path] = starts
        if not self.files:
            raise ValueError(
                f"No eligible MATLAB scenes in {directory}. KSC is excluded from training by default."
            )
        self.dataset_size = train_len if train else val_len
        self.label = label
        self.seed = seed
        self.epoch = 0
        self.stripe_config = dict(stripe_config or {})
        if self.stripe_config.get("gaussian_noise") or self.stripe_config.get(
            "snp_noise"
        ):
            raise ValueError("Only stripe corruption is supported in this dataset")
        if cache_size < 0:
            raise ValueError("cache_size must be nonnegative")
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self._limits = {}
        self.bounds = None if bounds is None else SceneRange(*bounds)
        self.mix = mix

    def __len__(self):
        return self.dataset_size if self.dataset_size is not None else len(self.files)

    def set_epoch(self, epoch):
        """Call before creating the training iterator.

        Evaluation stays fixed.

        """
        if self.train:
            self.epoch = epoch

    def load_cube(self, file_path):
        """Read a raw cube.

        Cached tensors must be treated as read-only.

        """
        if file_path in self._cache:
            self._cache.move_to_end(file_path)
            return self._cache[file_path]
        data = scipy.io.loadmat(file_path, variable_names=[self.label])[self.label]
        if data.ndim != 3 or min(data.shape) < 32 or data.dtype.kind not in "iuf":
            raise ValueError(
                f"Expected a real DHW cube of at least 32 per axis: {data.shape}"
            )
        cube = torch.from_numpy(data.astype(np.float32, copy=False))
        if file_path not in self._limits:
            if self.bounds is None:
                self._limits[file_path] = SceneRange.fit(cube)
            else:
                if not torch.isfinite(cube).all():
                    raise ValueError("Nonfinite scene")
                self._limits[file_path] = self.bounds
        if self.cache_size:
            self._cache[file_path] = cube
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return cube

    def __getitem__(self, index):
        path = self.files[index % len(self.files)]
        cube = self.load_cube(path)
        limits = self._limits[path]
        # Stable across worker schedules. Extra mix draws cannot change stripes.
        scene = zlib.crc32(os.path.basename(path).encode("utf-8"))
        streams = np.random.SeedSequence(
            [self.seed, scene, int(self.train), self.epoch, index]
        )
        crop, mix, empty, scale, stripe = map(np.random.default_rng, streams.spawn(5))
        allowed = self._starts[path]
        spectral_start = None if allowed is None else crop.choice(allowed)
        patch, origin = _crop(cube, crop, spectral_start)
        stripe_seed = int(stripe.integers(0, 2**63 - 1))
        synthetic = self.train and empty.random() < self.percentage_of_empty_cubes
        if synthetic:
            # The legacy empty example represents zero in model space.
            patch = torch.full_like(patch, (limits.low + limits.high) / 2)
        elif self.train and self.mix and mix.random() < 0.5:
            # Mixing within one source keeps a single meaningful intensity scale.
            # Keep the same original bands in both mapped crops.
            other, _ = _crop(cube, mix, spectral_start)
            blend = cutmix_augmentation if mix.random() < 0.5 else mixup_augmentation
            patch = blend(patch, other, rng=mix)

        noisy = add_stripes(patch, self.stripe_config, layout="1DHW", seed=stripe_seed)
        clean, corrupted, metadata = limits.normalize_pair(patch, noisy)
        if synthetic:
            clean = torch.zeros_like(clean)
            corrupted = torch.zeros_like(corrupted)
        metadata.update(
            stripe_seed=stripe_seed, synthetic_empty=synthetic, origin_dhw=origin
        )
        sample = {
            "corrupted_input": corrupted,
            "input": clean,
            "scale": scale.uniform(*self.percent_of_scene),
            "normalization": metadata,
        }
        if self.include_raw:
            sample.update(raw_clean=patch.clone(), raw_observed=noisy.clone())
        return sample
