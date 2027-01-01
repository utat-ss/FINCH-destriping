"""Lightning data loaders for split-local FINCH scenes."""

# external
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from .data_cube import HyperSpectralDataCube, check_split_files


class _TrainingLoader(DataLoader):
    """Advance the dataset seed before nonpersistent workers are created."""

    _next_epoch = 0

    def __iter__(self):
        self.dataset.set_epoch(self._next_epoch)
        self._next_epoch += 1
        return super().__iter__()


class DataModule(pl.LightningDataModule):
    """Keep scene caches and statistics local to each dataset."""

    def __init__(
        self,
        batch_size: int = 512,
        val_batch_size: int = 32,
        workers=8,
        train_split_percentage=1,
        cubes_filename=None,
        percentage_of_empty_cubes=0.1,
        train_len=None,
        val_cubes_filename=None,
        val_len=None,
        seed=0,
        stripe_config=None,
        cache_size=1,
        bounds=None,
        mix=False,
        allow_ksc=False,
        **_unused,
    ):
        super().__init__()
        self.train_dataset = self.val_dataset = self.test_dataset = None

        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.workers = workers
        self.train_split_percentage = train_split_percentage
        self.cubes_filename = cubes_filename
        self.percentage_of_empty_cubes = percentage_of_empty_cubes
        self.train_len = train_len
        self.val_cubes_filename = val_cubes_filename
        self.val_len = val_len
        self.options = dict(
            seed=seed,
            stripe_config=stripe_config,
            cache_size=cache_size,
            bounds=bounds,
            mix=mix,
            allow_ksc=allow_ksc,
        )

    def setup(self, stage="fit"):
        """Build paired datasets for all stages from disjoint source paths."""
        if self.cubes_filename is None:
            raise ValueError(f"Missing training scene directory for stage {stage}")
        if self.val_cubes_filename is None:
            raise ValueError("Provide a separate validation directory")
        self.train_dataset = HyperSpectralDataCube(
            self.cubes_filename,
            train=True,
            **self.options,
            percentage_of_empty_cubes=self.percentage_of_empty_cubes,
            train_len=self.train_len,
            val_len=self.val_len,
        )
        self.val_dataset = HyperSpectralDataCube(
            self.val_cubes_filename,
            train=False,
            **self.options,
            percentage_of_empty_cubes=self.percentage_of_empty_cubes,
            train_len=self.train_len,
            val_len=self.val_len,
        )
        check_split_files(self.train_dataset.files, self.val_dataset.files)
        self.test_dataset = HyperSpectralDataCube(
            self.val_cubes_filename,
            train=False,
            **self.options,
            percentage_of_empty_cubes=self.percentage_of_empty_cubes,
            train_len=self.train_len,
            val_len=self.val_len,
        )

    def train_dataloader(self):
        """Shuffle training indices and advance patch seeds each epoch."""
        return _TrainingLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.options["seed"]),
            num_workers=self.workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        """Use stable validation crops and stripe seeds."""
        dataloader = DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=True,
            drop_last=False,
        )

        return dataloader

    def test_dataloader(self):
        """Retain the legacy use of validation scenes for testing."""
        dataloader = DataLoader(
            self.test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=True,
            drop_last=False,
        )

        return dataloader
