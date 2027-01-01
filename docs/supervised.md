# Supervised residual training

## Environment

Run from the repository root with the dedicated supervised environment
active. The legacy Poetry environment and the isolated lint environment
serve separate purposes. The Poetry lockfile does not define this workflow.
The supervised loop uses native PyTorch and the genuine Diffusers
`BaseOutput`. It requires neither Lightning nor W&B.

| Component | Version in the supervised environment | Purpose |
| --- | --- | --- |
| Python | 3.12.16 | CLI and tests |
| PyTorch | 2.9.1+cu128 | FP32 model, optimizer and CUDA execution |
| Diffusers | 0.35.2 | U-Net output type |
| NumPy | 2.5.5 | Sampling, array archives and scoring |
| SciPy | 1.18.1 | MATLAB scene loading |
| h5py | 3.16.0 | Dataset preparation and HDF5 tests |
| pytest | 9.2.0 | Regression tests |

These are reference versions. For the recorded GPU workflow use a compatible
NVIDIA driver and CUDA-enabled PyTorch. The CLI defaults to `--device cuda`.
The `cpu` option supports synthetic checks. CPU runs do not establish exact
GPU replay. The legacy augmentation exporter also needs matplotlib, spectral
and torchvision. Its output directory must be new, including on reruns.

Use the raw float32 DHW cubes from [dataset preparation](../datasets/PREPROCESSING.md).
Only the `paths` mapping in `configs/supervised.json` is read. Relative paths
resolve from the working directory. The runner opens only Pavia University,
Pavia Centre, Salinas and Indian Pines. Keep the original filenames because
basenames participate in crop and corruption seeding.

## Training configurations

| Run | Normalization | Clean weight | Checkpoint ranking |
| --- | --- | ---: | --- |
| D3.4 baseline and D3.5 A | N0 | 0 | Pooled signed validation RMSE |
| D3.5 B, clean preservation | N0 | 0.5 | Pooled signed validation RMSE |
| D3.8 C, matched training | N1 | 0.5 | Pooled source-unit validation RMSE |

Omitting `--normalization` selects N0. If the weight is omitted, N0 uses 0
and N1 uses 0.5. An explicit finite nonnegative `--clean-loss-weight`
overrides the mode default. At zero the clean training pass is skipped.
The D3.9 comparison used N1 inference for both B and C. Training B with
the N0 command reproduces its training policy, including N0 validation.

Each command starts from fresh initialization. Create the parent directory
first and use a separate, nonexistent destination for every run. Leave at
least 3 GiB free. The examples use PowerShell in the active environment.

```powershell
$config = 'configs/supervised.json'
$runs = '../FINCH-runs'
New-Item -ItemType Directory -Force -Path $runs | Out-Null

# Original N0 and regularized N0, one seed each
python -B -m destriping.train_supervised $config "$runs/A20261228" --normalization N0 --clean-loss-weight 0 --seed 20261228 --steps 1000
python -B -m destriping.train_supervised $config "$runs/B20261228" --normalization N0 --clean-loss-weight 0.5 --seed 20261228 --steps 1000

# Final matched configuration, single seed
python -B -m destriping.train_supervised $config "$runs/C20261228" --normalization N1 --clean-loss-weight 0.5 --seed 20261228 --steps 1000
```

To reproduce the three recorded C seeds instead of the single-seed example,
use the same variables and a fresh set of destinations.

```powershell
foreach ($seed in 20261228, 20261229, 20261230) {
    python -B -m destriping.train_supervised $config "$runs/C$seed" --normalization N1 --clean-loss-weight 0.5 --seed $seed --steps 1000
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
```

## Sampling, targets and validation

The seed controls model initialization and the balanced training sampler.
Epoch 1 separates the training sequence from the earlier epoch-zero probe.
The sampler visits each scene-local index once, with independent crop and
stripe streams. D2.2 stripes are applied in raw units before scaling. No
empty examples or mixing are used. Each update uses one 32-cubed patch,
FP32 Adam at 0.0001 and timestep zero. The CLI accepts multiples of 100
from 100 through 1000.

N0 clips the pair to shared clean-scene bounds and scales to [-1, 1].
Those bounds are a research assumption. N1 uses `matched_update` with
the [observed patch transform](observed_normalization.md). For raw clean X
and striped Y, the residual target is N_Y(Y) - N_Y(X). The clean target
uses Y's affine transform without clipping. The independent preservation
pass targets zero residual on N_X(X). The objective adds weighted clean
MSE to stripe MSE. An observed span W weights squared source errors by
4/W², so normalized training losses across modes are not directly comparable.

Both modes draw 64 fixed Indian Pines patches at seed 20261228, epoch zero.
Validation occurs at step zero and every 100 updates. The reusable CLI
regenerates these pairs from the loader. The archived D3.8 driver instead
read the frozen D3.7 arrays. Optional read-only checks before the first
update require the corresponding historical bundle.

- N0 accepts `--archive ../FINCH-data/D3.4` to verify coordinates, stripe
  seeds and signed validation pairs.
- N1 accepts `--archive ../FINCH-data/D3.7` to verify both raw and signed
  validation arrays after the 384 calibration pairs. The runner uses the
  regenerated pairs for scoring. It does not load historical weights.

## Outputs and checkpoint choice

Use **step600.pt** for the fixed D3.8 and D3.9 comparison for each seed.
The historical schedule ran 1,000 updates. The runner separately writes
the final numbered checkpoint and `best.pt` for the earliest minimum of
the selected validation metric. Checkpoints include model weights, update
and run configuration with the initial parameter hash, normalization and
clean loss weight. Adam state is omitted.

- `config.json`, `training.csv` and `runtime.json` record settings, pre-update
  losses, a trailing mean over up to 100 steps, timings and memory.
  `coordinates.csv` records zero-based crop starts and integer stripe seeds.
  Keep seeds as integers or text. The loader's `clipped` field always reports
  the N0 reference. N1 also logs raw hashes, observed spans and out-of-bounds
  paired targets.
- N0 keeps the original `(N,2,D,H,W)` prediction layout, signed metrics,
  raw RMSE, PSNR, SSIM and SAM. Identity and column baselines run once.
- N1 saves signed U-Net predictions as `(2,N,D,H,W)` in D3.8 order,
  striped observations then clean controls. `validation_bounds.npy` holds
  the matching `(2,N,2)` low and span values. Each prediction is inverted
  in double precision without clipping before comparison with raw X.
  `validation.csv` reports pooled `raw` and `clean` RMSE and `patches.csv`
  gives per-patch errors. Only the striped branch ranks checkpoints.

For CPU-only routing tests with synthetic data and a lightweight model,
run `python -B -m pytest -q tests/test_train_supervised.py tests/test_matched.py tests/test_pipeline.py`.
See [supervised results](supervised_results.md) for the evaluation archive
and the limits of the reported results.
