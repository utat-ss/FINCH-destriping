# D2.2 stripe augmentation

Use D1 raw MATLAB scenes in separate train and evaluation directories. Each file
must contain a finite `data` cube in spectral-first (D,H,W) order. The sampler
reads only the immediate directory. Do not use D1's `--normalize` copies for
this baseline.

```python
from destriping.data.data_cube import HyperSpectralDataCube
from destriping.data.normalization import SceneRange

dataset = HyperSpectralDataCube(
    train_directory, train=True, train_len=1024, seed=20261228,
    percentage_of_empty_cubes=0, cache_size=1,
)
dataset.set_epoch(0)
sample = dataset[0]
meta = sample["normalization"]
limits = SceneRange(meta["source_min"], meta["source_max"])
raw_target = limits.inverse(sample["input"])
```

## Clean and corrupted pairs

The loader crops a raw patch, adds stripes to a separate tensor and maps
both through `2 * (clamp(x, low, high) - low) / (high - low) - 1`.
The two float32 tensors have shape (1,32,32,32) and batch to (B,1,D,H,W).
`scale` retains the independent percent-of-scene draw for model conditioning.
The normalization dictionary includes the method, limits, stripe seed,
synthetic-empty flag and separate clean and corrupted counts below and
above the limits before clipping. Fractions divide these counts by all
band-pixels. Inversion recovers unclipped intensities within floating-point
precision. Clipped inputs can only be recovered to their nearest bound.

By default each scene supplies its own extrema before cropping. A constant
scene has no defined min-max transform and raises an error. A flat band
gets zero noise. A constant patch in a varying scene uses valid scene limits.
The legacy synthetic-empty option returns two zero tensors in model space.
Disable it with `percentage_of_empty_cubes=0` for stripe-only comparisons.
CutMix and MixUp are opt-in with `mix=True` and use another crop from the
same training scene to preserve consistent units. Evaluation never mixes.

## Splits, inference and memory

Split source scenes **before** constructing datasets. Each dataset maintains
its own limits and a per-worker least-recently-used cache of raw tensors.
`cache_size=1` keeps one cube per worker. Zero disables tensor caching.
Limits persist for the lifetime of the dataset in that process. Treat the
files and cached tensors as immutable. Use fewer workers if memory is tight.

The Lightning data module rejects train/evaluation file aliases. It cannot
detect copied scenes or overlapping spatial crops. For spatial splits,
materialize disjoint subsets first. Supplying full cubes to both samplers
would still allow overlapping patches. The existing test loader reuses
validation scenes, so it cannot establish independent test performance.

Per-scene scaling assumes a complete scene and clean reference limits
for simulated corruption. For real inference a clean reference is generally
unavailable. For a strict held-out evaluation, streaming inference or a
spatial split, compute one pair of limits on **training data only** and pass
the same `bounds=(low, high)` to all splits and inference. Do not estimate
limits from held-out targets. Monitor clipping under distribution shift.

## Stripe model and random streams

`add_stripes(x, configs=None, *, layout=None, seed=None, generator=None)`
uses the same Torch kernel for NumPy (H,W,D) and Torch (1,D,H,W).
Specify `layout="DHW"` for spectral-first 3D inputs. Pass a seed or a
device-matched Torch generator. CUDA tensors stay on CUDA. NumPy callers
also need Torch. The function returns an independent array or tensor in the
original layout. It does not clamp intensities. Use `SceneRange.normalize_pair`
for bounded model inputs.

The defaults match `destriping/augmentation_pipeline/stripe_only.json`.
Draw one strength uniformly from 0.01 to 0.30 for `stripe_intensity=-1`,
or use an explicit nonnegative strength. Multiply absolute standard normal
draws by this strength and each patch band's spatial range. The positive
offset is constant down the selected part of each column. No magnitude is
rounded. The mask uses exactly `round(width * stripe_frequency)` distinct
columns, favoring neighbors of up to `max_clusters` centers when enabled.
With fragmentation, each selected column has one contiguous segment of
uniform length from 1 through H and uniform valid start. At H=32 and 50%
frequency this covers about 25.8% of samples on average before clipping.
`by_layers=False` shares geometry across bands, with independent magnitudes.

The old mixed preset is restricted to the raw NumPy HWD interface. Its
Gaussian and salt-and-pepper stages retain legacy NumPy randomness and
bit-depth assumptions. The dataset rejects them. They are outside the
stripe-only reproducibility guarantee.

Dataset seeds depend on base seed, scene filename, split, epoch and index.
Give scenes distinct names across directories. Cropping, mixing,
empty draws, conditioning and stripes have independent streams. Call
`set_epoch` before creating each training iterator with a standalone dataset.
The supplied Lightning loader increments the epoch per iterator with
nonpersistent workers. Evaluation remains fixed. Recreating that loader
resets its counter. For exact resume, set the epoch explicitly on a standalone
dataset. CPU and CUDA generators can draw different samples from the same seed.
Compare identical masks and offsets to test arithmetic across devices.

Run `python -m pytest -p no:cacheprovider -o addopts= -o log_file= tests`
with the finch_gpu interpreter. The D2.2 replay script and figures live next
to the datasets outside this checkout.
