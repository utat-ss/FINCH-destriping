# FINCH supervised destriping baseline

## Research question

Can a residual 3D U-Net trained with observation-only scaling remove synthetic
column stripes while preserving genuine hyperspectral structure on unseen scenes?
This independent supervised baseline reuses the repository U-Net. It does not
reproduce the UTAT HSI-Diffusion paper, its initialization, staged pretraining,
diffusion objective or iterative inference.

## Data and separation

See [preparation instructions](../datasets/PREPROCESSING.md) for mirrors, offline
acquisition, integrity checks and band provenance. MATLAB cubes contain raw-scale
float32 `data` in DHW order. Original source values were preserved.

| Role | Scenes | Use |
| --- | --- | --- |
| Training | Pavia University, Pavia Centre, Salinas | Balanced cycle, fresh crops |
| Validation | Indian Pines | 64 fixed observations, checkpoint comparison |
| Independent evaluation | Botswana, Cuprite 188 | 64 fixed observations each, evaluation only |
| Excluded | KSC, Cuprite 224 | Unresolved intensity anomaly and parent of the filtered variant |

The evaluation used the original filenames, seed 20261228, evaluation epoch
zero and indices 0 through 63. Scene-specific NumPy seed streams separate
crop coordinates from stripe seeds. Each 32-cubed crop has a distinct start.
Cuprite 188 permits only 32 consecutive one-based source bands from the map.
Botswana indices refer to the supplied cube. Of 2,016 pairs per scene, 13
Botswana pairs and 3 Cuprite pairs overlapped in all three dimensions.

### Replaying coordinates and stripe seeds

The sampler in `destriping/data/data_cube.py` starts a new NumPy seed sequence
for each index. The CRC uses the case-sensitive basename including the extension
(`botswana.mat` or `cuprite_188.mat`), encoded as UTF-8. The two zeros represent
`int(train)` and epoch. The five children control crop, mixing, empty samples,
scale and stripes, in that order. This snippet needs only metadata.

```python
import zlib
import numpy as np
from destriping.data.sampling import valid_starts
from destriping.data.scenes import CUPRITE_BANDS

def replay(filename, shape_dhw, index):
    scene = zlib.crc32(filename.encode("utf-8"))
    children = np.random.SeedSequence([20261228, scene, 0, 0, index]).spawn(5)
    crop = np.random.default_rng(children[0])
    stripe = np.random.default_rng(children[4])
    mapped = None
    if filename == "cuprite_188.mat":
        allowed = valid_starts(CUPRITE_BANDS, shape_dhw[0])
        mapped = crop.choice(allowed)
    start = crop.integers(0, np.array(shape_dhw) - 31)
    if mapped is not None:
        start[0] = mapped
    return tuple(map(int, start)), int(stripe.integers(0, 2**63 - 1))
```

Use shapes `(145, 1476, 256)` and `(188, 512, 614)` respectively. Botswana
uses all three zero-based starts from the vector draw. Cuprite first chooses
one of 95 valid mapped starts. Then `_crop` still draws **all three** values
in DHW order with exclusive upper bounds. It discards the depth draw and
overwrites it with the chosen mapped start. Drawing only H and W after
`choice` changes the spatial coordinates. The separate stripe stream is
unaffected. Compare indices 0 through 63 against `sampling_manifest.csv`,
reading stripe seeds as integers to preserve all digits.

## Model and objective

The unchanged D2.2 generator adds clustered, fragmented vertical stripes in raw
units, independently by layer, with nominal column frequency 0.5 and strength
drawn uniformly from 0.01 to 0.30. Offsets scale with the band span. There is
no extra noise, clipping of predicted outputs, empty sampling or mixing.

For clean X and striped Y, N1 fits one range across the observed DHW patch.
With a = min(Y), W = max(Y) - a, use N_Y(Z) = 2(Z-a)/W - 1. The precision
floor for flat inputs is described in [observed normalization](observed_normalization.md).
Configuration C uses the same affine map on X without clipping it. The clean
control is separately normalized as N_X(X). At timestep zero, with scale
conditioning disabled, minimize

```text
MSE(f(N_Y(Y)), N_Y(Y) - N_Y(X)) + 0.5 MSE(f(N_X(X)), 0)
```

Decode N_Y(Y) minus the predicted residual using the observed range. The stripe
loss weights squared source errors by 4/W². Configuration B used the original
clipped clean-scene scaling in training. Both models use N1 at independent
inference. The conventional method subtracts positive column-mean excess over
a reflected five-column median. The hybrid averages this correction's output
and C's reconstruction in signed space, equally for each seed. Identity returns
the raw observation. There is no ensemble or adaptive routing.

Three matched seeds (20261228, 20261229, 20261230) used 1,000 FP32 updates each,
Adam at 0.0001, batch one. On Indian Pines at step 600, standalone RMSE fell
from 87.84 for B to 64.55 for C. Clean distortion fell from 84.70 to 49.81.
C at step 1,000 had higher RMSE (66.51) and seed SD (7.56 versus 0.50).
Step 600 and the candidate roles were fixed before independent access.

## Locked D3.9 results

Raw RMSE pools all measurements per scene and seed. The table gives seed
means, with sample SD on the primary endpoint. The two deterministic methods
ran once. All methods scored the same original targets and raw change masks.

| Scene | Identity | Column | B | C primary | C hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Botswana | 165.34 | 112.12 | 81.64 | 48.25 ± 2.01 | 67.84 |
| Cuprite 188 | 111.77 | 76.24 | 39.73 | 23.94 ± 1.89 | 42.02 |

C beat all three comparators on pooled RMSE for each seed. Its relative
reductions versus identity were 70.82% and 78.58%. C reduced mean spectral
angle from 3.807° to 1.438° and from 1.823° to 0.460° respectively.
PSNR and band-wise SSIM use fixed empirical clean scene ranges only at
scoring. SAM uses inverse-scale spectra and omits zero-norm pairs.

**Preservation remains imperfect.** All observed C losses to identity were
in the weakest within-scene tercile. Average clean RMSE for C versus hybrid
was 27.05 versus 21.31 on Botswana and 10.03 versus 9.74 on Cuprite. The hybrid
increased Cuprite clean strong-edge attenuation from 0.87% to 1.38%. No
Botswana pixels passed the frozen oriented-edge masks. Those local errors
are undefined. Relative severity ranks do not define equal physical severity
across scenes. Overlapping crops and repeated seeds are not independent scenes.

## Reproduction from the external research bundle

The external bundle is separate from Git. Request an authorized copy from
the FINCH project maintainer, including the historical inputs, evaluation
drivers, checkpoints and original helper source. No public download is assumed.
Keep the sibling `FINCH-data/` layout and original filenames.

- `D3.9/` contains the evaluation drivers, frozen files, manifests, results
  and reports. Use `checkpoint_manifest.json` for paths relative to
  `FINCH-data/` and expected SHA-256 values.
- `D3.5/B<seed>/step600.pt` and `D3.8/C<seed>/step600.pt` hold the six model
  checkpoints. Keep the earlier D3 archives together, including the D3.7
  validation observations and D3.8 reference records used by the preflight.
- Original and converted inputs live under `mat_sources/`, `cubes/` and
  `D23-cuprite-188/`. See the preparation guide for separate acquisition
  and verification requirements.

### Historical helper identity

The evaluation used commit `17e8899bb76bb40a65e544a265b060fc72380c9f`
plus the then-uncommitted `destriping/independent.py`. Neither
`frozen_protocol.md` nor `frozen_config.json` lists its digest. The separate
pre-access `protocol_checksum.json` records it under the top-level `helper`
key. The `protocol` field of `started.json` records the SHA-256 of that
checksum file. The externally reviewed pre-cleanup helper matched
`91086c3d08c90604bd49bf8704e2ae87d649d4892f0e159b84c03f2dbc32cda5`.

The committed helper adds window-size validation and has different bytes.
Use the verified historical copy for exact replay, preserving line endings.
Keep the original lock and archive intact. For routine checks from the
repository root, use the supervised environment and the current helper.
These commands inspect saved records and synthetic tests without test cubes.

```powershell
python -B -m pytest -q tests/test_independent.py tests/test_matched.py tests/test_observed.py
$run = '../FINCH-data/D3.9'
Get-Content "$run/frozen_protocol.md"
Get-FileHash "$run/frozen_config.json" -Algorithm SHA256
Get-Content "$run/protocol_checksum.json"
Import-Csv "$run/per_scene.csv" | Where-Object { $_.group -eq 'all' }
Get-Content "$run/integrity.json"
```

For an authorized replication only, use an isolated checkout at the historical
commit with the verified helper and identical historical inputs. Start with
only the D3.9 scripts in a fresh D3.9 output directory. This creates a new,
separately timestamped lock. Never rerun over a completed archive. The
replication sequence using the corrected reporting driver is

```powershell
python -B "$run/archive_guard.py" before
python -B "$run/engine.py"
python -B "$run/freeze.py"
python -B "$run/sample.py"
python -B "$run/report_aggregate.py"
python -B "$run/audit.py"
python -B "$run/figures.py"
python -B "$run/archive_guard.py" after
```

The reporting copy filters run-only timing fields out of patch-level
undefined counts. The frozen aggregation file is retained for comparison.
Historical experiment modules are never imported. The original results
are available in the external report, including per-seed and per-patch CSVs.

## Resources and scope

Python 3.12, PyTorch 2.9.1+cu128, Diffusers, NumPy, SciPy and matplotlib
were used on an RTX 5060 Laptop GPU with 8 GB VRAM. The three N1 training runs
took about 16 minutes together with roughly 1,028 MiB peak allocated memory.
Standalone independent inference took about 34 ms per input with less than
250 MiB allocated by PyTorch, excluding data loading, transfers and scoring.

The results measure recovery from the specified synthetic process on two
public scenes. They cannot establish performance on flight measurements,
physical radiance fidelity, real detector artifacts or full-scene tile seams.
Future research questions include the similarity between simulated and measured
detector errors and the downstream effect of residual spectral distortion.
These data are now evaluated holdouts and should not be used for tuning.
