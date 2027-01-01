# Preparing FINCH datasets

Run from the repository root with NumPy, SciPy and h5py available in
the active Python environment. The PowerShell examples use a sibling
`FINCH-data` directory, matching `configs/supervised.json`.
Use a dedicated output directory outside the checkout. **Rerunning
`--satellite` or `--icvl` replaces generated files with the same names.**
The offline D2.3 commands below require fresh destinations.

```powershell
$python = (Get-Command python -CommandType Application).Source
$out = '../FINCH-data'
& $python datasets/prepare_finch_datasets.py --satellite --out $out
```

The script downloads missing MATLAB files from the Hugging Face mirrors
`wefab/Hyperspectral_Image_Dataset` (Pavia and Salinas) and
`danaroth/botswana`. It verifies SHA-256 for new and cached sources and
checks each MATLAB key and shape. A complete verified cache works offline.

```text
FINCH-data/
  mat_sources/                         Original MATLAB files
  cubes/
    pavia_university/pavia_university.mat
    salinas/salinas.mat
    botswana/botswana.mat
  labels/pavia_university_gt.mat
  icvl_31_bands/                       Optional local ICVL conversions
```

## Array conventions

Generated cubes are MATLAB v5 files with a float32 variable named `data`.
For height H, width W and spectral depth D, the conversion preserves
`data[d, h, w] == source[h, w, d]` for these satellite scenes at raw scale.

| Source | Source key | Output shape (D, H, W) |
| --- | --- | --- |
| PaviaU.mat | paviaU | 103 × 610 × 340 |
| Salinas_corrected.mat | salinas_corrected | 204 × 512 × 217 |
| Botswana.mat | Botswana | 145 × 1476 × 256 |

`PaviaU_gt.mat` stays a 610 × 340 uint8 class map under `paviaU_gt`
with labels 0 through 9. Pass an individual scene directory such as
`cubes/salinas` to `HyperSpectralDataCube`. It scans one directory level
and samples 32 × 32 × 32 patches. No further axis conversion is needed.

## Intensity scale

Keep the default raw scale for stripe experiments, including negative
Salinas values. To produce a separate [0, 1] copy, use a different root
with its own source cache.

```powershell
& $python datasets/prepare_finch_datasets.py --satellite --normalize --out "${out}-unit"
```

`--normalize` applies `(x - min) / (max - min)` across the entire cube,
including all bands. It rejects constant cubes and leaves labels unchanged.
The output does not store the original extrema. Retain the sources for
inverse scaling. D1 does not perform signed normalization or add stripes.

## ICVL

Supply local HDF5 MATLAB files in a separate input folder.

```powershell
& $python datasets/prepare_finch_datasets.py --icvl '../ICVL' --out $out
```

The reader expects `bands` from 400 to 700 nm in 10 nm steps and `rad`
shaped (31, 1392, 1300) or (1300, 1392, 31). It writes (31, 1300, 1392)
without padding or interpolation. The current sampler requires at least
32 bands. Keep these files separate. Only synthetic ICVL input has been
tested so far.

## Additional offline scenes (D2.3)

If you already have the delivered D23 folders, verify them in place. This
does not need the original downloads or write any files.

```powershell
$cli = 'datasets/prepare_finch_datasets.py'
& $python $cli --verify "$out\D23"
& $python $cli --verify "$out\D23-cuprite-188"
```

To rebuild, place authorized originals in a local folder. The registry in
`destriping/data/scenes.py` records the team Drive IDs and SHA-256 digests.
No Drive access is performed. NumPy inputs are loaded with pickling disabled.

| Scene | Local file | Source key | Output (D, H, W) |
| --- | --- | --- | --- |
| indian_pines | indian_pine_array.npy | NumPy array | 200 × 145 × 145 |
| pavia_centre | Pavia.mat | pavia | 102 × 1096 × 715 |
| ksc | KSC.mat | KSC | 176 × 512 × 614 |
| cuprite | Cuprite_f970619t01p02_r02_sc03.a.rfl.mat | X | 224 × 512 × 614 |

```powershell
$rebuilt = "$out\D23-rebuilt"
& $python $cli --sources "$out\D23-sources" --out $rebuilt
& $python $cli --verify $rebuilt
& $python $cli --derive-cuprite $rebuilt --out "$out\D23-derived"
& $python $cli --verify "$out\D23-derived"
```

Add `--scenes indian_pines pavia_centre` to the source command to build
only those scenes. Conversion verifies the source file, rejects lossy
float32 casts, reloads the temporary MATLAB output and checks each band.
It publishes the complete bundle as `cubes/<scene>/<scene>.mat` and
`manifest.json`. The manifest records source dtype and shape, raw statistics,
and a numerical SHA-256 over little-endian float32 samples in DHW C order.
The verifier checks the registered numeric digest and recomputes statistics.
The output is always raw float32 under `data`. Offline modes reject
`--normalize`. A subset manifest describes the scenes actually exported.

### Scene selection and spectral continuity

* **KSC is excluded from training by default.** Its 108,787 values in
  65,509–65,535 are separated from all other samples (at most 1,244).
  Their meaning remains unresolved. No masking, reinterpretation or
  rescaling is applied at conversion. Inspect with `train=False`.
  `allow_ksc=True` is an explicit training override pending scientific review.
* Keep Cuprite 224 as the master. The optional variant is stored separately
  as `cuprite_188.mat` with `band_map.json`. It retains original one-based
  bands 3–103, 114–147 and 168–220. No wavelength interpolation is performed.
  The loader samples only the 95 of 157 possible starts whose 32 original
  band numbers are consecutive. A missing map for Cuprite 188 is an error.
* Pass a single scene directory to the loader. A generic mapped scene can
  supply `<stem>.bands.json` or a directory-wide `band_map.json` with
  `source_bands_one_based`, a strictly increasing list of positive integers.
  Use separate folders for different maps. The same constraints apply to
  both source patches when mixing.
* Use one Cuprite representation per experiment. The data module checks
  training and evaluation files for aliases and shared scene identities.
  Call `check_split_files(train.files, evaluation.files)` if constructing
  datasets directly. Canonical names and known full shapes identify the
  registered offline scenes. Preserve provenance when making custom crops.
  Renamed, resized files without metadata require a separate overlap check.
  Existing test and validation loaders still share one evaluation directory.
