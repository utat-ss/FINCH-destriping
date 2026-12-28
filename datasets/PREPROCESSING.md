# Preparing FINCH datasets

Run from the repository root with NumPy, SciPy and h5py available.
Use a dedicated output directory outside the checkout. **Rerunning the
command replaces generated files with the same names.**

```powershell
$python = 'C:\Users\jiahong\miniconda3\envs\finch_gpu\python.exe'
$out = 'E:\UTAT\destriping\FINCH-data'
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
& $python datasets/prepare_finch_datasets.py --icvl 'E:\path\to\ICVL' --out $out
```

The reader expects `bands` from 400 to 700 nm in 10 nm steps and `rad`
shaped (31, 1392, 1300) or (1300, 1392, 31). It writes (31, 1300, 1392)
without padding or interpolation. The current sampler requires at least
32 bands. Keep these files separate. Only synthetic ICVL input has been
tested so far.
