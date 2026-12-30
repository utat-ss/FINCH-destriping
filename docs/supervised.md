# Controlled supervised experiment

From the repository root, use the isolated finch_supervised interpreter with PyTorch 2.9.1+cu128 and Diffusers 0.35.2. The following command starts a **new** run. Use a fresh directory outside the checkout.

```powershell
& "$HOME\miniconda3\envs\finch_supervised\python.exe" -B -m destriping.train_supervised configs/supervised.json ../FINCH-data/new-run --steps 1000
```

Only the paths mapping is read from the supplied JSON. Paths are relative to the working directory or absolute. The CLI accepts multiples of 100 through 1000. It refuses an existing output directory. No weights are loaded. A run writes its resolved experimental settings to config.json. Keep the same input filenames when replaying, since filenames participate in seeding.

Training rotates through the three training scenes using epoch 1 to separate these crops from the earlier epoch 0 single-patch probe. The epoch remains fixed because each scene-local index is visited only once. Seed 20261228, FP32, batch one, Adam at 0.0001 and the residual objective are fixed. D2.2 operates before shared signed scaling. Clean scene extrema are an experimental assumption and require independent calibration or an alternative on real observations. Evaluation checks reserved file identities and headers but never requests a test patch.

The 64 Indian Pines observations and clean controls stay fixed. coordinates.csv records zero-based depth, row and column starts, patch indices and exact integer stripe seeds. Treat seeds as text or integers to avoid spreadsheet precision loss. The column control subtracts positive deviations of each band’s column means from a reflected five-column running median. It receives only the image being processed.

Validation uses pooled voxel RMSE for selection, PSNR with span two, mean band SSIM and mean valid pixel angle after inverse scaling. Identity and column predictions are invariant across updates and stored once. The NPY archives contain paired predictions on striped and clean inputs in that order (N,2,D,H,W). best.pt stores the earliest minimum, step100.pt is for matched comparisons, and the numbered last checkpoint is the final state. Each contains model and optimizer weights. training.csv records pre-update MSE and a trailing mean over up to 100 steps. Validation is post-update except for the initial identity check.
