# Adaptive patch restoration

Use destriping.adaptive.restore(observed, model.reconstruct, rule) with the supervised model in evaluation mode. Supply a single finite signed FP32 patch of shape (1,1,32,32,32), scaled as in D3.5. Construct Rule(**parameters) from either entry in frozen.json. The call returns the restored tensor and scalar network fraction. It requires no clean image, scene identity or corruption metadata.

Column correction subtracts positive column-mean excess over a reflected local five-column median independently by band. The selected score is RMS of this subtraction. Equal rule endpoints give a hard switch strictly above the threshold. Otherwise use a linear ramp clipped to [0,1] between endpoints. Zero selects the column method and skips the network for column-derived scores. One returns the U-Net reconstruction. Intermediate values linearly interpolate the two outputs. No output clipping is applied.

Fit only on labeled calibration data from the three training scenes. For each patch store base = mean((column - target)^2), cross = mean((column - target) * (network - column)) and delta = mean((network - column)^2). At network fraction a the squared error is base + 2*a*cross + a*a*delta. Using these moments avoids repeated image reconstruction in the grid search. fit minimizes the mean of patch RMSE over a 21-quantile grid, with paired striped and clean controls. Choose the feature separately for each rule by leave-one-scene-out error, then refit thresholds on all three scenes. The caller is responsible for provenance and split separation. The fitting routine rejects scene labels outside the training list.

## Feature limitations

- Column RMS responds to thin bright structures and may miss broad uniform offsets. Strong bands dominate the energy.
- The 95th percentile of positive column deviations is less sensitive to isolated outliers but can miss sparse stripes.
- Normalized horizontal versus vertical gradient contrast can mistake vertical edges for stripes. Nearly flat patches have little gradient information. A small denominator floor prevents division by zero.
- Adjacent-band differences in column corrections highlight spectral inconsistency but may also flag genuine absorption features or spectral discontinuities. Spectrally consistent stripes may be missed.
- Network residual RMS can include learned smoothing and systematic bias even on uniform inputs. This candidate always requires inference.

Full clean-scene limits in the simulation are a calibration assumption. Transferring the numerical thresholds to a different sensor or normalization convention requires independent checks. D3.6 uses no scene-specific inference thresholds. Calibration scenes are familiar to the network. Validation labels and oracle references are for retrospective reporting only.
