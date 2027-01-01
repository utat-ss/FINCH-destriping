# Observation-only patch scaling

Use `destriping.data.observed` for a single floating-point DHW patch. Existing loaders and SceneRange are unchanged. N1 estimates the minimum and maximum of the observed patch. N2 uses the 0.5th and 99.5th percentiles with linear interpolation on the flattened patch in double precision. Endpoints are cast back to the input dtype. All bands and pixels share the same affine map. The patch is clipped before conversion to signed intensities. This removes the tails even when they contain real features.

```python
from destriping.data.observed import raw_identity, restore_observed

def reconstruct(signed):
    return model.reconstruct(signed[None, None])[0, 0]

# model.eval() and torch.inference_mode() are the caller's responsibility.
baseline = raw_identity(observed)
estimate = restore_observed(observed, reconstruct, "N1")
```

Use FP32 32-cubed input on the model device for FINCH. The transform itself also supports FP64 and non-cubic patches. Inference sees only the observation. If a percentile span collapses, use observed extrema. If extrema differ by at most 32 machine epsilons times max(1, absolute endpoints), use the midpoint plus or minus that precision floor. This maps a constant to zero without amplifying tiny variations to full contrast.

For limits L and H, signed input is 2 (clip(Y,L,H) - L) / (H-L) - 1. Invert a signed prediction P as L + (P+1)(H-L)/2 without output clipping. The optional `subtract_residual=True` instead subtracts (signed input - P)(H-L)/2 from the original observation. This preserves any discarded excess, including real stripe offsets. It cannot recover what the network would have predicted from unbounded inputs.

For comparisons, score raw predictions against the same raw target. The common signed reference, scene-specific PSNR/SSIM range, clean-scene diagnostic and clean-patch diagnostic belong only in retrospective evaluation. A recorded scene range does not imply a calibrated sensor range. Patch-dependent bounds may cause discontinuities across overlapping patches.

## Training history

The D3.4 and D3.5 models used N0 clean-scene limits during training. D3.7
tested observation-only inference on those weights. The D3.9 reference B
uses the regularized D3.5 weights with N1 inference.

The final D3.8 model C trained with N1 and a clean loss weight of 0.5.
During training the observation Y sets the bounds for both Y and its paired
target X. Apply the affine map to X **without clipping**, even if the mapped
target falls outside [-1, 1]. The separate clean preservation input uses
its own observed bounds and zero residual target. At validation and inference,
fit each observation independently and invert its prediction using its own
bounds. See the [training entry point](supervised.md) for the recorded seeds
and fixed step-600 comparison.
