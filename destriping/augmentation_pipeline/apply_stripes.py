"""Add vertical stripes to NumPy HWD scenes or Torch 1DHW samples."""

# stdlib
import math

# external
import numpy as np
import torch


def _mask(shape, config, generator, device):
    """Select distinct columns, optionally with contiguous vertical
    fragments."""
    depth, height, width = shape
    layers = depth if config.get("by_layers", True) else 1
    frequency = float(config.get("stripe_frequency", 0.5))
    if not 0 <= frequency <= 1:
        raise ValueError("stripe_frequency must be in [0, 1]")
    count = round(width * frequency)
    scores = torch.rand(layers, width, device=device, generator=generator)
    if config.get("clusters", True) and count:
        clusters = min(int(config.get("max_clusters", 10)), count)
        if clusters < 1:
            raise ValueError("max_clusters must be positive")
        centers = scores.topk(clusters).indices
        columns = torch.arange(width, device=device)
        distance = (columns - centers[..., None]).abs().amin(dim=1)
        scores = scores - distance
    selected = scores.topk(count).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(1, selected, True)
    if not config.get("fragmented", True):
        return mask[:, None, :]

    # One contiguous segment per selected column, at least one row.
    draws = torch.rand(2, layers, 1, width, generator=generator, device=device)
    length = (draws[0] * height).long() + 1
    start = (draws[1] * (height - length + 1)).long()
    row = torch.arange(height, device=device)[None, :, None]
    return mask[:, None, :] & (row >= start) & (row < start + length)


def _striped(cube, config, generator):
    """Use a positive half-normal offset per column scaled by band range."""
    if not cube.is_floating_point() or not torch.isfinite(cube).all():
        raise ValueError("Expected finite floating-point samples")
    alpha = float(config.get("stripe_intensity", -1))
    if alpha == -1:
        alpha = torch.empty((), device=cube.device).uniform_(
            0.01, 0.30, generator=generator
        )
    elif not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Use a nonnegative intensity or -1 for random intensity")
    mask = _mask(cube.shape, config, generator, cube.device)
    span = cube.amax((1, 2), keepdim=True) - cube.amin((1, 2), keepdim=True)
    offsets = torch.randn(
        cube.shape[0],
        1,
        cube.shape[2],
        dtype=cube.dtype,
        device=cube.device,
        generator=generator,
    ).abs()
    result = cube + mask * (offsets * alpha * span)
    if not torch.isfinite(result).all():
        raise ValueError("Stripe augmentation overflowed")
    return result


def add_stripes(datacube, configs=None, *, layout=None, seed=None, generator=None):
    """Return a new striped sample in the caller's layout.

    NumPy defaults to HWD. Torch defaults to 1DHW. Specify DHW for a spectral-first
    array without a channel. Seeds control stripes only.

    """
    config = dict(configs or {})
    numpy_input = isinstance(datacube, np.ndarray)
    if numpy_input:
        if datacube.dtype.kind not in "iuf":
            raise ValueError("Expected real samples")
        dtype = datacube.dtype if datacube.dtype.kind == "f" else np.float32
        cube = torch.from_numpy(datacube.astype(dtype, copy=True))
    elif isinstance(datacube, torch.Tensor):
        cube = datacube
    else:
        raise TypeError("Expected a NumPy array or Torch tensor")
    layout = layout or ("HWD" if numpy_input else "1DHW")
    if layout == "1DHW" and cube.ndim == 4 and cube.shape[0] == 1:
        cube = cube[0]
    elif layout == "HWD" and cube.ndim == 3:
        cube = cube.permute(2, 0, 1)
    elif layout != "DHW" or cube.ndim != 3:
        raise ValueError(f"Invalid {layout} shape {tuple(cube.shape)}")
    if min(cube.shape) == 0:
        raise ValueError("Empty axes are unsupported")
    if seed is not None:
        if generator is not None:
            raise ValueError("Specify seed or generator, not both")
        generator = torch.Generator(device=cube.device).manual_seed(int(seed))
    result = _striped(cube, config, generator)
    if layout == "1DHW":
        result = result.unsqueeze(0)
    elif layout == "HWD":
        result = result.permute(1, 2, 0)

    if config.get("gaussian_noise") or config.get("snp_noise"):
        if not numpy_input or layout != "HWD":
            raise ValueError("Legacy mixed noise requires raw NumPy HWD input")
        return _legacy_noise(result.numpy(), config)
    return result.numpy() if numpy_input else result


def _legacy_noise(cube, config):
    """Keep the original opt-in NumPy mixed preset separate from D2.2."""
    if config.get("gaussian_noise"):
        cube = _add_gaussian_noise(cube, config.get("bit", 16))
    if config.get("snp_noise"):
        cube = _add_snp_noise(cube, config.get("salt", -1), config.get("pepper", -1))
    return cube


def _add_snp_noise(cube, salt_prob, pepper_prob):
    """Adds salt and pepper noise to hypercube."""
    if salt_prob < 0:
        salt_prob = np.random.uniform(0, 0.1, 1)
    if pepper_prob < 0:
        pepper_prob = np.random.uniform(0, 0.1, 1)
    # Salt noise
    salt_mask = np.random.rand(*cube.shape) < salt_prob
    for i in range(cube.shape[2]):
        cube[salt_mask] = 1.0 * np.max(cube[:, :, i])

    # Pepper noise
    pepper_mask = np.random.rand(*cube.shape) < pepper_prob
    cube[pepper_mask] = 0.0

    return cube


def _add_gaussian_noise(cube, bit, mean_percent=0.05, std_percent=0.1):
    """Adds gaussian 'static' noise to hypercube."""
    # scales noise by maximum values in each spectrum
    maximums = np.amax(cube, axis=(0, 1))
    gauss = np.random.normal(mean_percent, std_percent, cube.shape)
    for i in range(cube.shape[2]):
        gauss[:, :, i] *= maximums[i]
    noisy_image = cube + gauss
    return np.clip(noisy_image, 0, 2**bit)
