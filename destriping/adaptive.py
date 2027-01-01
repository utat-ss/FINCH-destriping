"""Observation-only patch restoration and training-scene calibration."""

# stdlib
import math
from dataclasses import dataclass

# external
import numpy as np
import torch

from .supervised import SPLITS
from .train_supervised import column_bias

FEATURES = ("column", "tail", "anisotropy", "spectral", "network")


def _rms(value):
    return value.square().mean().sqrt()


def feature(name, observed, column, prediction=None):
    """Compute one scalar on a single observed B1DHW patch."""
    y = observed.float()
    deviations = y - column.float()
    if name == "column":
        return _rms(deviations)
    if name == "tail":
        return torch.quantile(deviations.mean(-2), 0.95)
    if name == "anisotropy":
        dx = _rms(y.diff(dim=-1))
        dy = _rms(y.diff(dim=-2))
        return (dx - dy) / (dx + dy + 1e-7)
    if name == "spectral":
        return _rms(deviations.diff(dim=2))
    if name == "network" and prediction is not None:
        return _rms(y - prediction.float())
    raise ValueError("Unknown feature or missing network prediction")


@dataclass(frozen=True)
class Rule:
    """Use a step at equal endpoints or a bounded linear ramp."""

    name: str
    low: float
    high: float

    def __post_init__(self):
        if (
            self.name not in FEATURES
            or not math.isfinite(self.high - self.low)
            or self.low > self.high
        ):
            raise ValueError("Invalid rule")

    def weight(self, score):
        """Return the network fraction."""
        if not math.isfinite(score):
            raise ValueError("Nonfinite score")
        if self.low == self.high:
            return float(score > self.low)
        return min(1.0, max(0.0, (score - self.low) / (self.high - self.low)))


def blend(column, prediction, alpha):
    """Interpolate two aligned tensors with a scalar convex weight."""
    if (
        not 0 <= alpha <= 1
        or column.shape != prediction.shape
        or column.dtype != prediction.dtype
    ):
        raise ValueError("Invalid interpolation")
    if alpha == 0:
        return column
    if alpha == 1:
        return prediction
    return torch.lerp(column, prediction, alpha)


@torch.no_grad()
def restore(observed, predict, rule):
    """Return a restored patch and network weight, skipping unused inference."""
    if (
        observed.shape != (1, 1, 32, 32, 32)
        or not observed.is_floating_point()
        or not torch.isfinite(observed).all()
    ):
        raise ValueError("Expected a finite floating point 32-cubed patch")
    column = column_bias(observed)
    prediction = predict(observed) if rule.name == "network" else None
    alpha = rule.weight(feature(rule.name, observed, column, prediction).item())
    result = column
    if alpha:
        if prediction is None:
            prediction = predict(observed)
        result = blend(column, prediction, alpha)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite restoration")
    return result, alpha


def errors(rows, rule):
    """Compute patch RMSE from calibration residual inner products."""
    alpha = np.array([rule.weight(row[rule.name]) for row in rows])
    base, cross, delta = np.array(
        [[row[k] for row in rows] for k in ("base", "cross", "delta")]
    )
    return np.sqrt(np.maximum(0, base + 2 * alpha * cross + alpha**2 * delta))


def fit(rows, name, continuous):
    """Minimize mean calibration patch RMSE on a fixed quantile grid."""
    if not rows or any(r["scene"] not in SPLITS["train"] for r in rows):
        raise ValueError("Training scenes only")
    scores = np.array([r[name] for r in rows])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite calibration feature")
    grid = np.unique(np.quantile(scores, np.linspace(0, 1, 21)))
    if continuous and len(grid) > 1:
        candidates = [
            Rule(name, float(a), float(b)) for a in grid for b in grid if a < b
        ]
    else:
        candidates = [Rule(name, float(v), float(v)) for v in grid]
    return min(candidates, key=lambda rule: errors(rows, rule).mean())
