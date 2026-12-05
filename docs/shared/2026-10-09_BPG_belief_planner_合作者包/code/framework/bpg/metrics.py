"""Scoring rules for a belief over ``r`` on the grid."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .seller_model import GRID

CELL = GRID[1] - GRID[0]


def crps(pmf: np.ndarray, truth: float, grid: np.ndarray = GRID) -> float:
    """Continuous ranked probability score; lower is better, in units of ``B``."""
    cdf = np.cumsum(pmf)
    step = (grid >= truth).astype(float)
    return float(((cdf - step) ** 2).sum() * CELL)


def log_score(pmf: np.ndarray, truth: float, grid: np.ndarray = GRID) -> float:
    """Negative log density at the truth (nats); lower is better."""
    k = int(np.clip(np.round((truth - grid[0]) / CELL), 0, len(grid) - 1))
    return float(-np.log(max(pmf[k] / CELL, 1e-12)))


def quantile(pmf: np.ndarray, q: float, grid: np.ndarray = GRID) -> float:
    return float(np.interp(q, np.cumsum(pmf), grid))


def score_belief(pmf: np.ndarray, truth: float, grid: np.ndarray = GRID) -> Dict[str, float]:
    pmf = np.asarray(pmf, dtype=float)
    pmf = pmf / pmf.sum()
    q10, q50, q90 = (quantile(pmf, q, grid) for q in (0.1, 0.5, 0.9))
    return {
        "abs_err": abs(q50 - truth),
        "crps": crps(pmf, truth, grid),
        "log_score": log_score(pmf, truth, grid),
        "cover80": float(q10 <= truth <= q90),
        "width80": q90 - q10,
    }


def brier(p: Sequence[float], y: Sequence[float]) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(((p - y) ** 2).mean())


def ece(p: Sequence[float], y: Sequence[float], bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)
