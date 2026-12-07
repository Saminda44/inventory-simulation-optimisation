"""Sampled futures of everything an order is exposed to: demand and shipment delays.

For part p, month t and future (path) s:

    D[p, t, s] = occurs[p, t, s] * size[p, t, s] * G[t, s]

* occurs: Bernoulli with the part's demand probability, estimated from its history
  (Laplace-smoothed, so a part seen once is not treated as certain or impossible),
* size: gamma with the part's mean non-zero size and coefficient of variation; parts with
  fewer than 3 demand months borrow the median variability of all parts,
* parameter uncertainty: each path draws its own demand probability from the Beta
  posterior and its own size level, so a part seen 3 times in 24 months gets a wide
  range of futures rather than a falsely precise one,
* G: a market shock shared by every part, a mean-one log random walk. When the whole
  market steps up, every part steps up together; ignoring that makes stock look safer
  than it is, because part-level noise averages out but a common shock does not.

Shipment delays are drawn per month and path and shared by all parts (one container,
one ship): 0 extra months normally, 1 with probability ``p_delay``.

``calibration`` checks the generator walk-forward: fit on the first half of history,
sample the second half, and count how often the real total lands inside the 80% band.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from invopt.data import Parts


@dataclass(frozen=True)
class DemandModel:
    p: np.ndarray  # (P,) probability of demand in a month
    size: np.ndarray  # (P,) mean non-zero monthly quantity
    cv: np.ndarray  # (P,) coefficient of variation of non-zero quantities
    n_months: int = 24  # history length the parameters were estimated from
    n_demand: np.ndarray | None = None  # (P,) months with demand in that history

    @property
    def mean(self) -> np.ndarray:
        return self.p * self.size


def fit(history: np.ndarray) -> DemandModel:
    nonzero = history > 0
    n_nz = nonzero.sum(axis=1)
    p = (n_nz + 1) / (history.shape[1] + 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.where(n_nz > 0, (history * nonzero).sum(axis=1) / np.maximum(n_nz, 1), 1.0)
        sq = ((history - size[:, None]) ** 2 * nonzero).sum(axis=1)
        cv = np.sqrt(sq / np.maximum(n_nz - 1, 1)) / size
    pooled = float(np.median(cv[n_nz >= 3])) if (n_nz >= 3).any() else 0.8
    cv = np.where(n_nz >= 3, np.clip(cv, 0.1, 3.0), pooled)
    return DemandModel(p, np.maximum(size, 1.0), cv, history.shape[1], n_nz)


@dataclass(frozen=True)
class Futures:
    demand: np.ndarray  # (P, S, T)
    delay: np.ndarray  # (S, T) extra months of shipment delay for an order placed in month t


def sample(
    model: DemandModel,
    n_paths: int,
    months: int,
    seed: int,
    shock_sigma: float = 0.05,
    p_delay: float = 0.2,
) -> Futures:
    rng = np.random.default_rng(seed)
    n = len(model.p)
    steps = rng.normal(-0.5 * shock_sigma**2, shock_sigma, (n_paths, months))
    shock = np.exp(np.cumsum(steps, axis=1))  # (S, T), mean one
    if model.n_demand is not None:
        k = model.n_demand[:, None]
        p_path = rng.beta(k + 1, model.n_months - k + 1, (n, n_paths))
        se = model.cv[:, None] / np.sqrt(np.maximum(k, 1))  # standard error of the size level
        size_path = model.size[:, None] * np.exp(rng.normal(-0.5 * se**2, se, (n, n_paths)))
    else:
        p_path = np.repeat(model.p[:, None], n_paths, axis=1)
        size_path = np.repeat(model.size[:, None], n_paths, axis=1)
    occurs = rng.random((n, n_paths, months)) < p_path[:, :, None]
    shape = (1 / model.cv**2)[:, None, None]
    sizes = rng.gamma(shape, size_path[:, :, None] / shape, (n, n_paths, months))
    demand = np.where(occurs, np.maximum(1.0, np.round(sizes * shock[None])), 0.0)
    delay = (rng.random((n_paths, months)) < p_delay).astype(int)
    return Futures(demand, delay)


def calibration(parts: Parts, n_paths: int = 300, seed: int = 99) -> dict[str, float]:
    """Walk-forward coverage of the 80% band for each part's total over the held-out months."""
    half = parts.history.shape[1] // 2
    model = fit(parts.history[:, :half])
    fut = sample(model, n_paths, parts.history.shape[1] - half, seed)
    totals = fut.demand.sum(axis=2)  # (P, S)
    lo, hi = np.percentile(totals, 10, axis=1), np.percentile(totals, 90, axis=1)
    actual = parts.history[:, half:].sum(axis=1)
    inside = (actual >= lo) & (actual <= hi)
    return {
        "parts": int(parts.n),
        "coverage_80pct_band": round(float(inside.mean()), 3),
        "below_band": round(float((actual < lo).mean()), 3),
        "above_band": round(float((actual > hi).mean()), 3),
    }
