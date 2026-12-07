"""Which parts to stock, and buffer rules: today's rule of thumb and the fill-rate rule.

* **On demand:** a part with demand in at most ``ON_DEMAND_MAX_MONTHS`` of the last 24
  months is not stocked; a dealer order is bought in as a special order. Fill targets
  apply to stocked parts. (Holding stock for a part that sells three times in two years
  is rarely worth it, and no sensible buffer makes its service reliable.)
* **Rule of thumb (incumbent):** two months of average demand as buffer for every
  stocked part, i.e. "keep about three months of stock".
* **Fill-rate rule:** per ABC class target (A 98%, B 95%, C 90% of units served), the
  safety factor z solves

      sigma_P * G(z) = (1 - fill target) * demand per review period

  where sigma_P is the demand standard deviation over the protection interval (lead time
  plus review period) and G is the standard normal loss function (expected shortage of a
  unit normal above z). Buffer = z * sigma_P, capped at 6 months of demand.

The normal approximation is reasonable for parts that sell most months and poor for
parts that sell rarely, which is exactly what the simulation-optimiser in
``optimiser.py`` is there to correct.
"""

from __future__ import annotations

import math

import numpy as np

FILL_TARGETS = {"A": 0.98, "B": 0.95, "C": 0.90}
ON_DEMAND_MAX_MONTHS = 5
BUFFER_CAP_MONTHS = 6.0


def normal_loss(z: float) -> float:
    """G(z) = phi(z) - z * (1 - Phi(z)): expected shortfall of a standard normal above z."""
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return pdf - z * (1 - cdf)


def z_for_fill(allowed_shortage: float, sigma: float) -> float:
    """Smallest z with sigma * G(z) <= allowed shortage (bisection; G is decreasing)."""
    if sigma <= 0:
        return 0.0
    target = allowed_shortage / sigma
    lo, hi = -4.0, 6.0
    if normal_loss(lo) <= target:
        return lo
    for _ in range(60):
        mid = (lo + hi) / 2
        if normal_loss(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def on_demand(history: np.ndarray) -> np.ndarray:
    """True for parts ordered for the dealer instead of stocked."""
    return (history > 0).sum(axis=1) <= ON_DEMAND_MAX_MONTHS


def rule_of_thumb(forecast: np.ndarray, months: float = 2.0) -> np.ndarray:
    return forecast * months


def fill_rate_buffers(
    forecast: np.ndarray, sigma_month: np.ndarray, classes: np.ndarray, lead_time: int, review: int
) -> np.ndarray:
    sigma_p = sigma_month * math.sqrt(lead_time + review)
    out = np.zeros_like(forecast)
    for i, (f, s, c) in enumerate(zip(forecast, sigma_p, classes, strict=True)):
        allowed = (1 - FILL_TARGETS[c]) * f * review
        out[i] = max(0.0, z_for_fill(allowed, s) * s)
    return np.minimum(out, BUFFER_CAP_MONTHS * forecast)
