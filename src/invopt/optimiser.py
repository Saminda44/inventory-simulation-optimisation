"""Choose each part's buffer by simulation: the least stock that reaches the fill targets.

Sample average approximation:

1. Every candidate buffer level (0 to 6 months of forecast) is simulated for every part
   on the *training* futures, giving average stock value V[p, k] and units served U[p, k].
2. For a price lambda per unit served, each part independently takes the level that
   minimises ``V[p, k] - lambda * U[p, k]``. Parts are coupled only through the class
   target, so this Lagrangian split is exact for the relaxed problem and fast.
3. One lambda for all parts traces the **efficient frontier** (least stock for each fill
   level). One lambda per ABC class, found by bisection, gives the least stock meeting
   that class's target; a class that cannot reach it within the cap gets maximum fill.
4. The chosen buffers are then replayed on separate *test* futures, next to the other
   rules, so the optimiser is never scored on the futures it was tuned on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from invopt.data import Parts
from invopt.policy import FILL_TARGETS
from invopt.scenarios import Futures
from invopt.simulator import Rules, simulate

LEVELS = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])  # months of forecast


@dataclass
class Grid:
    value: np.ndarray  # (P, K) average stock value
    served: np.ndarray  # (P, K) units served
    demand: np.ndarray  # (P,)


def evaluate_levels(parts: Parts, futures: Futures, forecast: np.ndarray, rules: Rules) -> Grid:
    values, served, demand = [], [], None
    for level in LEVELS:
        out = simulate(parts, futures, forecast, forecast * level, rules)
        values.append(out.stock_units * parts.price)
        served.append(out.served)
        demand = out.demand
    return Grid(np.stack(values, axis=1), np.stack(served, axis=1), demand)


def choose(grid: Grid, lam: float | np.ndarray) -> np.ndarray:
    """Index of the chosen level per part for unit-served price(s) ``lam``."""
    lam = np.broadcast_to(np.asarray(lam, float), grid.demand.shape)
    return np.argmin(grid.value - lam[:, None] * grid.served, axis=1)


def _fill(grid: Grid, idx: np.ndarray, mask: np.ndarray) -> float:
    rows = np.flatnonzero(mask)
    return float(grid.served[rows, idx[rows]].sum() / max(grid.demand[rows].sum(), 1e-9))


def class_prices(
    grid: Grid, classes: np.ndarray, targets: dict[str, float] | None = None
) -> tuple[np.ndarray, dict]:
    """Per-class lambda by bisection on log scale; returns lambda per part and a report.

    ``targets`` defaults to the ABC fill targets; pass today's fill per class to find the
    least stock that keeps every class's service where it is now."""
    lam = np.zeros(len(classes))
    report = {}
    for c, target in (targets or FILL_TARGETS).items():
        mask = classes == c
        if not mask.any():
            continue
        lo, hi = 1e-3, 1e9
        if _fill(grid, choose(grid, hi), mask) < target:
            lam[mask], report[c] = (
                hi,
                f"target {target:.1%} not reachable within the 6-month cap: maximum fill",
            )
            continue
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            if _fill(grid, choose(grid, mid), mask) >= target:
                hi = mid
            else:
                lo = mid
        lam[mask], report[c] = hi, f"target {target:.1%}: lambda {hi:,.1f} per unit served"
    return lam, report


def _totals(grid: Grid, idx: np.ndarray) -> tuple[float, float]:
    r = np.arange(len(idx))
    return float(grid.value[r, idx].sum()), float(
        grid.served[r, idx].sum() / max(grid.demand.sum(), 1e-9)
    )


def match_service(grid: Grid, fill: float) -> np.ndarray:
    """Least stock reaching at least ``fill`` overall (one lambda, bisection on log scale)."""
    lo, hi = 1e-3, 1e9
    if _totals(grid, choose(grid, hi))[1] < fill:
        return choose(grid, hi)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if _totals(grid, choose(grid, mid))[1] >= fill:
            hi = mid
        else:
            lo = mid
    return choose(grid, hi)


def match_stock(grid: Grid, budget: float) -> np.ndarray:
    """Most service with stock value no higher than ``budget``."""
    lo, hi = 1e-3, 1e9
    if _totals(grid, choose(grid, lo))[0] > budget:
        return choose(grid, lo)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if _totals(grid, choose(grid, mid))[0] <= budget:
            lo = mid
        else:
            hi = mid
    return choose(grid, lo)


def frontier(grid: Grid, n_points: int = 25) -> list[tuple[float, np.ndarray]]:
    """(lambda, chosen level per part) along the efficient frontier."""
    return [(float(lam), choose(grid, lam)) for lam in np.geomspace(1, 1e6, n_points)]
