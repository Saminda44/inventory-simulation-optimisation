"""Replay a monthly ordering policy across sampled futures, vectorised over parts and paths.

Each month, for every part and path at once:

1. **receive** what arrives this month (open purchase orders, then the simulation's own),
2. **serve** demand from stock; what cannot be served is lost (dealers buy elsewhere),
3. **review**: project stock forward to when a new order would land, and order the gap
   between the order-up-to level and that projection:

       projected = on hand + orders due before landing - forecast demand until landing
       order     = max(0, forecast x review period + buffer - projected)

   The planner projects with *nominal* arrival dates; the simulated shipment may still
   be late (``Futures.delay``), as in reality.

The forecast is re-scaled every month, as a planner would: the latest 6 months of demand
across all parts, divided by what the forecast expected for them. Pooling across parts
tracks the shared market level without chasing one part's noise.

Orders are rounded up to the pack size and lifted to the minimum order quantity.
The first ``warmup`` months are excluded from the measures, so results do not depend on
the stock the simulation happened to start with.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from invopt.data import Parts
from invopt.scenarios import Futures


@dataclass(frozen=True)
class Rules:
    lead_time: int = 4
    review: int = 1
    moq: float = 1.0
    pack: float = 1.0
    warmup: int = 5
    reforecast_months: int = 6  # 0 = keep the initial forecast all horizon


@dataclass
class Outcome:
    demand: np.ndarray  # (P,) total demand per part, averaged over paths
    served: np.ndarray  # (P,)
    stock_units: np.ndarray  # (P,) average end-of-month stock
    orders: np.ndarray  # (P,) average number of orders placed

    def fill(self, mask: np.ndarray | None = None) -> float:
        m = np.ones_like(self.demand, bool) if mask is None else mask
        return float(self.served[m].sum() / max(self.demand[m].sum(), 1e-9))

    def stock_value(self, price: np.ndarray, mask: np.ndarray | None = None) -> float:
        m = np.ones_like(self.demand, bool) if mask is None else mask
        return float((self.stock_units * price)[m].sum())


def simulate(
    parts: Parts, futures: Futures, forecast: np.ndarray, buffer: np.ndarray, rules: Rules
) -> Outcome:
    n, n_paths, months = futures.demand.shape
    lt, r = rules.lead_time, rules.review
    horizon = months + lt + 3
    arrivals = np.zeros((n, n_paths, horizon))  # actual arrivals
    nominal = np.zeros((n, n_paths, horizon))  # what the planner expects
    for k in range(min(lt, parts.on_order.shape[1])):
        arrivals[:, :, k] += parts.on_order[:, k : k + 1]
        nominal[:, :, k] += parts.on_order[:, k : k + 1]
    stock = np.repeat(parts.on_hand[:, None], n_paths, axis=1).astype(float)
    base_f = forecast[:, None]
    buf = buffer[:, None]
    recent = np.repeat(
        np.repeat(forecast[:, None], n_paths, axis=1)[:, :, None],
        rules.reforecast_months or 1,
        axis=2,
    )

    demand_sum = np.zeros((n, n_paths))
    served_sum = np.zeros((n, n_paths))
    stock_sum = np.zeros((n, n_paths))
    order_count = np.zeros((n, n_paths))
    path_idx = np.arange(n_paths)

    for t in range(months):
        stock += arrivals[:, :, t]
        d = futures.demand[:, :, t]
        served = np.minimum(stock, d)
        stock -= served
        if rules.reforecast_months:
            recent = np.concatenate([recent[:, :, 1:], d[:, :, None]], axis=2)
            level = recent.sum(axis=(0, 2)) / max(
                forecast.sum() * rules.reforecast_months, 1e-9
            )  # (S,)
            f = base_f * level[None, :]
        else:
            f = np.broadcast_to(base_f, (n, n_paths))
        target = f * r + buf * (f / np.maximum(base_f, 1e-9))

        # Projection to the nominal landing month t + lt: arrivals expected in between,
        # minus forecast demand month by month, never below zero (unmet demand is lost).
        proj = stock.copy()
        for k in range(1, lt):
            proj = np.maximum(proj + nominal[:, :, t + k] - f, 0.0)
        qty = np.maximum(target - proj, 0.0)
        qty = np.where(qty > 0, np.maximum(np.ceil(qty / rules.pack) * rules.pack, rules.moq), 0.0)
        land = t + lt + futures.delay[:, t]  # (S,)
        arrivals[:, path_idx, land] += qty
        nominal[:, :, t + lt] += qty

        if t >= rules.warmup:
            demand_sum += d
            served_sum += served
            stock_sum += stock
            order_count += qty > 0

    measured = months - rules.warmup
    return Outcome(
        demand=demand_sum.mean(axis=1),
        served=served_sum.mean(axis=1),
        stock_units=stock_sum.mean(axis=1) / measured,
        orders=order_count.mean(axis=1),
    )
