"""Parts to plan: demand history, price, stock on hand and open purchase orders.

Demo mode generates a parts list with the character of after-sales spare parts: most
parts sell in only some months, a few expensive parts carry most of the value, and stock
and open orders are uneven. Real mode builds the same table from the gold layer of
spare-parts-ml-data-pipeline:

* ``gld_mc_spareparts_orders``: dealer order lines -> monthly demand history per part
  (returned lines excluded: they are not demand),
* ``gld_stock_position``: stock on hand (``Unrestricted``) and open purchase orders by
  arrival month (columns like ``Oct_2026``).

Every downstream step works on ``Parts``, so demo and real runs share one code path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HISTORY_MONTHS = 24
DEMAND_TYPES = {"Sale", "Credit", "Cash"}
_MONTH_COL = re.compile(r"^([A-Z][a-z]{2})_(\d{4})$")


@dataclass
class Parts:
    ids: np.ndarray  # (P,)
    history: np.ndarray  # (P, H) monthly demand, oldest first
    price: np.ndarray  # (P,)
    on_hand: np.ndarray  # (P,)
    on_order: np.ndarray  # (P, L) open purchase orders arriving in months 1..L

    @property
    def n(self) -> int:
        return len(self.ids)

    def subset(self, mask: np.ndarray) -> Parts:
        return Parts(
            self.ids[mask],
            self.history[mask],
            self.price[mask],
            self.on_hand[mask],
            self.on_order[mask],
        )


def generate_parts(n: int = 400, lead_time: int = 4, seed: int = 3) -> Parts:
    rng = np.random.default_rng(seed)
    p_occ = np.where(rng.random(n) < 0.35, rng.uniform(0.75, 1.0, n), rng.uniform(0.1, 0.7, n))
    size = np.exp(rng.normal(1.5, 1.0, n))
    cv = np.where(rng.random(n) < 0.5, rng.uniform(0.2, 0.6, n), rng.uniform(0.8, 1.5, n))
    shape = 1 / cv**2
    occurs = rng.random((n, HISTORY_MONTHS)) < p_occ[:, None]
    sizes = rng.gamma(shape[:, None], (size / shape)[:, None], (n, HISTORY_MONTHS))
    history = np.where(occurs, np.maximum(1, np.round(sizes)), 0).astype(float)
    price = np.round(np.exp(rng.normal(7.3, 1.1, n)), 2)
    mean = history.mean(axis=1)
    on_hand = np.round(mean * rng.uniform(0, 4, n))
    on_order = np.where(
        rng.random((n, lead_time)) < 0.25,
        np.round(mean[:, None] * rng.uniform(0.5, 2, (n, lead_time))),
        0,
    )
    ids = np.array([f"P{i:04d}" for i in range(n)])
    return Parts(ids, history, price, on_hand.astype(float), on_order.astype(float))


def _read(folder: Path, table: str) -> pd.DataFrame:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = folder / f"{table}{ext}"
        if path.exists():
            return reader(path)
    raise FileNotFoundError(f"no {table} file in {folder}")


def _number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


def load_gold(folder: Path, as_of: str | None = None, lead_time: int = 4) -> tuple[Parts, dict]:
    """Build ``Parts`` from gold tables. ``as_of`` (YYYY-MM) is the planning month; history
    is the 24 complete months before it. Default: the month after the last order line."""
    orders = _read(folder, "gld_mc_spareparts_orders")
    missing = [
        c
        for c in ("Material", "Order_Quantity_Item", "Net_Price", "Sales_Type", "Document_Date")
        if c not in orders
    ]
    if missing:
        raise ValueError(f"gld_mc_spareparts_orders: missing columns {missing}")
    orders = orders[orders["Sales_Type"].isin(DEMAND_TYPES)].copy()
    orders["qty"] = _number(orders["Order_Quantity_Item"])
    orders["price"] = _number(orders["Net_Price"])
    orders["month"] = pd.to_datetime(orders["Document_Date"], errors="coerce").dt.to_period("M")
    orders["Material"] = orders["Material"].astype(str).str.strip()
    orders = orders.dropna(subset=["qty", "month"])
    stock = _read(folder, "gld_stock_position")
    stock["Material"] = stock["Material"].astype(str).str.strip()
    # An old part number's history belongs to its latest number (supersession chain).
    remap = {}
    chain_cols = [c for c in stock.columns if c.endswith("_Supersede")]
    for _, r in stock.iterrows():
        latest = r.get("Latest_SS")
        if pd.notna(latest) and str(latest).strip():
            for c in chain_cols + ["Material"]:
                if pd.notna(r.get(c)) and str(r.get(c)).strip():
                    remap[str(r[c]).strip()] = str(latest).strip()
    orders["Material"] = orders["Material"].map(lambda m: remap.get(m, m))
    plan = pd.Period(as_of, "M") if as_of else orders["month"].max() + 1
    months = pd.period_range(plan - HISTORY_MONTHS, plan - 1, freq="M")
    window = orders[orders["month"].isin(months)]
    hist = (
        window.groupby(["Material", "month"])["qty"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(columns=months, fill_value=0.0)
    )
    price = window.groupby("Material")["price"].median().reindex(hist.index)

    stock = stock.drop_duplicates("Material").set_index("Material")
    on_hand = (
        _number(stock["Unrestricted"]).reindex(hist.index).fillna(0.0)
        if "Unrestricted" in stock
        else 0.0
    )
    arrivals = np.zeros((len(hist), lead_time))
    month_cols = {
        c: pd.Period(f"{m.group(1)} {m.group(2)}", "M")
        for c in stock.columns
        if (m := _MONTH_COL.match(c))
    }
    for col, period in month_cols.items():
        k = (period - plan).n  # 0 = arrives in the planning month
        if 0 <= k < lead_time:
            arrivals[:, k] += _number(stock[col]).reindex(hist.index).fillna(0.0).to_numpy()

    keep = (hist.to_numpy().sum(axis=1) > 0) & price.notna().to_numpy()
    parts = Parts(
        hist.index.to_numpy()[keep],
        hist.to_numpy()[keep],
        price.to_numpy()[keep],
        np.asarray(on_hand)[keep] if np.ndim(on_hand) else np.zeros(keep.sum()),
        arrivals[keep],
    )
    report = {
        "planning_month": str(plan),
        "history": f"{months[0]} to {months[-1]}",
        "parts_with_demand": int(keep.sum()),
        "parts_dropped_no_price": int((~price.notna()).sum()),
        "part_numbers_renumbered": len([k for k, v in remap.items() if k != v]),
        "open_order_months_used": sorted(
            str(p) for p in month_cols.values() if 0 <= (p - plan).n < lead_time
        ),
    }
    return parts, report


def abc_classes(parts: Parts) -> np.ndarray:
    """A = parts making up the first 80% of annual demand value, B = next 15%, C = rest."""
    value = parts.history[:, -12:].sum(axis=1) * parts.price
    order = np.argsort(-value, kind="stable")
    before = (np.cumsum(value[order]) - value[order]) / max(value.sum(), 1e-9)
    cls = np.empty(parts.n, dtype="<U1")
    cls[order] = np.where(before < 0.80, "A", np.where(before < 0.95, "B", "C"))
    return cls
