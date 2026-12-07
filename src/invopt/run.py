"""Compare buffer rules on sampled futures and find the stock-versus-service frontier.

    python -m invopt.run                     # demo parts
    python -m invopt.run --data D:/gold      # real gold tables (orders + stock position)
    python -m invopt.run --data D:/gold --forecast feat_forecast.csv
                                             # plan with intermittent-demand-forecasting's forecast

Steps:
1. Fit a demand model to each part's 24-month history and check it walk-forward.
2. Sample training futures (for tuning) and separate test futures (for scoring).
3. Parts that sell in at most 5 of 24 months are ordered on demand, not stocked. For the
   stocked parts, score on the test futures: rule of thumb (2 months), the textbook
   fill-rate rule, and simulation-optimised buffers (today's service per class with the
   least stock; today's stock with the most service; the ABC fill targets).
4. Acceptance gate: a rule passes only if every ABC class meets its fill target *and*
   total stock value is no higher than today's rule. Winning on one axis is a trade-off
   to show the planner, not a pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from invopt import optimiser  # noqa: E402
from invopt.data import abc_classes, generate_parts, load_gold  # noqa: E402
from invopt.policy import FILL_TARGETS, fill_rate_buffers, on_demand, rule_of_thumb  # noqa: E402
from invopt.scenarios import calibration, fit, sample  # noqa: E402
from invopt.simulator import Rules, simulate  # noqa: E402


def score(name, out, price, classes, buffers, forecast) -> dict:
    row = {
        "rule": name,
        "stock_value": round(out.stock_value(price)),
        "fill_all": round(out.fill(), 4),
    }
    for c, target in FILL_TARGETS.items():
        m = classes == c
        row[f"fill_{c}"] = round(out.fill(m), 4)
        row[f"target_{c}"] = target
    row["buffer_months_median"] = round(float(np.median(buffers / np.maximum(forecast, 1e-9))), 2)
    row["orders_per_part"] = round(float(out.orders.mean()), 2)
    return row


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="folder with gold tables (real mode)")
    parser.add_argument("--as-of", help="planning month YYYY-MM (real mode)")
    parser.add_argument("--parts", type=int, default=400)
    parser.add_argument("--paths", type=int, default=200)
    parser.add_argument("--months", type=int, default=24)
    parser.add_argument(
        "--forecast", type=Path, help="feat_forecast.csv from intermittent-demand-forecasting"
    )
    args = parser.parse_args(argv)

    rules = Rules()
    if args.data:
        parts, load_report = load_gold(args.data, args.as_of, rules.lead_time)
        out_dir = Path("real_results")
    else:
        parts, load_report = generate_parts(args.parts, rules.lead_time), {"mode": "demo"}
        out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    classes_all = abc_classes(parts)
    od = on_demand(parts.history)
    od_report = {
        "parts_on_demand": int(od.sum()),
        "share_of_parts": round(float(od.mean()), 3),
        "share_of_demand_units": round(
            float(parts.history[od].sum() / max(parts.history.sum(), 1e-9)), 3
        ),
        "share_of_demand_value": round(
            float(
                (parts.history[od].sum(axis=1) * parts.price[od]).sum()
                / max((parts.history.sum(axis=1) * parts.price).sum(), 1e-9)
            ),
            3,
        ),
    }
    print("On demand (not stocked):", od_report)
    parts, classes = parts.subset(~od), classes_all[~od]
    model = fit(parts.history)
    forecast = model.mean
    if args.forecast:
        feat = pd.read_csv(args.forecast).groupby("part")["forecast"].mean()
        external = feat.reindex(parts.ids).to_numpy()
        found = ~np.isnan(external)
        forecast = np.where(found, external, forecast)
        load_report["external_forecast_parts"] = int(found.sum())
    sigma = parts.history.std(axis=1, ddof=1)
    calib = calibration(parts)
    print("Loaded:", load_report, "\nCalibration:", calib)

    train = sample(model, args.paths, args.months, seed=1)
    test = sample(model, args.paths, args.months, seed=2)

    # Rules scored on the test futures (common random numbers: same futures for all).
    thumb = rule_of_thumb(forecast)
    textbook = fill_rate_buffers(forecast, sigma, classes, rules.lead_time, rules.review)
    grid_train = optimiser.evaluate_levels(parts, train, forecast, rules)
    grid_test = optimiser.evaluate_levels(parts, test, forecast, rules)
    lam, lam_report = optimiser.class_prices(grid_train, classes)
    idx = optimiser.choose(grid_train, lam)
    optimised = forecast * optimiser.LEVELS[idx]

    # Today's rule on the *training* futures sets the bar the optimiser has to match.
    thumb_train = simulate(parts, train, forecast, thumb, rules)
    today_by_class = {
        c: thumb_train.fill(classes == c) for c in FILL_TARGETS if (classes == c).any()
    }
    lam_today, lam_today_report = optimiser.class_prices(grid_train, classes, today_by_class)
    same_service = forecast * optimiser.LEVELS[optimiser.choose(grid_train, lam_today)]
    same_stock = (
        forecast
        * optimiser.LEVELS[optimiser.match_stock(grid_train, thumb_train.stock_value(parts.price))]
    )

    rows = []
    for name, buf in (
        ("Rule of thumb: 2 months", thumb),
        ("Fill-rate rule (normal)", textbook),
        ("Optimised: today's service in every class, least stock", same_service),
        ("Optimised: today's stock, most service", same_stock),
        ("Optimised: ABC fill targets", optimised),
    ):
        rows.append(
            score(
                name,
                simulate(parts, test, forecast, buf, rules),
                parts.price,
                classes,
                buf,
                forecast,
            )
        )
    table = pd.DataFrame(rows)
    base_value = table.loc[0, "stock_value"]
    table["stock_vs_thumb"] = (table["stock_value"] / base_value - 1).round(4)
    table["meets_all_targets"] = [
        all(r[f"fill_{c}"] >= t for c, t in FILL_TARGETS.items()) for r in rows
    ]
    table["passes_gate"] = table["meets_all_targets"] & (table["stock_value"] <= base_value)
    # Weaker test: no less service in any class (within half a point, the test-futures
    # noise) and no more stock than today, on the unseen futures.
    base = table.loc[0]
    table["dominates_today"] = [
        all(r[f"fill_{c}"] >= base[f"fill_{c}"] - 0.005 for c in FILL_TARGETS)
        and r["stock_value"] <= base_value * 1.005
        for r in rows
    ]

    # Frontier on the test futures: each part's outcome depends only on its own level.
    pts = []
    for lam_value, choice in optimiser.frontier(grid_train):
        r = np.arange(parts.n)
        pts.append(
            {
                "lambda": lam_value,
                "stock_value": grid_test.value[r, choice].sum(),
                "fill": grid_test.served[r, choice].sum() / grid_test.demand.sum(),
            }
        )
    front = pd.DataFrame(pts).drop_duplicates(["stock_value", "fill"])

    buffers = pd.DataFrame(
        {
            "part": parts.ids,
            "abc": classes,
            "forecast_per_month": forecast.round(2),
            "price": parts.price,
            "buffer_thumb": thumb.round(2),
            "buffer_fill_rate_rule": textbook.round(2),
            "buffer_same_service": same_service.round(2),
            "buffer_same_stock": same_stock.round(2),
            "buffer_abc_targets": optimised.round(2),
        }
    )
    table.to_csv(out_dir / "comparison.csv", index=False)
    write_features(parts, classes, forecast, same_service, rules, out_dir)
    front.to_csv(out_dir / "frontier.csv", index=False)
    buffers.to_csv(out_dir / "buffers.csv", index=False)
    meta = {
        "load": load_report,
        "calibration": calib,
        "on_demand": od_report,
        "stocked_parts": int(parts.n),
        "abc_counts": pd.Series(classes).value_counts().to_dict(),
        "class_prices": lam_report,
        "class_prices_today": lam_today_report,
        "paths": args.paths,
        "months": args.months,
        "rules": rules.__dict__,
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str))
    plot(front, table, out_dir / "frontier.png")
    print(table.to_string(index=False))
    print(json.dumps({"abc_targets": lam_report, "today_by_class": lam_today_report}, indent=1))
    return table


def write_features(parts, classes, forecast, buffer, rules, out_dir: Path) -> None:
    """Hand-off tables: the recommended buffer and this month's order proposal per part.

    The proposal uses the same rule as the simulator, on today's stock and open orders:
    project stock to the order's landing month, then order up to forecast + buffer."""
    # As in the simulator: receive this month's arrivals, serve this month's forecast,
    # then roll forward to the landing month (never below zero: unmet demand is lost).
    proj = np.maximum(parts.on_hand + parts.on_order[:, 0] - forecast, 0.0)
    for k in range(1, rules.lead_time):
        arriving = parts.on_order[:, k] if k < parts.on_order.shape[1] else 0.0
        proj = np.maximum(proj + arriving - forecast, 0.0)
    qty = np.maximum(forecast * rules.review + buffer - proj, 0.0)
    qty = np.where(qty > 0, np.maximum(np.ceil(qty / rules.pack) * rules.pack, rules.moq), 0.0)
    pd.DataFrame(
        {
            "part": parts.ids,
            "abc": classes,
            "forecast_per_month": forecast.round(3),
            "buffer": buffer.round(2),
        }
    ).to_csv(out_dir / "feat_buffers.csv", index=False)
    pd.DataFrame(
        {
            "part": parts.ids,
            "on_hand": parts.on_hand,
            "projected_at_landing": proj.round(2),
            "order_qty": qty,
            "order_value": (qty * parts.price).round(2),
        }
    ).to_csv(out_dir / "feat_order_proposal.csv", index=False)


def plot(front: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    f = front.sort_values("stock_value")
    ax.plot(
        f["stock_value"] / 1e6,
        100 * f["fill"],
        "-",
        color="#1F5FA8",
        lw=2,
        label="efficient frontier (test futures)",
    )
    marks = {
        "Rule of thumb: 2 months": ("s", "#9AA3AE"),
        "Fill-rate rule (normal)": ("^", "#D9822B"),
        "Optimised: today's service in every class, least stock": ("o", "#2E8B57"),
        "Optimised: today's stock, most service": ("D", "#2E8B57"),
        "Optimised: ABC fill targets": ("v", "#8E44AD"),
    }
    for _, r in table.iterrows():
        m, c = marks[r["rule"]]
        ax.plot(
            r["stock_value"] / 1e6,
            100 * r["fill_all"],
            m,
            color=c,
            ms=9,
            label=r["rule"],
            markeredgecolor="white",
        )
    ax.set_xlabel("Average stock value (millions)")
    ax.set_ylabel("Units served from stock (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
