import math

import numpy as np
import pandas as pd
import pytest

from invopt import optimiser
from invopt.data import Parts, abc_classes, generate_parts, load_gold
from invopt.policy import fill_rate_buffers, normal_loss, on_demand, z_for_fill
from invopt.scenarios import Futures, calibration, fit, sample
from invopt.simulator import Rules, simulate


def one_part(on_hand=0.0, on_order=None, price=1.0):
    oo = np.zeros((1, 4)) if on_order is None else np.asarray(on_order, float)[None, :]
    return Parts(
        np.array(["x"]), np.full((1, 24), 10.0), np.array([price]), np.array([on_hand]), oo
    )


# ---------------------------------------------------------------- policy maths
def test_normal_loss_known_values():
    assert normal_loss(0.0) == pytest.approx(1 / math.sqrt(2 * math.pi), rel=1e-9)
    assert normal_loss(2.0) == pytest.approx(0.008491, abs=1e-5)
    assert normal_loss(-3.0) == pytest.approx(3.0, abs=1e-2)  # almost all of the mean shifted


def test_z_meets_the_allowed_shortage():
    z = z_for_fill(allowed_shortage=0.5, sigma=10.0)
    assert 10 * normal_loss(z) <= 0.5 + 1e-9
    assert 10 * normal_loss(z - 0.01) > 0.5


def test_fill_rate_buffers_rise_with_target_and_respect_cap():
    f = np.array([10.0, 10.0, 10.0])
    sigma = np.array([5.0, 5.0, 50.0])
    b = fill_rate_buffers(f, sigma, np.array(["C", "A", "A"]), lead_time=4, review=1)
    assert b[1] > b[0]  # A target needs more than C
    assert b[2] == pytest.approx(60.0)  # capped at 6 months


def test_on_demand_selects_rare_parts():
    h = np.zeros((2, 24))
    h[0, :5] = 3  # 5 demand months -> on demand
    h[1, :6] = 3  # 6 -> stocked
    assert on_demand(h).tolist() == [True, False]


# ---------------------------------------------------------------- scenarios
def test_fit_recovers_parameters_on_long_history():
    rng = np.random.default_rng(0)
    h = np.where(rng.random((1, 2000)) < 0.4, rng.gamma(4, 5, (1, 2000)), 0).round()
    m = fit(h)
    assert m.p[0] == pytest.approx(0.4, abs=0.03)
    assert m.size[0] == pytest.approx(20, rel=0.08)


def test_sample_is_reproducible_and_non_negative():
    m = fit(generate_parts(20).history)
    a, b = sample(m, 10, 6, seed=5), sample(m, 10, 6, seed=5)
    np.testing.assert_array_equal(a.demand, b.demand)
    assert (a.demand >= 0).all() and set(np.unique(a.delay)) <= {0, 1}


def test_calibration_reports_coverage():
    c = calibration(generate_parts(100), n_paths=100)
    assert 0 <= c["coverage_80pct_band"] <= 1
    assert c["coverage_80pct_band"] + c["below_band"] + c["above_band"] == pytest.approx(
        1, abs=1e-9
    )


# ---------------------------------------------------------------- simulator
def futures(demand_row, delay=0, paths=2):
    d = np.tile(np.asarray(demand_row, float), (1, paths, 1))
    return Futures(d, np.full((paths, d.shape[2]), delay, int))


def test_mass_balance_and_lost_sales():
    parts = one_part(on_hand=5)
    fut = futures([10] * 12)
    out = simulate(
        parts, fut, np.array([10.0]), np.array([0.0]), Rules(warmup=0, reforecast_months=0)
    )
    assert out.served[0] <= out.demand[0]
    assert out.demand[0] == 120
    assert (out.stock_units >= 0).all()


def test_open_orders_arrive_on_schedule():
    parts = one_part(on_hand=0, on_order=[0, 0, 30, 0])
    fut = futures([10] * 6)
    out = simulate(
        parts, fut, np.array([0.0]), np.array([0.0]), Rules(warmup=0, reforecast_months=0)
    )
    # Nothing to sell in months 0-1, then 30 arrive in month 2 and cover months 2-4.
    assert out.served[0] == 30


def test_a_late_shipment_lands_one_month_later():
    # Order placed in month 0 lands in month 4 on time, month 5 when the ship is late.
    parts = one_part(on_hand=0)
    rules = Rules(warmup=0, reforecast_months=0)
    on_time = simulate(parts, futures([10] * 6, 0), np.array([10.0]), np.array([0.0]), rules)
    late = simulate(parts, futures([10] * 6, 1), np.array([10.0]), np.array([0.0]), rules)
    assert on_time.served[0] == 20  # months 4 and 5
    assert late.served[0] == 10  # month 5 only


def test_more_buffer_never_serves_less():
    parts = generate_parts(30)
    m = fit(parts.history)
    fut = sample(m, 30, 18, seed=1)
    fills = [simulate(parts, fut, m.mean, m.mean * k, Rules()).fill() for k in (0, 1, 3)]
    assert fills[0] <= fills[1] <= fills[2]


# ---------------------------------------------------------------- optimiser
@pytest.fixture(scope="module")
def grid_setup():
    parts = generate_parts(60)
    m = fit(parts.history)
    grid = optimiser.evaluate_levels(parts, sample(m, 40, 18, seed=1), m.mean, Rules())
    return parts, grid


def test_frontier_is_monotone(grid_setup):
    _, grid = grid_setup
    pts = [optimiser._totals(grid, idx) for _, idx in optimiser.frontier(grid)]
    values, fills = zip(*pts, strict=True)
    assert all(b >= a - 1e-6 for a, b in zip(fills, fills[1:], strict=False))
    assert all(b >= a - 1e-6 for a, b in zip(values, values[1:], strict=False))


def test_class_prices_reach_reachable_targets(grid_setup):
    parts, grid = grid_setup
    classes = abc_classes(parts)
    targets = {"A": 0.7, "B": 0.7, "C": 0.6}
    lam, _ = optimiser.class_prices(grid, classes, targets)
    idx = optimiser.choose(grid, lam)
    for c, t in targets.items():
        assert optimiser._fill(grid, idx, classes == c) >= t


def test_match_stock_respects_the_budget(grid_setup):
    _, grid = grid_setup
    budget = optimiser._totals(grid, optimiser.choose(grid, 1e9))[0] / 2
    idx = optimiser.match_stock(grid, budget)
    assert optimiser._totals(grid, idx)[0] <= budget


# ---------------------------------------------------------------- gold tables
def test_load_gold_builds_history_stock_and_open_orders(tmp_path):
    rows = []
    for m in pd.period_range("2024-09", "2026-08", freq="M"):
        rows.append(
            {
                "Material": "AB12-11111-00",
                "Order_Quantity_Item": "1,200",
                "Net_Price": 50,
                "Sales_Type": "Sale",
                "Document_Date": m.start_time + pd.Timedelta(days=3),
            }
        )
    rows.append(
        {
            "Material": "AB12-11111-00",
            "Order_Quantity_Item": "999",
            "Net_Price": 50,
            "Sales_Type": "Returned",
            "Document_Date": "2026-08-10",
        }
    )
    pd.DataFrame(rows).to_csv(tmp_path / "gld_mc_spareparts_orders.csv", index=False)
    pd.DataFrame(
        {
            "Material": ["AB12-11111-00"],
            "Unrestricted": ["2,500"],
            "Sep_2026": [100],
            "Nov_2026": [300],
            "Feb_2027": [50],
        }
    ).to_csv(tmp_path / "gld_stock_position.csv", index=False)
    parts, report = load_gold(tmp_path)
    assert report["planning_month"] == "2026-09"
    assert parts.history.shape == (1, 24) and (parts.history == 1200).all()  # return excluded
    assert parts.on_hand[0] == 2500
    assert parts.on_order[0].tolist() == [100, 0, 300, 0]  # Feb 2027 is beyond the lead time


def test_order_proposal_orders_up_to_forecast_plus_buffer(tmp_path):
    from invopt.run import write_features

    parts = one_part(on_hand=30, on_order=[0, 10, 0, 0])
    # 30 on hand, 10 a month of demand: 20 left after this month, 20 after month 1 (+10 arriving),
    # 10 after month 2, 0 after month 3 -> order up to 10 x 1 + buffer 15 = 25.
    write_features(parts, np.array(["A"]), np.array([10.0]), np.array([15.0]), Rules(), tmp_path)
    out = pd.read_csv(tmp_path / "feat_order_proposal.csv")
    assert out.loc[0, "projected_at_landing"] == 0
    assert out.loc[0, "order_qty"] == 25
