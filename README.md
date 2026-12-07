# Inventory Simulation-Optimisation

[![CI](https://github.com/Saminda44/inventory-simulation-optimisation/actions/workflows/ci.yml/badge.svg)](https://github.com/Saminda44/inventory-simulation-optimisation/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Part of Spare Parts AI](https://img.shields.io/badge/portfolio-Spare%20Parts%20AI-17314f)](https://github.com/Saminda44/spare-parts-ai)

How much buffer stock should each spare part carry? This project answers that the way an
operations-research team would: sample hundreds of possible futures, replay ordering
rules month by month through them, and choose each part's buffer so the whole parts list
reaches its service level with the least money in stock.

Part of the [Spare Parts AI portfolio](https://github.com/Saminda44/spare-parts-ai). It
takes the demand history and stock position from the gold tables of
[spare-parts-ml-data-pipeline](https://github.com/Saminda44/spare-parts-ml-data-pipeline),
and is the classical counterpart to [inventory-rl](https://github.com/Saminda44/inventory-rl).

![Stock versus service: the efficient frontier and five rules](results/frontier.png)

## Results (400 demo parts, 200 training and 200 test futures, 24 months)

**Which parts to stock.** 49 parts sell in at most 5 of 24 months. They are ordered on
demand for the dealer, not stocked: 12% of parts, but only 2.1% of units and 1.4% of
value. The remaining 351 parts are planned below.

All rules are scored on the **test** futures, which none of them was tuned on, with the
same futures for every rule.

| Rule | Stock value | Units served | A | B | C | vs today's stock |
|---|---:|---:|---:|---:|---:|---:|
| Rule of thumb: 2 months of buffer (today) | 12.6M | 86.4% | 87.5% | 86.7% | 83.2% | – |
| Fill-rate rule (textbook, normal) | 23.3M | 94.4% | 95.5% | 94.6% | 91.4% | +85% |
| **Optimised: today's service in every class, least stock** | **10.2M** | 86.4% | 87.4% | 86.8% | 83.2% | **−19%** |
| **Optimised: today's stock, most service** | 12.7M | **91.2%** | 88.4% | 94.5% | 93.9% | +0.3% |
| Optimised: ABC fill targets (98 / 95 / 90%) | 28.2M | 94.9% | 97.0% | 94.8% | 89.7% | +123% |

### What the results show

- **Today's rule is far from efficient.** Holding every class's service where it is, the
  optimiser needs 19% less stock. Spending the same money instead serves 91.2% of units
  rather than 86.4%. Both optimised rules match or beat today's rule in every ABC class
  on the unseen futures.
- **Where the gain comes from.** A flat "2 months for everything" overstocks expensive
  parts with steady demand and understocks cheap ones. Pricing each unit of service
  (the Lagrangian below) moves buffer to where a unit of stock buys the most service.
- **The textbook rule overspends.** The normal approximation needs 23.3M for 94.4%. The
  frontier reaches 94.9% with 19.3M, 17% less. The rule assumes bell-shaped demand, which
  most spare parts don't have.
- **The 98% target for A parts is not reachable**, even with a 6-month buffer cap. A
  includes expensive parts that sell in large, irregular lumps; one dealer order can
  exceed months of average demand. Chasing the target pushes stock to 28.2M and still
  misses it. The strict acceptance gate (every class on target *and* no more stock than
  today) fails for every rule, and the right response is to set A's target from the
  frontier, not to buy more stock.
- **The futures are checked.** Fitted on the first 12 months and sampled for the next 12,
  each part's actual total fell inside its 80% band 81.5% of the time (5.7% below,
  12.8% above).

## Method

```
24-month history ──► demand model per part ──► 200 training futures ──► tune buffers
                     (with parameter             200 test futures ───► score all rules
                      uncertainty)                                         │
                                                       stock vs service frontier, gate
```

1. **Stock or order on demand** (`policy.on_demand`). A part with demand in at most 5 of
   24 months is bought for the dealer when ordered.
2. **Demand model** (`scenarios.py`). Per part: the probability of demand in a month
   (Laplace-smoothed), and a gamma-distributed size with the part's own variability (parts
   with fewer than 3 demand months borrow the median). Each future draws its own
   parameters from their uncertainty, so a part seen 6 times gets a wide range of futures.
   A market shock shared by all parts (a mean-one random walk) moves everything together,
   as a market does.
3. **Shipments** are late by a month 20% of the time. The delay is shared by all parts in
   a month (one container).
4. **Simulator** (`simulator.py`). Vectorised over parts and futures. Each month:
   - receive what arrives;
   - serve demand, losing what can't be served (dealers buy elsewhere);
   - review: project stock to the order's nominal landing month and order the gap to
     forecast + buffer;
   - re-scale the forecast by the last 6 months of demand, pooled across parts, as a
     planner would.

   Orders respect MOQ and pack size. The first 5 months are warm-up.
5. **Rules** (`policy.py`):
   - **Rule of thumb:** 2 months of forecast.
   - **Textbook fill-rate rule:** safety factor z solving σ_P · G(z) = (1 − target) ·
     demand per review, where G is the normal loss function and σ_P covers lead time plus
     review.
6. **Optimiser** (`optimiser.py`), by sample average approximation:
   - Simulate 9 buffer levels (0 to 6 months) per part on the training futures.
   - For a price λ per unit served, each part independently picks the level minimising
     stock value − λ × units served.
   - One λ traces the frontier; one λ per class, found by bisection, meets per-class
     targets.

## Real mode

```bash
python -m invopt.run --data D:/gold --as-of 2026-09
```

Add `--forecast feat_forecast.csv` to plan with the forecasts from
[intermittent-demand-forecasting](https://github.com/Saminda44/intermittent-demand-forecasting)
instead of the fitted average. Every run also writes two hand-off tables:
`feat_buffers.csv` (recommended buffer per part) and `feat_order_proposal.csv` (this
month's order per part, by the same projection rule as the simulator).

This reads `gld_mc_spareparts_orders` (demand history; returned lines excluded) and
`gld_stock_position` (`Unrestricted` stock on hand, open purchase orders from the
`Mon_YYYY` columns) exported from Databricks. The 24 months before the planning month are
used. Output goes to `real_results/`, which is git-ignored, including `buffers.csv`: each
part's buffer under every rule.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m invopt.run          # demo parts, about 10 seconds, writes results/
pytest                        # 16 tests
```

The tests check:
- the policy maths: the normal loss function against known values, and z meeting its
  allowed shortage;
- the simulator: mass balance, open orders arriving on schedule, a late shipment landing
  a month later, more buffer never serving less;
- the optimiser: the frontier is monotone, class targets are met, a stock budget is
  respected;
- the gold loader: history, stock and open orders, with returned lines excluded.

## Next steps

- Choose per part between stocking, order on demand and no stock by simulation, instead
  of a fixed 5-of-24 rule.
- Add costs (holding rate, order cost) so the frontier can be priced, not only traded off.
- Feed the forecasts from
  [intermittent-demand-forecasting](https://github.com/Saminda44/intermittent-demand-forecasting)
  instead of the fitted average, and pool supply reliability by supplier.
- Report the spread of each rule's result over training seeds, as well as test futures.
