# Week 2 B2 — Five-strategy comparison

**Result type:** Simulated sales, not observed customer transactions.

**Experiment:** 240 shared scenarios, seed `2027`, 15-minute intervals, 20,567 recorded intervals.

**ML source:** `models/retrained/published_original_production_portable.json`, trained on `data/published/synthetic_sales.csv` (SHA-256 `2f4a21978bd9f4dd1e97475f9eb5a3baf55fb2b00d9443ef96b501e570304285`). The comparison uses a different scenario seed from that training simulation (`42`).

## What was compared

The four existing pricing rules, `fixed`, `linear`, `nonlinear`, and rule-based `adaptive`, were kept in the pricing engine. The fifth, `ml_based`, calls the existing optimizer and portable JSON demand model. Each strategy receives the same scenario starting conditions, time-dependent demand and customer purchase draws. Its own stock and last published price evolve as sales occur. Every listing is repriced at the start of each 15-minute interval until it sells out or expires. All five obey the same merchant discount limits and no-price-increase rule.

## Simulated results

| Strategy | Revenue (EGP) | Sold units | Wasted units | Average discount |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 340,788.17 | 5,268 | 1,198 | 19.8999% |
| Linear | 308,145.05 | 5,661 | 805 | 31.5492% |
| Nonlinear | 327,806.68 | 5,549 | 917 | 26.1503% |
| Rule-based adaptive | 304,140.46 | 5,682 | 784 | 33.4762% |
| ML-based | 283,360.04 | 5,666 | 800 | 39.7316% |

Each strategy begins with the same 6,466 units across the 240 scenarios. `revenue` is the sum of each interval's unit price × units sold. `wasted` is inventory left at expiration; for each completed scenario, initial stock = sold + wasted. `average discount` is the mean of the 240 scenario-level average offered discounts, so each scenario has equal weight. It is not a revenue-weighted customer discount.

The fixed rule earned the most simulated revenue, while rule-based adaptive sold the most units and left the least waste. ML-based reduced waste by 398 units relative to fixed, but earned EGP 57,428.13 less revenue and did not beat rule-based adaptive on these outcomes. This is a trade-off, not evidence that ML pricing is always better. The optimizer's unsold-stock penalty is a documented heuristic, and its model learned from synthetic sales; these figures do not estimate real merchant profit or real-world waste reduction.

## Figures and reproducibility

All four figures below are labelled **Synthetic simulation** and use these five strategies on the same 240 scenarios:

- [Revenue bar chart](../results/b2/figures/revenue_comparison.png)
- [Sold units bar chart](../results/b2/figures/sold_stock_comparison.png)
- [Wasted units bar chart](../results/b2/figures/waste_comparison.png)
- [Average discount bar chart](../results/b2/figures/average_discount_comparison.png)

The [five-row comparison CSV](../results/b2/strategy_comparison.csv) marks every row `simulated` and records the seed and scenario count. The [scenario audit CSV](../results/b2/scenario_comparison.csv) has one summary per scenario and strategy. To reproduce both CSVs and the PNGs from the project root after installing `requirements-dev.txt`:

```powershell
python b2_comparison.py --scenario-count 240 --seed 2027 --output-dir results/b2 --overwrite
```

`--cairo-peaks` runs a separate synthetic shopping-hours variant; save it in a different output directory. No optimizer, demand-model or API behavior was changed for B2.
