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

The fixed rule earned the most simulated revenue, while rule-based adaptive sold the most units and left the least waste. ML-based reduced waste by 398 units relative to fixed, but earned EGP 57,428.13 less revenue and did not beat rule-based adaptive on these outcomes. **Revenue alone does not decide the better strategy:** fixed left 1,198 units to expire, and without the products' `unit_cost` and disposal costs we cannot calculate profit or claim fixed is economically best. The optimizer's unsold-stock penalty is a documented heuristic, and its model learned from synthetic sales; these figures do not estimate real-world waste reduction.

## Penalty sensitivity: checking the cause

I kept the same 240 generated scenarios, seed `2027`, demand profiles, customer purchase draws, JSON model and price rules. Only the optimizer's `unsold_penalty_fraction` changed. Its actual per-unit penalty is time weighted: at a fraction of 40%, it rises from 20% to 40% of `base_price` as expiry approaches. The last column counts a pricing decision at the lowest legal whole-piastre price, which is the closest feasible price to the merchant's maximum discount.

| Penalty fraction | ML revenue (EGP) | ML wasted units | Decisions at max legal discount |
| ---: | ---: | ---: | ---: |
| 0% | 309,041.41 | 973 | 2.8956% |
| 10% | 302,547.26 | 938 | 5.2591% |
| 20% | 296,860.09 | 883 | 7.9644% |
| 30% | 290,499.49 | 844 | 13.7610% |
| 40% | 283,360.04 | 800 | 18.7095% |

The fixed benchmark on these scenarios is EGP 340,788.17 revenue and 1,198 wasted units. Increasing the penalty consistently traded revenue for lower expiry waste in this sweep, and more decisions reached the maximum-discount boundary. At 40%, that boundary accounts for 693 of 3,704 observed ML pricing decisions (18.7095%), **not most decisions**. Reducing the penalty from 40% to 0% recovered EGP 25,681.37, but the 0% ML run was still EGP 31,746.76 below fixed on revenue. Its average discount was already 31.4791%, compared with fixed's 19.8999%. Therefore the penalty contributes to the lower revenue but is not its only cause. No tested penalty beat fixed on revenue; every tested penalty left less waste than fixed. There is no single overall winner without a specified monetary value for wasted stock and product costs.

This sweep is a sensitivity analysis of the existing heuristic, not a tuned production parameter or evidence from real customers. Its [simulated CSV](../results/b2/penalty_sweep.csv) records the decision counts, discount shares and model dataset SHA-256; the [revenue and waste curves](../results/b2/figures/penalty_sensitivity.png) show the fixed reference. Reproduce it with:

```powershell
python b2_sensitivity.py --scenario-count 240 --seed 2027 --output-dir results/b2 --overwrite
```

The production linear model has a positive `price` coefficient (+0.00235) and a positive `discount` coefficient (+1.64906 per full discount fraction). These are conditional regression coefficients, not standalone causal price effects: price and discount are tied by the product's base price, and products differ in base price and category. For every optimizer candidate, the model receives the rounded or capped price **and its matching effective discount** from the same pricing-engine quote. A regression test checks the actual model-call arguments, including a prior-price cap.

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

`--cairo-peaks` runs a separate synthetic shopping-hours variant; save it in a different output directory. No optimizer, demand-model or API behavior was changed for B2 or the sensitivity analysis.
