# AI API contract — proposed integration, no service implemented

This repository currently exposes Python functions, not running HTTP endpoints. The
following routes are required or planned by the project tasks and remain to be
implemented in the separate API pass. The request and response details below
describe the existing functions and the proposed backend boundary; final HTTP
field names, authentication and error schemas must be agreed with the backend.

| Route | Project task | Current status |
| --- | --- | --- |
| `GET /health` | Week 1 Task 4 / Week 2 A5 | Not implemented |
| `POST /pricing/calculate` | Week 1 Task 4 / Week 2 A5 | `calculate_price()` exists; HTTP adapter not implemented |
| `POST /pricing/predict-demand` | Week 1 Task 4 / Week 2 A5 | `predict_demand()` exists; HTTP adapter not implemented |
| `POST /pricing/simulate` | Week 1 Task 4 | Dataset generator exists; HTTP request schema not yet agreed |
| `POST /pricing/optimize` | Week 2 B1 | `optimize_price()` exists; HTTP adapter not implemented |

## Publishing a listing price (A1)

The Python entry point is `pricing_engine.calculate_price`. The backend owns the
listing and its price history. A customer should see the same or a lower unit price
each time that listing is repriced, including when demand or strategy changes.

## Request from the backend

| Field | Value |
| --- | --- |
| `base_price` | Original unit price in EGP, greater than zero. |
| `total_time`, `remaining_time` | Listing duration and remaining time in hours. Convert expired timestamps to zero. |
| `stock` | Nonnegative integer quantity available for this listing. |
| `min_discount`, `max_discount` | Inclusive merchant discount limits, expressed as fractions between 0 and 1. |
| `strategy` | `fixed`, `linear`, `nonlinear`, or `adaptive`. |
| `fixed_discount_rate` | Optional for `fixed`. Defaults to the merchant minimum. |
| `gamma` | Required for `nonlinear`. Finite and greater than zero. |
| `demand_level` | Required for `adaptive`. One of `low`, `medium`, or `high`. |
| `last_published_price` | Latest committed, publicly offered unit price for this listing, in whole piastres (EGP). Send JSON `null` only when the backend has verified that this is the listing's first pricing. Zero is a valid published price. |

`last_published_price = null` means first pricing. With `null`, the stateless AI service
cannot enforce a previous-price cap; the backend must verify that no price has already
been published. The AI service trusts the value supplied by the backend and cannot
check it against authoritative price history.

The backend resolves listing identity and looks up the last published price server-side.
Use a separate history for each listing or batch with its own expiry. Repricing the same
listing under a new strategy continues its history. Pass only that strategy's parameters.

## Example of a demand change

An available listing has a base price of EGP 22.04, a 3.75-hour duration and
discount limits of 14% and 46%. With two hours left and medium demand, the published
price was EGP 15.66. Fifteen minutes later the backend sends:

```json
{"base_price":22.04,"total_time":3.75,"remaining_time":1.75,"stock":1,
 "min_discount":0.14,"max_discount":0.46,"strategy":"adaptive",
 "demand_level":"high","last_published_price":15.66}
```

The strategy now proposes EGP 16.95 after rounding. The response uses the previous EGP 15.66:

```json
{"original_price":22.04,"current_price":15.66,"discount":0.2894736842105263,
 "strategy":"adaptive","available":true,"reason":"capped_by_last_published_price"}
```

| Outcome | `available` | `current_price` and `discount` | `reason` |
| --- | --- | --- | --- |
| Ordinary available quote, including an unchanged candidate | true | Final price and effective discount | `null` |
| Candidate reduced by the last published price | true | Final price and effective discount | `capped_by_last_published_price` |
| Expired (takes priority), or no stock | false | Both `null` | `expired` or `out_of_stock` |

Use `available` to decide whether a price can be offered. Monetary prices use decimal
half-up rounding to a piastre. The permitted price interval runs from
`base_price * (1 - max_discount)` through `base_price * (1 - min_discount)`.
Round its lower bound up and its upper bound down to legal piastres. Select the nearest
legal price to the strategy quote, then apply the previous-price cap.
The effective `discount` equals `(base_price - current_price) / base_price`, returned
as a JSON number with no percentage rounding. A quote below EGP 1 is valid.

## Recording a publication

1. The backend reads the authoritative latest published price and passes it to the
   stateless AI service. The AI service calculates a quote; it does not compare two
   caller-supplied history values or decide whether a concurrent publication occurred.
2. The backend checks and commits the price with its history in the same transaction,
   using a conditional update or a row lock followed by a recheck. If the listing
   changed before publication, the backend returns HTTP `409`. This includes two
   simultaneous attempts at the first publication. HTTP `409` is reserved for this
   backend-owned state conflict.
3. An unavailable quote creates no price-history entry. If the merchant bounds contain
   no whole-piastre price, or the supplied last price is below the new merchant price
   floor, the engine raises `PricingBoundsNotApplicable`. The AI API adapter maps this
   pricing-input error to HTTP `422`; ordinary invalid inputs also map to `422`.

## Reproducing the simulations

The current published CSVs and figures are already present in `data/published/`
and `results/published/`. For a clean replay without replacing them, run
`python sales_simulator.py --seed 42 --scenario-count 240 --output tmp/replay_original.csv`
and `python strategy_comparison.py --dataset tmp/replay_original.csv --output-dir tmp/results_original`.
For Cairo peaks, add `--cairo-peaks` and use separate `tmp/` output paths as in
the README. Both profiles use 240 paired scenarios. Each scenario/strategy is a
separate simulated listing with its own publication history.

The original Task 3 model and evaluation describe the earlier experiment in
`data/synthetic_sales.csv`. To reproduce its offers, run
`python sales_simulator.py --historical-quotes --output tmp/replay_historical.csv`.

## Demand prediction function for the future HTTP adapter

`demand_model.predict_demand()` and the portable JSON equivalent
`portable_demand.predict_portable_demand()` take `price` (EGP), `discount` (fraction 0–1),
`category`, `stock`, `remaining_time` (hours), `day` (UTC weekday, Monday=0),
and `hour` (UTC hour, 0–23). The current eight-feature production model also
requires `demand_level` (`low`, `medium`, or `high`) supplied before the sale
interval. The seven-feature reference model requires that field to be omitted.
The planned `POST /pricing/predict-demand` response names both values explicitly:

```json
{
  "raw_prediction": 2.4,
  "predicted_units_sold": 2.4,
  "prediction_interval_minutes": 15,
  "available": true,
  "reason": null
}
```

`raw_prediction` is the unbounded linear model output for diagnostics.
`predicted_units_sold` is `min(stock, max(0, raw_prediction))`, preserving
fractional expected units; the future optimizer must use this clipped value.
The reported model MAE, RMSE and R² also use clipped predictions. Expired and
out-of-stock requests return `raw_prediction: null`,
`predicted_units_sold: 0.0`, `available: false`, and the reason. This is the
planned HTTP response contract, not an implemented or tested HTTP endpoint.

The synthetic simulator supplies `demand_level` in the current experiments.
A reliable real pre-sale source for it has not yet been defined with the
backend. Do not derive it from sales in the interval being predicted.

## B1 price optimizer function for the future HTTP adapter

`price_optimizer.optimize_price()` accepts the pricing fields `base_price`,
`total_time`, `remaining_time`, `stock`, `min_discount`, `max_discount` and
`last_published_price`, plus the model inputs `category`, UTC `day`, UTC `hour`
and pre-sale `demand_level`. It also takes a loaded portable model and optional
`candidate_count` (default 11) and `unsold_penalty_fraction` (default 0.40).
The score is expected next-interval revenue minus a penalty for predicted
stock left after that interval. The penalty per unit is `base_price *
unsold_penalty_fraction * (0.5 + 0.5 * elapsed_fraction)`; it rises as expiry
approaches. These values and this time-weighting are implementation decisions,
not values from the supervisor's task sheet. There is no cost-floor input;
merchant discount limits alone may allow a price below the merchant's cost.
The backend must provide an authoritative
`last_published_price`; JSON `null` means a verified first publication.

The function returns `strategy: "ml_optimized"`, `current_price`, effective
`discount`, `predicted_units_sold`, `expected_revenue`,
`expected_unsold_stock`, `score`, `prediction_interval_minutes`, `reason`,
`available`, and the evaluated
`candidates`. Prices obey merchant bounds and the previous-price cap.
`expected_unsold_stock` means stock predicted to remain after one 15-minute
interval; it is not expired waste. `predicted_units_sold` is stock-clipped.
An unavailable listing has `current_price: null`, `discount: null`, and no
candidates. The future HTTP request and response schema still needs agreement
with the backend; this section describes the implemented Python function, not
an active endpoint.

Each call forecasts one 15-minute interval. Repricing every 15 minutes requires
the backend to call the function again with updated listing state and the last
published price; no scheduler or repeated-call service exists in this repo.
