# AI API contract — independent FastAPI service

Run `python -m uvicorn main:app --host 127.0.0.1 --port 8001` after installing
`requirements.txt`. The four Week 2 routes and the Week 1 simulation route are
documented at `/docs`. Prediction and optimization use the portable JSON
production model; simulation uses the existing synthetic sales simulator.
The service uses no database or Joblib runtime. Backend integration remains
separate work.

| Route | Project task | Current status |
| --- | --- | --- |
| `GET /health` | Week 1 Task 4 / Week 2 A5 | Implemented; confirms JSON model loaded |
| `POST /pricing/calculate` | Week 1 Task 4 / Week 2 A5 | Implemented over `calculate_price()` |
| `POST /pricing/predict-demand` | Week 1 Task 4 / Week 2 A5 | Implemented over portable JSON inference |
| `POST /pricing/simulate` | Week 1 Task 4 | Implemented over the 15-minute synthetic sales simulator |
| `POST /pricing/optimize` | Week 2 B1 / A5 | Implemented over `optimize_price()` |

All time inputs in this API are **hours**, including `total_time` and
`remaining_time`. `day` is the UTC weekday with Monday=0; `hour` is the UTC hour.
Discounts are fractions from 0 to 1. Request models reject extra fields and
implicit boolean/string-to-number conversion. `GET /health` has no request body
and returns `status: "ok"`, `model_loaded: true`, and the model dataset SHA-256.
Set `AI_MODEL_JSON_PATH` to a trusted JSON model path to select another model;
relative paths resolve from the repository root. Startup fails if it cannot load.
The service permits browser requests from `http://localhost:3000` and
`http://127.0.0.1:3000` through CORS.

## Category mapping at the HTTP boundary

`category` is a string in `/pricing/predict-demand` and `/pricing/optimize`.
The only mappings currently approved are:

| Incoming category | Model one-hot category |
| --- | --- |
| `bakery` | `bakery` |
| `dairy` | `dairy` |
| `fruits` | `fruits` |
| `meals` | `meals` |

`CATEGORY_TO_MODEL` in `main.py` is the source of truth. Unknown names return
HTTP `422` with the accepted names; they are never silently encoded as all-zero
one-hot values. Add a backend alias only when its meaning matches an existing
model category. A genuinely new category needs new data and model review.

## Publishing a listing price (A1)

The Python entry point is `pricing_engine.calculate_price`. The backend owns the
listing and its price history. A customer should see the same or a lower unit price
each time that listing is repriced, including when demand or strategy changes.

## Request from the backend

| Field | Value |
| --- | --- |
| `base_price` | Original unit price in EGP, greater than zero. |
| `total_time`, `remaining_time` | Listing duration and remaining time in hours. Convert already-expired timestamps to zero before calling this API. |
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
 "strategy":"adaptive","available":true,"reason":"capped_by_last_published_price",
 "cap_applied":true}
```

| Outcome | `available` | `current_price` and `discount` | `reason` |
| --- | --- | --- | --- |
| Ordinary available quote, including an unchanged candidate | true | Final price and effective discount | `null` |
| Candidate reduced by the last published price | true | Final price and effective discount | `capped_by_last_published_price`; `cap_applied: true` |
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
   floor, the engine raises `PricingBoundsNotApplicable`. The API returns HTTP `422`
   with `available: false`, `reason: "pricing_bounds_not_applicable"`, and a clear
   `detail`. It never publishes a price that violates either constraint.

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

## Demand prediction endpoint

`demand_model.predict_demand()` and the portable JSON equivalent
`portable_demand.predict_portable_demand()` take `price` (EGP), `discount` (fraction 0–1),
`category`, `stock`, `remaining_time` (hours), `day` (UTC weekday, Monday=0),
and `hour` (UTC hour, 0–23). The current eight-feature production model also
requires `demand_level` (`low`, `medium`, or `high`) supplied before the sale
interval. The seven-feature reference model requires that field to be omitted.
`POST /pricing/predict-demand` requires all eight inputs, including
`demand_level`; it does not infer or default that field. Its response names both
prediction values explicitly:

```json
{
  "raw_prediction": 1.5975169272932683,
  "predicted_units_sold": 1.5975169272932683,
  "prediction_interval_minutes": 15,
  "available": true,
  "reason": null,
  "demand_level_used": "medium"
}
```

`raw_prediction` is the unbounded linear model output for diagnostics.
`predicted_units_sold` is `min(stock, max(0, raw_prediction))`, preserving
fractional expected units; the optimizer uses this clipped value.
The reported model MAE, RMSE and R² also use clipped predictions. Expired and
out-of-stock requests return `raw_prediction: null`,
`predicted_units_sold: 0.0`, `available: false`, and the reason. These are HTTP
`200` business states, not invalid requests.

The synthetic simulator supplies `demand_level` in the current experiments.
A reliable real pre-sale source for it has not yet been defined with the
backend. Until that source is agreed, the backend integration example must send
`"demand_level": "medium"` explicitly as a **temporary placeholder**, not a
measured demand estimate. Missing `demand_level` returns HTTP `422` naming that
field. Do not derive it from sales in the interval being predicted.

## Week 1 synthetic simulation endpoint

`POST /pricing/simulate` runs **rule-based adaptive pricing** through the existing
15-minute sales simulator. It returns one outcome per simulated listing, not
four copies of the same listing under different strategies. These are simulated
outcomes, not predictions of observed customer behavior. This route does not
read or publish a real listing, and it does not use the production demand model.

| Request field | Meaning and validation |
| --- | --- |
| `category` | One of `bakery`, `dairy`, `fruits`, `meals`; unknown names return `422` with the accepted list. |
| `base_price` | Finite EGP amount greater than zero; shared by all simulated listings. |
| `stock` | Nonnegative integer opening quantity for each listing. |
| `total_time_hours` | Finite original listing duration greater than zero; the pricing curve uses this original duration. |
| `remaining_time_hours` | Finite current time to expiry, between zero and `total_time_hours`, at most 24 hours, on a 0.25-hour grid. This is the first listing's remaining window and the upper limit for the others. |
| `day_of_week`, `hour` | UTC weekday (Monday=0 through Sunday=6) and UTC hour (0–23) for the synthetic start time. |
| `demand_level` | Starting level (`low`, `medium`, `high`) for the first listing. Other listings include high and low starting levels. Demand can change in later intervals. |
| `scenarios` | Number of simulated listings, default 100, allowed 1–500. |
| `seed` | Integer random seed, default 42; repeated requests with the same inputs and seed return the same result. |

The route starts at the requested current interval and uses
`total_time_hours` when it calls the pricing engine, so the discount curve does
not restart at zero elapsed time. The first listing uses exactly the supplied
remaining time; later listings use seeded shorter windows between about half
and all of that time. Each listing gets one of the simulator's synthetic
customer price-sensitivity factors: 0.5, 1.0, or 1.5. The existing generator
supplies synthetic merchant discount bounds. The UTC start is anchored to the
simulator's reference Monday (2026-01-05) plus `day_of_week` and `hour`; the
existing Cairo lunch, dinner and weekend multipliers affect arrivals. The
24-hour and 500-listing caps are service runtime limits, not food-safety rules.
If the supplied remaining window has only one 15-minute interval, expiry time
cannot vary across listings. With fewer than three listings, not every demand
level or sensitivity factor can be shown.

`total_revenue`, `total_units_sold`, and `total_wasted` cover **all** listings.
`scenario_preview` shows only the first 10; it is a complete breakdown when
`scenarios <= 10`. `average_realized_discount` is the units-sold-weighted mean
of the effective discounts, and `average_price` is total revenue divided by
total units sold. Both averages are `null` if no units were sold. Per-scenario
averages use the same rule. Waste is counted only at expiry; early sellout has
zero waste. Every completed listing satisfies `units_sold + wasted = stock`.

Example request:

```json
{
  "category": "bakery", "base_price": 100, "stock": 20,
  "total_time_hours": 10, "remaining_time_hours": 5,
  "day_of_week": 2, "hour": 12, "demand_level": "medium",
  "scenarios": 2, "seed": 42
}
```

Example response from the seeded synthetic run:

```json
{
  "available": true, "reason": null, "scenarios_run": 2,
  "total_revenue": 2576.94, "total_units_sold": 40, "total_wasted": 0,
  "average_realized_discount": 0.355765, "average_price": 64.4235,
  "scenario_preview": [
    {"scenario_id": "S00001", "initial_demand_level": "medium",
     "remaining_time_hours": 5.0, "price_sensitivity": 0.5,
     "revenue": 1342.4, "units_sold": 20, "wasted": 0,
     "average_realized_discount": 0.3288, "average_price": 67.12},
    {"scenario_id": "S00002", "initial_demand_level": "high",
     "remaining_time_hours": 2.5, "price_sensitivity": 1.0,
     "revenue": 1234.54, "units_sold": 20, "wasted": 0,
     "average_realized_discount": 0.38273, "average_price": 61.727}
  ]
}
```

An expired listing (`remaining_time_hours: 0`) or zero stock returns HTTP `200`
with `available: false`, `reason: "expired"` or `"out_of_stock"`,
`scenarios_run: 0`, zero totals, `null` averages, and an empty preview. Expiry
takes priority when both apply. Invalid values return HTTP `422` with a field
name. No actual sale or inventory update occurs.

## B1 price optimizer endpoint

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

`POST /pricing/optimize` returns `strategy: "ml_optimized"`, `current_price`, effective
`discount`, `predicted_units_sold`, `expected_revenue`,
`expected_unsold_stock`, `score`, `prediction_interval_minutes`, `reason`,
`available`, `cap_applied`, and the evaluated
`candidates`. Prices obey merchant bounds and the previous-price cap.
`expected_unsold_stock` means stock predicted to remain after one 15-minute
interval; it is not expired waste. `predicted_units_sold` is stock-clipped.
An unavailable listing has `current_price: null`, `discount: null`, and no
candidates. `cap_applied` is true only when the selected quote was reduced by
the supplied last published price. The backend must still verify and commit
that price atomically against its authoritative listing history.

Each call forecasts one 15-minute interval. Repricing every 15 minutes requires
the backend to call the function again with updated listing state and the last
published price; no scheduler or repeated-call service exists in this repo.

## HTTP status rules and examples

- `200` with `available: false` and `reason: "expired"` or `"out_of_stock"`:
  valid product state, with no sale price. Expiry takes priority when both occur.
- `422` with a field name in `detail`: malformed or invalid input, including a
  missing `demand_level` or unknown `category`. Unknown categories list the
  accepted names.
- `422` with `available: false` and
  `reason: "pricing_bounds_not_applicable"`: no whole-piastre price satisfies
  the merchant bounds and supplied publication cap.

The request and response models in `main.py` each include `json_schema_extra`
examples visible in `/docs`. The API has no user, token or database input.
