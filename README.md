# Akhir El-Yom — Student 3 AI work

Akhir El-Yom helps merchants price surplus products before their listings expire. This repository contains the Python pricing engine (Task 1), a synthetic 15-minute sales simulator (Task 2), and a demand model with scenario-level evaluation (Task 3). The results describe **simulated sales**, not observed customers or food safety.

The Week 2 A1–A4 corrections are represented in the published pricing histories, simulator outputs, grouped model comparison and reports. Week 2 B1 has a Python price optimizer. **No HTTP API is implemented in this repository yet.** Week 1 Task 4 and Week 2 A5, B2 and B5 remain separate work. [API-CONTRACT.md](API-CONTRACT.md) records the proposed integration boundary and current function behavior; it is not evidence that endpoints are running. See [SUBMISSION_STATUS.md](SUBMISSION_STATUS.md) for completed and outstanding work.

## Repository layout

| Path | Purpose |
| --- | --- |
| `pricing_engine.py`, `test_pricing_engine.py` | Four discount strategies, publication limits, availability and pricing tests |
| `sales_simulator.py`, `strategy_comparison.py` | Synthetic dataset generator and paired strategy comparison |
| `demand_model.py`, `train_demand.py`, `portable_demand.py`, `test_demand_selection.py`, `test_portable_demand.py` | Dataset checks, grouped model selection, training, portable inference and parity tests |
| `test_published_simulation.py` | Published-price and inventory checks |
| `price_optimizer.py`, `test_price_optimizer.py` | Week 2 B1 price search, revenue/unsold-stock balance and tests |
| `data/published/` | Current post-A1 synthetic datasets and provenance metadata |
| `results/published/` | Current scenario/strategy CSVs and simulated charts |
| `models/retrained/published_*` | Small saved eight-feature Joblib models, seven-feature references, metadata and portable JSON models |
| `reports/` | Three current case-study PDFs and comparison CSVs; older report under `reports/historical/` |
| `Task_1_Pricing_Engine.ipynb`, `Task_3_Demand_Model.ipynb` | Explanatory notebooks; older embedded experiments are labelled historical where applicable |

The root `data/synthetic_sales.csv`, root `results/` comparison, `models/demand_model.joblib`, and `data/cairo_peaks/` are historical pre-A1 artifacts. Use `data/published/`, `results/published/`, and the `published_*` model metadata for current figures. Every current model metadata file records its input dataset path and SHA-256.

## Setup from a fresh clone

Use Python 3.12.10 to load the committed Joblib model artifacts and run the full parity test suite: the Joblib loader checks the Python patch version as well as the pinned scientific packages. Portable JSON inference needs only Python's standard library and does not require that patch version. In PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
```

On macOS/Linux, use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. `requirements.txt` pins the six third-party packages imported by the project code; pip installs their transitive dependencies. No database, credentials, backend or API service is needed for Tasks 1–3.

If your Python 3.12 patch version differs from 3.12.10, use the portable JSON model for inference or regenerate Joblib models using the training commands below. The dataset generator does not require saved Joblib files; the permanent JSON-vs-Joblib parity tests do.

Activate the virtual environment before using the plain `python` commands below, or replace `python` with the environment's interpreter path shown above. On PowerShell the activation command is `.\.venv\Scripts\Activate.ps1`; if local execution policy prevents activation, use the interpreter path directly.

To open the optional notebooks, install Jupyter in the same environment with `python -m pip install jupyterlab==4.6.6 ipykernel==7.4.0`, then run `python -m jupyter lab`. These UI tools are optional and are not part of the core requirements file.

## Pricing demonstration

Run a quote from the project root:

```powershell
python -c "from pricing_engine import calculate_price; print(calculate_price(base_price=100, total_time=10, remaining_time=5, stock=5, min_discount=.1, max_discount=.5, strategy='linear'))"
```

The result is an available 70 EGP unit price with a 0.30 discount. At `remaining_time=0`, the result is `expired` with no current price. Run `python -m unittest test_pricing_engine -v` to see the pricing cases, including different prices, stock levels, demand levels, expiry times and the A1 last-published-price cap.

## Regenerate the synthetic datasets and comparisons

The generator is deterministic for a seed and scenario count. These commands write replay files, leaving the committed published datasets intact:

```powershell
python sales_simulator.py --scenario-count 240 --seed 42 --output tmp/replay_original.csv
python sales_simulator.py --scenario-count 240 --seed 42 --cairo-peaks --output tmp/replay_cairo.csv
python strategy_comparison.py --dataset tmp/replay_original.csv --output-dir tmp/results_original
python strategy_comparison.py --dataset tmp/replay_cairo.csv --output-dir tmp/results_cairo
```

The replay CSVs should match the SHA-256 values recorded in `data/published/metadata.json` and `data/published/cairo_peaks/metadata.json`. The current originals have 16,704 and 15,230 rows, respectively. The historical Cairo run is reproducible with `python sales_simulator.py --scenario-count 240 --seed 42 --cairo-peaks --historical-quotes --output tmp/replay_cairo_historical.csv`; its 15,296 rows differ because A1 shortened 39 adaptive trajectories by 66 intervals in total. The post-A1 figures are under `results/published/`; do not submit older root-level figures as current.

## Retrain and evaluate demand

Run both published profiles with explicit input and output paths:

```powershell
python train_demand.py --dataset data/published/synthetic_sales.csv --output tmp/models/replay_original.joblib --seed 42
python train_demand.py --dataset data/published/cairo_peaks/synthetic_sales.csv --output tmp/models/replay_cairo.joblib --seed 42
```

Each run compares DummyRegressor, LinearRegression, DecisionTreeRegressor and RandomForestRegressor on both the official seven inputs and an eight-input experiment adding `demand_level`. Scenario groups stay separate between training and held-out evaluation. The existing selection rule keeps the baseline unless the best grouped CV MAE improves by at least 2%, then selects the simplest model within one standard error of the best. The eight-feature selected model is saved at the requested output path, with a loadable seven-feature `_reference_7.joblib` model and one metadata JSON beside it. When the selected production model is LinearRegression, `train_demand.py` also verifies raw and clipped prediction parity on representative dataset intervals and writes `_portable.json`; export fails clearly for other selected model types. The current published runs selected the baseline for seven features and LinearRegression for eight features on both datasets.

The committed `models/retrained/published_*_production_portable.json` files contain the linear coefficients, intercept, exact post-preprocessing feature order, category levels, demand encoding, source dataset and Joblib SHA-256 values, selection rule, and clipped evaluation metrics. `portable_demand.py` loads and predicts from them with Python's standard library only, so inference does not deserialize Joblib or depend on the training Python patch version. If the source Joblib file is beside the JSON, loading rejects a mismatched SHA-256 instead of serving a stale model. A non-linear production selection is rejected before the model bundle writes any files. The committed Joblib files remain the training and parity references. The permanent `test_portable_demand.py` tests compare both published JSON models against their Joblib sources for `raw_prediction` and stock-clipped `predicted_units_sold`; each new CLI training export runs the same parity check before writing JSON. `raw_prediction` may be negative or above stock; the service or optimizer must consume the clipped `predicted_units_sold`. Published MAE, RMSE and R² describe clipped predictions.

The eighth feature is an A3 investigation, not one of the instructor's seven Task 3 inputs. The simulator supplies `demand_level`; a real pre-sale backend source has not yet been defined. Do not use observed sales from the prediction interval to create it. The default `train_demand.py` dataset and default `load_demand_model()` artifact point to historical Task 3 files, so pass explicit published paths for current work. Load only trusted Joblib artifacts in a compatible Python environment.

## Week 2 B1: optimize a listing price

`price_optimizer.optimize_price()` tests 11 evenly spaced merchant-allowed discount rates by default, including both limits. It uses `calculate_price()` to convert each rate into a legal whole-piastre price and apply `last_published_price`, then uses the portable eight-feature model to predict sales in the upcoming 15-minute interval. Duplicate prices caused by rounding or the publication cap are evaluated once. The returned `candidates` show each price, predicted units, expected revenue, expected stock left after that interval, and score.

The score is `expected_revenue - unsold_penalty_per_unit * expected_unsold_stock`. The penalty per unit is `base_price * unsold_penalty_fraction * (0.5 + 0.5 * elapsed_fraction)`, where `elapsed_fraction = (total_time - remaining_time) / total_time`. With the default `unsold_penalty_fraction=0.40`, it rises from 20% of the original price at listing start toward 40% near expiry. This time weighting, the fraction and the 11-price grid are documented heuristics, not instructor-specified values or fitted parameters. The score is an EGP-equivalent ranking heuristic, not realized revenue or measured waste. Stock left after one interval can still sell later. Searching a finite price grid may miss a better price between candidates, and the model has been evaluated on simulated sales only. The optimizer uses clipped `predicted_units_sold`, never the unbounded `raw_prediction`.

Each call makes **one 15-minute forecast**. The function is stateless and does not schedule its own next call. For repeated repricing, the backend must call it again every 15 minutes while the listing is available, with updated `stock`, `remaining_time`, `day`, `hour`, pre-sale `demand_level` and the authoritative `last_published_price`; the backend must atomically publish the accepted price. This repeated-call workflow is not implemented by a running service yet. Without those calls, B1 remains a one-step decision. There is no `unit_cost` input or cost floor: merchant discount limits are the only lower-price constraint, so an allowed price could be below the merchant's actual cost. A real pre-sale `demand_level` source also remains unresolved outside the simulator.

Example from the repository root, using only Python's standard library at inference:

```python
from portable_demand import load_portable_model
from price_optimizer import optimize_price

model = load_portable_model("models/retrained/published_original_production_portable.json")
result = optimize_price(
    portable_model=model, base_price=100, total_time=10, remaining_time=5,
    stock=10, min_discount=0.20, max_discount=0.60, category="bakery",
    day=2, hour=12, demand_level="medium", last_published_price=None,
)
print(result["current_price"], result["predicted_units_sold"])
```

`last_published_price=None` means a verified first publication only. An expired or out-of-stock listing returns no price and no candidates. B1 is currently a Python function; the `/pricing/optimize` HTTP endpoint and 15-minute scheduling are not implemented.

## Reports, results and API documentation

The [reports index](reports/README.md) identifies the three current English PDFs, the exact six-column Task 2 comparison and the 16-row Task 3 model comparison. Every current table and chart is labelled simulated with its dataset version; the Task 3 tables and charts include the source SHA-256. The previous Task 2 PDF remains under `reports/historical/`, clearly excluded from the current submission.

The proposed endpoint list is `GET /health`, `POST /pricing/calculate`, `POST /pricing/predict-demand`, and `POST /pricing/simulate` for Week 1; Week 2 adds `POST /pricing/optimize`. These routes are **not implemented yet**. [API-CONTRACT.md](API-CONTRACT.md) documents the current Python request/response fields and backend publication responsibilities. Agree the final HTTP field names and authentication with the backend student before implementing the service.
