# Student 3 submission status

This status refers to the code and artifacts in this repository. The sales data, charts and model scores are synthetic.

## Completed

- Week 1 Tasks 1–3: pricing engine with four strategies; synthetic sales generator with more than 10,000 observations; scenario-separated demand-model training and MAE/RMSE evaluation; paired strategy results and graphs.
- Week 1 Task 5 repository materials: code, generator, current post-A1 datasets/results, pinned core requirements, setup instructions, reports and more than 15 pricing tests. Run `python -m unittest discover -v` for the full test suite.
- Week 2 A1–A4 corrections: no increase in a published listing price when demand changes, varied simulator inputs and Cairo peak experiment, baseline/LR/DT/RF comparison, and repeatable grouped model selection with source metadata.
- Week 2 B1 optimizer: evaluates allowed prices with the portable demand model, balances expected next-interval revenue and unsold stock with a time-weighted penalty, and checks merchant bounds and the prior published price. Its HTTP route is available; automatic 15-minute repricing is pending, and no cost floor is available without merchant cost data.
- Week 2 B2 paired comparison: the four rule strategies and `ml_based` run on one seeded list of 240 synthetic scenarios, with shared customer draws, 15-minute repricing, merchant bounds and no-price-increase checks. The five-row results, scenario audit CSV, charts and 0–40% optimizer-penalty sweep are in `results/b2/`; the analysis is in `reports/Week_2_B2_Strategy_Comparison.md`.
- Week 2 A5 independent FastAPI service: four documented routes, JSON-only production inference, explicit category mapping, availability and pricing-bounds responses, and TestClient coverage. The service does not connect to the backend database.
- The three current case studies and their source-provenance tables are indexed in `reports/README.md`.

## Incomplete or outside this submission

- Week 1 Task 4's `/pricing/simulate` route and live backend connection remain outside this A5 service pass. `API-CONTRACT.md` documents the implemented routes and future integration responsibilities.
- Remaining Week 2 B5 coverage: broader optimizer/API automation still needs a final coverage review.
- The eight-feature model's `demand_level` comes from the simulator. A real backend source known before the upcoming sale interval is still undecided. The official Week 1 seven-feature reference remains available.
- Full frontend/backend integration still requires the other components and a later integration pass; the independent HTTP service can already be demonstrated locally.

## Demonstration and tools

The pricing notebook and `test_pricing_engine.py` demonstrate price, demand, stock and expiry cases. The simulator and training commands are in `README.md`. The three reports contain labelled simulated results. Codex/ChatGPT assisted with code review, test execution and report preparation; the student should review and explain the submitted code and results during the demo.
