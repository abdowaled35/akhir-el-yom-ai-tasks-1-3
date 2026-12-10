# Student 3 submission status

This status refers to the code and artifacts in this repository. The sales data, charts and model scores are synthetic.

## Completed

- Week 1 Tasks 1–3: pricing engine with four strategies; synthetic sales generator with more than 10,000 observations; scenario-separated demand-model training and MAE/RMSE evaluation; paired strategy results and graphs.
- Week 1 Task 5 repository materials: code, generator, current post-A1 datasets/results, pinned core requirements, setup instructions, reports and more than 15 pricing tests. Run `python -m unittest discover -v` for the full test suite.
- Week 2 A1–A4 corrections: no increase in a published listing price when demand changes, varied simulator inputs and Cairo peak experiment, baseline/LR/DT/RF comparison, and repeatable grouped model selection with source metadata.
- Week 2 B1 Python optimizer: evaluates allowed prices with the portable demand model, balances expected next-interval revenue and unsold stock with a time-weighted penalty, and checks merchant bounds and the prior published price. The HTTP route and automatic 15-minute repricing are pending; no cost floor is available without merchant cost data.
- The three current case studies and their source-provenance tables are indexed in `reports/README.md`.

## Incomplete or outside this submission

- Week 1 Task 4 and Week 2 A5: FastAPI routes and live backend connection are not implemented here. `API-CONTRACT.md` is documentation for that future work.
- Week 2 B2/B5: ML-based strategy comparison and API endpoint tests are not implemented.
- The eight-feature model's `demand_level` comes from the simulator. A real backend source known before the upcoming sale interval is still undecided. The official Week 1 seven-feature reference remains available.
- Full frontend/backend integration and a working HTTP service demonstration require the other components and a later integration pass.

## Demonstration and tools

The pricing notebook and `test_pricing_engine.py` demonstrate price, demand, stock and expiry cases. The simulator and training commands are in `README.md`. The three reports contain labelled simulated results. Codex/ChatGPT assisted with code review, test execution and report preparation; the student should review and explain the submitted code and results during the demo.
