"""Compare four demand regressors on the same held-out synthetic scenarios."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from demand_model import FEATURE_COLUMNS, load_dataset, split_by_scenario

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "a3"
SEED = 42
SOURCES = {
    "original_task3": ROOT / "data" / "synthetic_sales.csv",
    "published_cairo_peaks": ROOT / "data" / "published" / "cairo_peaks" / "synthetic_sales.csv",
}
MODELS = {
    "Baseline": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=SEED),
    "Random Forest": RandomForestRegressor(
        n_estimators=120, max_depth=8, min_samples_leaf=20, random_state=SEED, n_jobs=1
    ),
}


def evaluate_experiment() -> tuple[list[dict], dict]:
    """Fit on training scenarios and measure clipped forecasts on held-out scenarios."""
    results = []
    metadata = {
        "synthetic": True,
        "seed": SEED,
        "test_fraction_of_scenarios": 0.20,
        "prediction_interval_minutes": 15,
        "target": "units_sold",
        "postprocessing": "clip continuous predictions to [0, stock], without rounding",
        "feature_sets": {
            "official_7": list(FEATURE_COLUMNS),
            "with_demand_level": [*FEATURE_COLUMNS, "demand_level"],
        },
        "demand_level_source": "The interval's demand column, known before selling in this synthetic simulator.",
        "model_settings": {name: model.get_params() for name, model in MODELS.items()},
        "datasets": {},
    }
    scenario_partitions = None
    for dataset_name, path in SOURCES.items():
        frame = load_dataset(path)
        split = split_by_scenario(frame, test_size=0.20, random_state=SEED)
        train_scenarios = sorted(set(split.groups_train))
        test_scenarios = sorted(set(split.groups_test))
        if set(train_scenarios) & set(test_scenarios):
            raise RuntimeError("Training and test scenarios overlap.")
        if scenario_partitions is None:
            scenario_partitions = (train_scenarios, test_scenarios)
        elif scenario_partitions != (train_scenarios, test_scenarios):
            raise RuntimeError("The profiles have different scenario partitions.")
        metadata["datasets"][dataset_name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "observations": len(frame),
            "train_rows": len(split.X_train),
            "test_rows": len(split.X_test),
            "train_scenarios": len(train_scenarios),
            "test_scenarios": len(test_scenarios),
            "test_zero_sales_fraction": float(split.y_test.eq(0).mean()),
            "test_target_variance": float(split.y_test.var(ddof=0)),
            "train_scenario_ids_sha256": sha256("\n".join(train_scenarios).encode()).hexdigest(),
            "test_scenario_ids_sha256": sha256("\n".join(test_scenarios).encode()).hexdigest(),
        }
        for feature_set in ("official_7", "with_demand_level"):
            X_train = split.X_train.copy()
            X_test = split.X_test.copy()
            categorical = ["category"]
            if feature_set == "with_demand_level":
                X_train["demand_level"] = frame.iloc[split.train_indices]["demand"].to_numpy()
                X_test["demand_level"] = frame.iloc[split.test_indices]["demand"].to_numpy()
                categorical.append("demand_level")
            numeric = [column for column in FEATURE_COLUMNS if column != "category"]
            for model_name, estimator in MODELS.items():
                preprocessor = ColumnTransformer([
                    ("numeric", "passthrough", numeric),
                    ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
                ])
                pipeline = Pipeline([("preprocessor", preprocessor), ("model", clone(estimator))])
                pipeline.fit(X_train, split.y_train)
                raw = pipeline.predict(X_test)
                predicted = np.clip(raw, 0, X_test["stock"].to_numpy())
                results.append({
                    "dataset": dataset_name,
                    "feature_set": feature_set,
                    "model": model_name,
                    "train_scenarios": len(train_scenarios),
                    "test_scenarios": len(test_scenarios),
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                    "mae": float(mean_absolute_error(split.y_test, predicted)),
                    "rmse": float(root_mean_squared_error(split.y_test, predicted)),
                    "r2": float(r2_score(split.y_test, predicted)),
                })
    return results, metadata


def main() -> None:
    """Write reproducible, separate A3 experiment results."""
    rows, metadata = evaluate_experiment()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT / "model_comparison.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for row in rows:
        print(row["dataset"], row["feature_set"], row["model"],
              f'MAE={row["mae"]:.4f} RMSE={row["rmse"]:.4f} R2={row["r2"]:.4f}')
    print(metrics_path)


if __name__ == "__main__":
    main()
