"""Train and save a demand model using a dataset selected at runtime."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from demand_model import (
    DEFAULT_DATASET_PATH, MODEL_SIMPLICITY_ORDER, create_approved_demand_artifact,
    load_dataset, load_demand_model, predict_demand,
)
from portable_demand import build_portable_artifact, predict_portable_demand


def verify_portable_parity(artifact: dict, pipeline, frame) -> int:
    """Compare raw and clipped predictions with Joblib on representative intervals."""
    positions = {0, len(frame) - 1}
    positions.update(range(0, len(frame), max(1, len(frame) // 64)))
    for category in frame["category"].unique():
        positions.add(int(frame.index[frame["category"] == category][0]))
    for level in frame["demand"].unique():
        positions.add(int(frame.index[frame["demand"] == level][0]))
    cases = []
    for position in sorted(positions):
        row = frame.iloc[position]
        cases.append(dict(price=float(row["price"]), discount=float(row["discount"]),
                          category=str(row["category"]), stock=int(row["stock"]),
                          remaining_time=float(row["remaining_time"]), day=int(row["day"]),
                          hour=int(row["hour"]), demand_level=str(row["demand"])))
    first = dict(cases[0])
    cases.extend(({**first, "stock": 1}, {**first, "stock": 0},
                  {**first, "remaining_time": 0.0}, {**first, "remaining_time": 0.0, "stock": 0}))
    for inputs in cases:
        expected = predict_demand(pipeline, **inputs)
        actual = predict_portable_demand(artifact, **inputs)
        if (expected["available"] != actual["available"] or expected["reason"] != actual["reason"]):
            raise ValueError("Portable JSON availability differs from the Joblib model.")
        for field in ("raw_prediction", "predicted_units_sold"):
            left, right = expected[field], actual[field]
            if (left is None) != (right is None) or (left is not None and not math.isclose(
                    left, right, rel_tol=1e-10, abs_tol=1e-10)):
                raise ValueError(f"Portable JSON {field} differs from the Joblib model.")
    return len(cases)


def export_portable_model(model_path: Path, dataset_path: Path, *, overwrite: bool = False) -> Path:
    """Verify the dataset and Joblib parity before publishing a portable JSON model."""
    model_path = Path(model_path).resolve()
    dataset_path = Path(dataset_path).resolve()
    metadata_path = model_path.with_name(f"{model_path.stem}_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != metadata["dataset_sha256"]:
        raise ValueError("Dataset SHA-256 does not match the model metadata.")
    pipeline = load_demand_model(model_path)
    artifact = build_portable_artifact(pipeline, metadata)
    frame = load_dataset(dataset_path)
    verify_portable_parity(artifact, pipeline, frame)
    destination = model_path.with_name(f"{model_path.stem}_portable.json")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Portable model already exists: {destination}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".portable-demand-",
                                         suffix=".json", mode="w", encoding="utf-8",
                                         newline="\n", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(artifact, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    """Run scenario-based selection, evaluation and artifact export."""
    parser = argparse.ArgumentParser(description="Train on synthetic sales scenarios.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=Path("models/retrained/demand_model.joblib"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    model_path, metadata_path = create_approved_demand_artifact(
        args.output, overwrite=args.overwrite, dataset_path=args.dataset, random_state=args.seed
    )
    portable_path = export_portable_model(model_path, args.dataset, overwrite=args.overwrite)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    reference_path = model_path.with_name(f"{model_path.stem}_reference_7{model_path.suffix}")
    print(f"Production eight-feature model: {model_path}")
    print(f"Reference seven-feature model: {reference_path}")
    print(f"Shared metadata: {metadata_path}")
    print(f"Verified portable production model: {portable_path}")
    print(f"Dataset SHA-256: {metadata['dataset_sha256']}")
    print(f"Seed: {metadata['random_state']}")
    print("All metrics below use clipped predictions; CV MAE is the mean of grouped fold MAEs.")
    for label in ("seven_features", "eight_features"):
        setup = metadata["feature_setups"][label]
        rule = setup["selection_rule"]
        print(f"\n{label}: selected={setup['selected_model']}; best={rule['best_model']}; "
              f"CV improvement={rule['relative_improvement_over_baseline']:.2%}")
        print(f"{'Model':<25} {'CV MAE':>8} {'CV std':>8} {'CV RMSE':>9} {'CV R2':>8} "
              f"{'Test MAE':>9} {'Test RMSE':>10} {'Test R2':>8}")
        for name in MODEL_SIMPLICITY_ORDER:
            scores = setup["candidate_comparison"][name]
            cv, heldout = scores["cv"], scores["heldout"]
            print(f"{name:<25} {cv['mae']:>8.4f} {cv['mae_std']:>8.4f} "
                  f"{cv['rmse']:>9.4f} {cv['r2']:>8.4f} "
                  f"{heldout['mae']:>9.4f} {heldout['rmse']:>10.4f} {heldout['r2']:>8.4f}")


if __name__ == "__main__":
    main()
