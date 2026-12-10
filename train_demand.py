"""Train and save a demand model using a dataset selected at runtime."""

import argparse
import json
from pathlib import Path

from demand_model import (
    DEFAULT_DATASET_PATH, MODEL_SIMPLICITY_ORDER, create_approved_demand_artifact,
)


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
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    reference_path = model_path.with_name(f"{model_path.stem}_reference_7{model_path.suffix}")
    print(f"Production eight-feature model: {model_path}")
    print(f"Reference seven-feature model: {reference_path}")
    print(f"Shared metadata: {metadata_path}")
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
