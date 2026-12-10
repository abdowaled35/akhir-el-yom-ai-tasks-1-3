"""Run the approved eight-feature linear demand model from portable JSON."""

import hashlib
import json
import math
import re
from pathlib import Path


RAW_FEATURES = ("price", "discount", "category", "stock", "remaining_time", "day", "hour", "demand_level")
NUMERIC_FEATURES = ("price", "discount", "stock", "remaining_time", "day", "hour", "demand_level")
DEMAND_ENCODING = {"low": 0, "medium": 1, "high": 2}
CATEGORIES = ("bakery", "dairy", "fruits", "meals")
SCHEMA_VERSION = "1.0"


def build_portable_artifact(pipeline, metadata: dict) -> dict:
    """Extract an approved fitted LinearRegression pipeline without importing sklearn here."""
    setup = metadata["feature_setups"]["eight_features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    if setup["selected_model"] != "LinearRegression" or type(model).__name__ != "LinearRegression":
        raise ValueError("Portable JSON export supports only a selected LinearRegression model.")
    categories = [str(value) for value in preprocessor.named_transformers_["categorical"].categories_[0]]
    transformed = [str(value) for value in preprocessor.get_feature_names_out()]
    expected = [f"numeric__{name}" for name in NUMERIC_FEATURES] + [
        f"categorical__category_{name}" for name in categories
    ]
    if (list(preprocessor.feature_names_in_) != list(RAW_FEATURES)
            or setup["feature_names"] != list(RAW_FEATURES)
            or transformed != expected or transformed != setup["transformed_feature_names"]
            or categories != setup["learned_categories"]
            or metadata["feature_encoding"] != DEMAND_ENCODING):
        raise ValueError("The fitted preprocessing order disagrees with the approved metadata.")
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "LinearRegression",
        "dataset_path": metadata["dataset_path"],
        "dataset_sha256": metadata["dataset_sha256"],
        "source_joblib_sha256": setup["model_artifact_sha256"],
        "raw_feature_names": list(RAW_FEATURES),
        "transformed_feature_names": transformed,
        "learned_categories": categories,
        "demand_level_encoding": dict(DEMAND_ENCODING),
        "coefficients": [float(value) for value in model.coef_],
        "intercept": float(model.intercept_),
        "prediction_interval_minutes": 15,
        "clipping_policy": "min(stock, max(0, raw_prediction)); no integer rounding",
        "evaluation_metrics": {"cv": setup["candidate_comparison"]["LinearRegression"]["cv"],
                               "heldout": setup["candidate_comparison"]["LinearRegression"]["heldout"],
                               "metric_prediction_type": "clipped"},
        "selection_rule": setup["selection_rule"],
    }
    validate_portable_artifact(artifact)
    return artifact


def validate_portable_artifact(artifact: dict) -> None:
    """Reject malformed or mismatched portable model data before inference."""
    if not isinstance(artifact, dict) or artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported portable model schema_version.")
    if artifact.get("model_type") != "LinearRegression":
        raise ValueError("Portable model must be LinearRegression.")
    if artifact.get("raw_feature_names") != list(RAW_FEATURES):
        raise ValueError("Portable model raw feature order is invalid.")
    categories = artifact.get("learned_categories")
    if (not isinstance(categories, list) or not categories
            or len(categories) != len(set(categories)) or not set(categories) <= set(CATEGORIES)):
        raise ValueError("Portable model categories are invalid.")
    expected = [f"numeric__{name}" for name in NUMERIC_FEATURES] + [
        f"categorical__category_{name}" for name in categories
    ]
    if artifact.get("transformed_feature_names") != expected:
        raise ValueError("Portable model transformed feature order is invalid.")
    if artifact.get("demand_level_encoding") != DEMAND_ENCODING:
        raise ValueError("Portable model demand encoding is invalid.")
    coefficients = artifact.get("coefficients")
    if (not isinstance(coefficients, list) or len(coefficients) != len(expected)
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in coefficients)):
        raise ValueError("Portable model coefficients are invalid.")
    intercept = artifact.get("intercept")
    if isinstance(intercept, bool) or not isinstance(intercept, (int, float)) or not math.isfinite(intercept):
        raise ValueError("Portable model intercept is invalid.")
    for field in ("dataset_sha256", "source_joblib_sha256"):
        if not isinstance(artifact.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", artifact[field]):
            raise ValueError(f"Portable model {field} is invalid.")
    if not isinstance(artifact.get("dataset_path"), str) or not artifact["dataset_path"]:
        raise ValueError("Portable model dataset_path is invalid.")
    metrics = artifact.get("evaluation_metrics")
    if (artifact.get("prediction_interval_minutes") != 15 or not isinstance(metrics, dict)
            or metrics.get("metric_prediction_type") != "clipped"):
        raise ValueError("Portable model prediction or metric policy is invalid.")


def load_portable_model(path: str | Path) -> dict:
    """Read JSON and reject a stale artifact when its source Joblib is beside it."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        artifact = json.load(stream)
    validate_portable_artifact(artifact)
    if path.stem.endswith("_portable"):
        joblib_path = path.with_name(f"{path.stem.removesuffix('_portable')}.joblib")
        if joblib_path.is_file():
            digest = hashlib.sha256()
            with joblib_path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != artifact["source_joblib_sha256"]:
                raise ValueError("Portable JSON is stale: adjacent Joblib SHA-256 does not match.")
    return artifact


def predict_portable_demand(
    artifact: dict, *, price: float, discount: float, category: str, stock: int,
    remaining_time: float, day: int, hour: int, demand_level: str,
) -> dict:
    """Return raw and stock-clipped expected units for one upcoming 15-minute interval."""
    validate_portable_artifact(artifact)
    for field, value in (("price", price), ("discount", discount), ("remaining_time", remaining_time)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{field} must be a finite number, excluding booleans.")
    if price < 0 or not 0 <= discount <= 1 or remaining_time < 0:
        raise ValueError("price, discount or remaining_time is outside its valid range.")
    for field, value, maximum in (("stock", stock, 2**63 - 1), ("day", day, 6), ("hour", hour, 23)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
            raise ValueError(f"{field} must be an integer from 0 to {maximum}.")
    if not isinstance(category, str) or category not in CATEGORIES:
        raise ValueError("category must be bakery, dairy, fruits or meals.")
    if not isinstance(demand_level, str) or demand_level not in DEMAND_ENCODING:
        raise ValueError("demand_level must be low, medium or high.")
    reason = "expired" if remaining_time == 0 else "out_of_stock" if stock == 0 else None
    if reason:
        return {"raw_prediction": None, "predicted_units_sold": 0.0,
                "prediction_interval_minutes": 15, "available": False, "reason": reason}
    values = (price, discount, stock, remaining_time, day, hour, DEMAND_ENCODING[demand_level])
    vector = [*values, *(int(category == name) for name in artifact["learned_categories"])]
    raw = float(artifact["intercept"] + math.fsum(
        coefficient * value for coefficient, value in zip(artifact["coefficients"], vector)
    ))
    if not math.isfinite(raw):
        raise ValueError("Portable model produced a non-finite prediction.")
    return {"raw_prediction": raw, "predicted_units_sold": min(stock, max(0.0, raw)),
            "prediction_interval_minutes": 15, "available": True, "reason": None}
