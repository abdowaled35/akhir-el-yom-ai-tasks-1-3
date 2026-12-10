"""Load, validate, describe and prepare features for synthetic interval sales."""

import csv
import json
import os
import platform
import re
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from math import ceil, isfinite, sqrt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import BaseEstimator, clone, is_regressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted

from sales_simulator import (
    CATEGORY_RANGES, DATASET_COLUMNS, DEMAND_RATES, INTERVAL_MINUTES,
    PRICE_SENSITIVITIES, PRICING_STRATEGIES,
)


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "synthetic_sales.csv"
INTEGER_COLUMNS = ("initial_stock", "stock", "units_sold", "remaining_stock", "waste", "day", "hour")
FLOAT_COLUMNS = (
    "base_price", "total_time", "price", "discount", "min_discount",
    "max_discount", "remaining_time", "price_sensitivity", "revenue",
)
TEXT_COLUMNS = ("scenario_id", "category", "strategy", "demand")
IDENTITY = ["scenario_id", "strategy", "timestamp"]
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
MAX_INT64 = int(np.iinfo(np.int64).max)

FEATURE_COLUMNS = ("price", "discount", "category", "stock", "remaining_time", "day", "hour")
FEATURE_COLUMNS_8 = (*FEATURE_COLUMNS, "demand_level")
DEMAND_LEVEL_ENCODING = {"low": 0, "medium": 1, "high": 2}
TARGET_COLUMN = "units_sold"
GROUP_COLUMN = "scenario_id"
NUMERIC_FEATURES = ("price", "discount", "stock", "remaining_time", "day", "hour")
NUMERIC_FEATURES_8 = (*NUMERIC_FEATURES, "demand_level")
CATEGORICAL_FEATURES = ("category",)
DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 5
MIN_CV_MAE_IMPROVEMENT = 0.02
MODEL_SIMPLICITY_ORDER = (
    "DummyRegressor", "LinearRegression", "DecisionTreeRegressor", "RandomForestRegressor"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "demand_model.joblib"
MODEL_METADATA_SCHEMA_VERSION = "1.0"
MODEL_BUNDLE_SCHEMA_VERSION = "2.0"
@dataclass(frozen=True)
class ScenarioSplit:
    """Aligned partitions with original row positions and reproducible configuration."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series
    groups_test: pd.Series
    train_indices: np.ndarray
    test_indices: np.ndarray
    test_size: float
    random_state: int


def _parse_integer(token: str) -> int:
    """Parse an integer exactly, including integral decimal forms such as 2.0."""
    try:
        number = Decimal(token)
    except InvalidOperation as error:
        raise ValueError(f"Invalid integer {token!r}.") from error
    if not number.is_finite() or not 0 <= number <= MAX_INT64 or number != number.to_integral_value():
        raise ValueError(f"Expected a nonnegative int64 quantity, got {token!r}.")
    return int(number)


def _require_rows(valid: pd.Series | np.ndarray, frame: pd.DataFrame, message: str) -> None:
    """Report the first row that violates a validation rule."""
    invalid = np.flatnonzero(~np.asarray(valid, dtype=bool))
    if invalid.size:
        raise ValueError(f"{message} (row index {frame.index[invalid[0]]}).")


def _check_schema(columns: Iterable[str]) -> None:
    if tuple(columns) != DATASET_COLUMNS:
        raise ValueError(f"Expected the ordered columns {DATASET_COLUMNS}, got {tuple(columns)}.")


def _check_missing(frame: pd.DataFrame) -> None:
    missing = frame.isna().any()
    if missing.any():
        raise ValueError(f"Missing required values in {', '.join(frame.columns[missing])}.")


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Read the approved CSV in its original order and validate it without repairing rows."""
    source = DEFAULT_DATASET_PATH if path is None else Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")
    with source.open(encoding="utf-8", newline="") as stream:
        # Check widths before read_csv can infer an index or discard surplus fields.
        records = csv.reader(stream, strict=True)
        _check_schema(next(records, ()))
        for record in records:
            if len(record) != len(DATASET_COLUMNS):
                raise ValueError(f"Wrong number of fields at CSV line {records.line_num}: {len(record)}.")
        stream.seek(0)
        frame = pd.read_csv(stream, engine="python", dtype="string", index_col=False,
                            keep_default_na=False, na_values=[""], skip_blank_lines=False)

    _check_missing(frame)
    for field in INTEGER_COLUMNS:
        try:
            frame[field] = frame[field].map(_parse_integer).astype("int64")
        except ValueError as error:
            raise ValueError(f"{field}: {error}") from error
    for field in FLOAT_COLUMNS:
        try:
            frame[field] = frame[field].astype("float64")
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Invalid numeric value in {field}: {error}") from error
    stamps = frame["timestamp"]
    _require_rows(stamps.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"),
                  frame, "timestamp must use YYYY-MM-DDTHH:MM:SSZ")
    try:
        frame["timestamp"] = pd.to_datetime(stamps, format=UTC_FORMAT, errors="raise", utc=True)
    except ValueError as error:
        raise ValueError(f"Invalid timestamp: {error}") from error
    _require_rows(frame["timestamp"].dt.strftime(UTC_FORMAT).eq(stamps), frame, "Invalid UTC calendar time")
    validate_dataset(frame)
    return frame


def validate_dataset(frame: pd.DataFrame) -> None:
    """Check the typed schema, unique observations, selling window and interval accounting."""
    _check_schema(frame.columns)
    if frame.empty:
        raise ValueError("The dataset has no observations.")
    _check_missing(frame)
    for field in TEXT_COLUMNS:
        if not pd.api.types.is_string_dtype(frame[field]):
            raise ValueError(f"{field} must contain text.")
        _require_rows(frame[field].str.strip().ne(""), frame, f"Empty {field}")
    for field in INTEGER_COLUMNS:
        if not pd.api.types.is_integer_dtype(frame[field].dtype):
            raise ValueError(f"{field} must have an integer dtype.")
        _require_rows(frame[field].ge(0), frame, f"Negative {field}")
    for field in FLOAT_COLUMNS:
        if not pd.api.types.is_float_dtype(frame[field].dtype):
            raise ValueError(f"{field} must have a floating-point dtype.")
        _require_rows(np.isfinite(frame[field]), frame, f"Non-finite {field}")

    stamps = frame["timestamp"]
    if not isinstance(stamps.dtype, pd.DatetimeTZDtype) or str(stamps.dt.tz) != "UTC":
        raise ValueError("timestamp must contain timezone-aware UTC datetime values.")
    _require_rows(~frame.duplicated(), frame, "Duplicate complete row")
    _require_rows(~frame.duplicated(IDENTITY), frame, "Duplicate observation identity")
    for field, allowed in (("category", CATEGORY_RANGES), ("strategy", PRICING_STRATEGIES),
                           ("demand", DEMAND_RATES), ("price_sensitivity", PRICE_SENSITIVITIES)):
        _require_rows(frame[field].isin(allowed), frame, f"Unsupported {field}")
    _require_rows(stamps.eq(stamps.dt.floor(f"{INTERVAL_MINUTES}min")), frame, "Off-grid timestamp")
    _require_rows(frame["day"].eq(stamps.dt.day_of_week) & frame["hour"].eq(stamps.dt.hour),
                  frame, "day or hour disagrees with UTC timestamp")
    hours = INTERVAL_MINUTES / 60
    total, remaining = frame["total_time"], frame["remaining_time"]
    _require_rows((remaining > 0) & (remaining <= total) & (remaining % hours == 0) & (total % hours == 0),
                  frame, "Invalid total_time or remaining_time")

    base, price, discount = frame["base_price"], frame["price"], frame["discount"]
    low, high = frame["min_discount"], frame["max_discount"]
    _require_rows((0 <= low) & (low <= discount) & (discount <= high) & (high <= 1),
                  frame, "Discount outside merchant limits")
    _require_rows((base > 0) & (price >= 0), frame, "Invalid base_price or price")
    # A bounded discount and its corresponding price also enforce the merchant price range.
    _require_rows(np.isclose(price, base * (1 - discount), rtol=1e-12, atol=1e-12),
                  frame, "price disagrees with base_price and merchant discount")
    stock, sold = frame["stock"], frame["units_sold"]
    closing, waste = frame["remaining_stock"], frame["waste"]
    _require_rows((stock > 0) & (stock <= frame["initial_stock"]) & (sold <= stock),
                  frame, "Invalid opening stock or units_sold")
    # Subtract bounded quantities so addition cannot wrap around the int64 limit.
    left = stock - sold
    _require_rows((closing <= left) & waste.eq(left - closing), frame, "Stock conservation failed")
    _require_rows(((remaining == hours) | (waste == 0)) & ((remaining != hours) | (closing == 0)),
                  frame, "Waste or remaining_stock inconsistent with expiry")
    _require_rows((frame["revenue"] >= 0) & np.isclose(frame["revenue"], price * sold, rtol=1e-12, atol=1e-12),
                  frame, "revenue disagrees with price times units_sold")


def prepare_features(
    frame: pd.DataFrame, *, include_demand_level: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prepare the official seven features or the optional eight-feature experiment."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("frame must be a pandas DataFrame with the complete observation schema.")
    validate_dataset(frame)
    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    if include_demand_level:
        features["demand_level"] = frame["demand"].map(DEMAND_LEVEL_ENCODING).astype("int64")
    return (
        features,
        frame[TARGET_COLUMN].copy(),
        frame[GROUP_COLUMN].copy(),
    )


def split_by_scenario(
    frame: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    *, include_demand_level: bool = False,
) -> ScenarioSplit:
    """Keep each entire scenario in one partition without fitting preprocessing or a model."""
    X, y, groups = prepare_features(frame, include_demand_level=include_demand_level)
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not 0 < test_size < 1:
        raise ValueError("test_size must be a finite fraction strictly between zero and one.")
    if isinstance(random_state, bool) or not isinstance(random_state, int) or not 0 <= random_state < 2**32:
        raise ValueError("random_state must be an integer between 0 and 2**32 - 1.")
    scenario_count = groups.nunique()
    if scenario_count < 2:
        raise ValueError("At least two distinct scenarios are required for splitting.")
    if ceil(scenario_count * test_size) >= scenario_count:
        raise ValueError("test_size leaves no training scenarios. Use a smaller fraction or more scenarios.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_indices, test_indices = next(splitter.split(X, y, groups=groups))
    train_indices, test_indices = np.sort(train_indices), np.sort(test_indices)
    return ScenarioSplit(
        X_train=X.iloc[train_indices].copy(),
        X_test=X.iloc[test_indices].copy(),
        y_train=y.iloc[train_indices].copy(),
        y_test=y.iloc[test_indices].copy(),
        groups_train=groups.iloc[train_indices].copy(),
        groups_test=groups.iloc[test_indices].copy(),
        train_indices=train_indices,
        test_indices=test_indices,
        test_size=float(test_size),
        random_state=random_state,
    )


def print_split_report(split_result: ScenarioSplit, frame: pd.DataFrame) -> None:
    """Describe a split using its original frame for pricing-strategy metadata."""
    print(f"Scenario split: test_size={split_result.test_size}, random_state={split_result.random_state}")
    partitions = (
        ("Training", split_result.X_train, split_result.y_train, split_result.groups_train, split_result.train_indices),
        ("Testing", split_result.X_test, split_result.y_test, split_result.groups_test, split_result.test_indices),
    )
    total = len(split_result.train_indices) + len(split_result.test_indices)
    for name, X, y, groups, indices in partitions:
        metadata = frame.iloc[indices]
        if not metadata[GROUP_COLUMN].equals(groups):
            raise ValueError("frame must match the original observations used to create this split.")
        scenarios = sorted(groups.unique())
        trajectories = metadata[[GROUP_COLUMN, "strategy"]].drop_duplicates().shape[0]
        membership = sha256("\n".join(scenarios).encode("utf-8")).hexdigest()
        print(f"\n{name}: {len(X):,} observations ({len(X) / total:.4%}), "
              f"{len(scenarios)} scenarios, {trajectories} pricing trajectories")
        print(f"X={X.shape}, y={y.shape}, groups={groups.shape}, zero-sales={y.eq(0).sum():,}")
        print(f"Categories: {sorted(X['category'].unique())}")
        print(f"Strategies: {sorted(metadata['strategy'].unique())}")
        print(f"Example scenarios: {scenarios[:5]}")
        print(f"Membership SHA-256 (sorted IDs joined by LF, no trailing LF): {membership}")
    group_overlap = set(split_result.groups_train) & set(split_result.groups_test)
    row_overlap = np.intersect1d(split_result.train_indices, split_result.test_indices)
    print(f"\nOverlapping scenarios: {len(group_overlap)}, overlapping row positions: {len(row_overlap)}")


def build_preprocessor(*, include_demand_level: bool = False) -> ColumnTransformer:
    """Return a fresh preprocessor to fit on training data after scenario-based splitting."""
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", list(NUMERIC_FEATURES_8 if include_demand_level else NUMERIC_FEATURES)),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_model_pipeline(estimator: BaseEstimator, *, include_demand_level: bool = False) -> Pipeline:
    """Create fresh preprocessing and an unfitted clone of the supplied regression estimator."""
    if not isinstance(estimator, BaseEstimator) or not is_regressor(estimator):
        raise ValueError("estimator must be a Scikit-learn regression estimator instance.")
    if not callable(getattr(estimator, "fit", None)) or not callable(getattr(estimator, "predict", None)):
        raise ValueError("estimator must provide fit() and predict() methods.")
    return Pipeline([
        ("preprocessor", build_preprocessor(include_demand_level=include_demand_level)),
        ("model", clone(estimator)),
    ])


@dataclass(frozen=True)
class FoldValidationResult:
    """Sizes and raw/clipped losses for one training-only validation fold."""

    fold: int
    training_rows: int
    validation_rows: int
    training_scenarios: int
    validation_scenarios: int
    raw_metrics: dict[str, float]
    clipped_metrics: dict[str, float]


@dataclass(frozen=True)
class ModelValidationResult:
    """Out-of-fold predictions aligned to the input training rows, without fitted models."""

    model_name: str
    parameters: dict
    folds: tuple[FoldValidationResult, ...]
    raw_predictions: pd.Series
    clipped_predictions: pd.Series
    raw_metrics: dict[str, float]
    clipped_metrics: dict[str, float]
    fold_summary: pd.DataFrame
    below_zero: int
    above_stock: int
    changed_by_clipping: int


@dataclass(frozen=True)
class ModelSelectionResult:
    """Validation results and the noise-aware training-only model choice."""

    results: dict[str, ModelValidationResult]
    selected_model: str
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    cv_mae_stats: dict[str, dict[str, float]]
    selection_rule: dict[str, object]


def build_candidate_models(
    include_tree: bool = False, include_forest: bool = False, random_state: int = DEFAULT_RANDOM_STATE
) -> dict[str, BaseEstimator]:
    """Return fresh candidates, each wrapped by build_model_pipeline() during validation."""
    candidates = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
    }
    if include_tree:
        candidates["DecisionTreeRegressor"] = DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=20, random_state=random_state
        )
    if include_forest:
        candidates["RandomForestRegressor"] = RandomForestRegressor(
            n_estimators=120, max_depth=8, min_samples_leaf=20, random_state=random_state, n_jobs=1
        )
    return candidates


def _numeric_vector(values, field: str) -> np.ndarray:
    """Require a nonempty finite real vector, rejecting booleans before numeric conversion."""
    if not isinstance(values, (list, tuple, np.ndarray, pd.Series)):
        raise ValueError(f"{field} must be a one-dimensional numeric array.")
    objects = np.asarray(values, dtype=object)
    if objects.ndim != 1 or objects.size == 0:
        raise ValueError(f"{field} must be a nonempty one-dimensional array.")
    for value in objects:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{field} must contain real numbers, excluding booleans.")
    try:
        vector = np.asarray(values, dtype=float)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{field} values must fit in finite floats.") from error
    if not np.isfinite(vector).all():
        raise ValueError(f"{field} must contain only finite values.")
    return vector


def _aligned_vectors(first, second, first_name: str, second_name: str) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(first, pd.Series) and isinstance(second, pd.Series) and not first.index.equals(second.index):
        raise ValueError(f"{first_name} and {second_name} must have aligned indices.")
    a, b = _numeric_vector(first, first_name), _numeric_vector(second, second_name)
    if len(a) != len(b):
        raise ValueError(f"{first_name} and {second_name} must have equal lengths.")
    return a, b


def clip_predictions(predictions, stock) -> np.ndarray:
    """Bound expected sales by zero and opening stock, preserving fractional predictions."""
    predictions, stock = _aligned_vectors(predictions, stock, "predictions", "stock")
    if (stock < 0).any():
        raise ValueError("stock must be nonnegative.")
    return np.clip(predictions, 0, stock)


def calculate_regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return finite MAE and RMSE for aligned observations without rounding or filtering."""
    truth, predicted = _aligned_vectors(y_true, y_pred, "y_true", "y_pred")
    try:
        with np.errstate(over="raise", invalid="raise"):
            metrics = {
                "mae": float(mean_absolute_error(truth, predicted)),
                "rmse": float(root_mean_squared_error(truth, predicted)),
            }
    except FloatingPointError as error:
        raise ValueError("Calculated regression metrics exceed the finite float range.") from error
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Calculated regression metrics must be finite.")
    return metrics


def _validate_cv_inputs(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> None:
    if not isinstance(X, pd.DataFrame) or tuple(X.columns) not in (FEATURE_COLUMNS, FEATURE_COLUMNS_8):
        raise ValueError("X must contain the seven official features or those features plus demand_level in order.")
    if not isinstance(y, pd.Series) or not isinstance(groups, pd.Series):
        raise ValueError("y and groups must be pandas Series.")
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("X, y and groups must have identical row indices.")
    if y.name != TARGET_COLUMN or groups.name != GROUP_COLUMN:
        raise ValueError("y must be units_sold and groups must be scenario_id.")
    for field in (NUMERIC_FEATURES_8 if "demand_level" in X else NUMERIC_FEATURES):
        _numeric_vector(X[field], field)
    if "demand_level" in X and (
        not pd.api.types.is_integer_dtype(X["demand_level"].dtype)
        or not X["demand_level"].isin(DEMAND_LEVEL_ENCODING.values()).all()
    ):
        raise ValueError("demand_level must be encoded as integer 0, 1, or 2.")
    if not X["category"].isin(CATEGORY_RANGES).all():
        raise ValueError("X contains unsupported product categories.")
    if not pd.api.types.is_string_dtype(groups) or groups.isna().any() or groups.str.strip().eq("").any():
        raise ValueError("groups must contain nonempty scenario IDs.")
    target = _numeric_vector(y, "y")
    if (target < 0).any() or (target != np.floor(target)).any() or (target > X["stock"].to_numpy()).any():
        raise ValueError("y must contain nonnegative integer sales not exceeding stock.")
    if (X["stock"] < 0).any():
        raise ValueError("stock must be nonnegative.")


def _validate_folds(folds, groups: pd.Series) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Reject incomplete, overlapping or leaking folds before fitting any candidate."""
    if not isinstance(folds, (list, tuple)) or len(folds) < 2:
        raise ValueError("folds must be a reusable list or tuple of at least two folds.")
    size = len(groups)
    coverage = np.zeros(size, dtype=int)
    checked = []
    for pair in folds:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Each fold must contain training and validation row positions.")
        positions = []
        for values in pair:
            numeric = _numeric_vector(values, "fold indices")
            if (numeric < 0).any() or (numeric >= size).any() or (numeric != np.floor(numeric)).any():
                raise ValueError("Fold indices must be valid integer row positions.")
            positions.append(numeric.astype(np.intp))
        training, validation = positions
        if not np.array_equal(np.sort(np.concatenate(positions)), np.arange(size)):
            raise ValueError("Each fold must partition all input rows exactly once.")
        if set(groups.iloc[training]) & set(groups.iloc[validation]):
            raise ValueError("Fold training and validation scenarios must be disjoint.")
        coverage[validation] += 1
        checked.append((training, validation))
    if not (coverage == 1).all():
        raise ValueError("Every observation must appear in validation exactly once across folds.")
    return tuple(checked)


def build_grouped_folds(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = DEFAULT_CV_FOLDS
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Materialize deterministic GroupKFold positions using only the supplied training data."""
    _validate_cv_inputs(X, y, groups)
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or not 2 <= n_splits <= groups.nunique():
        raise ValueError("n_splits must be an integer between two and the number of training scenarios.")
    folds = tuple(GroupKFold(n_splits=n_splits).split(X, y, groups=groups))
    return _validate_folds(folds, groups)


def cross_validate_model(
    estimator: BaseEstimator, X: pd.DataFrame, y: pd.Series, groups: pd.Series, folds
) -> ModelValidationResult:
    """Fit fresh pipelines within training-only folds and return aligned out-of-fold results."""
    _validate_cv_inputs(X, y, groups)
    folds = _validate_folds(folds, groups)
    raw = np.full(len(X), np.nan)
    clipped = np.full(len(X), np.nan)
    fold_results = []
    for number, (training, validation) in enumerate(folds, start=1):
        pipeline = build_model_pipeline(estimator, include_demand_level="demand_level" in X)
        pipeline.fit(X.iloc[training], y.iloc[training])
        predictions = _numeric_vector(pipeline.predict(X.iloc[validation]), "predictions")
        bounded = clip_predictions(predictions, X.iloc[validation]["stock"].to_numpy())
        raw[validation], clipped[validation] = predictions, bounded
        fold_results.append(FoldValidationResult(
            fold=number, training_rows=len(training), validation_rows=len(validation),
            training_scenarios=groups.iloc[training].nunique(),
            validation_scenarios=groups.iloc[validation].nunique(),
            raw_metrics=calculate_regression_metrics(y.iloc[validation], predictions),
            clipped_metrics=calculate_regression_metrics(y.iloc[validation], bounded),
        ))
    values = pd.DataFrame([
        {f"{kind}_{metric}": value
         for kind, metrics in (("raw", result.raw_metrics), ("clipped", result.clipped_metrics))
         for metric, value in metrics.items()}
        for result in fold_results
    ])
    summary = pd.DataFrame({"mean": values.mean(), "std": values.std(ddof=0)})
    return ModelValidationResult(
        model_name=type(estimator).__name__, parameters=estimator.get_params(deep=False),
        folds=tuple(fold_results),
        raw_predictions=pd.Series(raw, index=X.index, name="raw_prediction"),
        clipped_predictions=pd.Series(clipped, index=X.index, name="clipped_prediction"),
        raw_metrics=calculate_regression_metrics(y, raw),
        clipped_metrics=calculate_regression_metrics(y, clipped),
        fold_summary=summary,
        below_zero=int((raw < 0).sum()), above_stock=int((raw > X["stock"].to_numpy()).sum()),
        changed_by_clipping=int((raw != clipped).sum()),
    )


def select_model_by_fold_mae(
    fold_mae: dict[str, list[float]],
) -> tuple[str, dict[str, dict[str, float]], dict[str, object]]:
    """Apply a two-percent gate, then the one-standard-error simplicity rule."""
    if set(fold_mae) != set(MODEL_SIMPLICITY_ORDER):
        raise ValueError("fold_mae must contain the baseline and all three candidate models.")
    fold_count = len(fold_mae["DummyRegressor"])
    if fold_count < 2:
        raise ValueError("fold_mae must contain at least two folds per model.")
    stats = {}
    for name in MODEL_SIMPLICITY_ORDER:
        values = _numeric_vector(fold_mae[name], f"{name} fold MAE")
        if len(values) != fold_count or (values < 0).any():
            raise ValueError("Fold MAE values must be nonnegative and aligned across models.")
        standard_deviation = float(values.std(ddof=1))
        stats[name] = {
            "mean": float(values.mean()), "std": standard_deviation,
            "standard_error": standard_deviation / sqrt(fold_count),
        }

    best = min(MODEL_SIMPLICITY_ORDER, key=lambda name: stats[name]["mean"])
    baseline_mae = stats["DummyRegressor"]["mean"]
    best_mae = stats[best]["mean"]
    improvement = (baseline_mae - best_mae) / baseline_mae if baseline_mae > 0 else 0.0
    one_se_limit = best_mae + stats[best]["standard_error"]
    eligible = [name for name in MODEL_SIMPLICITY_ORDER if stats[name]["mean"] <= one_se_limit]
    selected = eligible[0] if improvement >= MIN_CV_MAE_IMPROVEMENT else "DummyRegressor"
    rule = {
        "name": "two_percent_gate_then_one_standard_error",
        "metric": "mean clipped MAE across grouped training folds",
        "std_definition": "sample standard deviation across folds (ddof=1)",
        "standard_error_definition": "best model's fold MAE std / sqrt(number of folds)",
        "fold_count": fold_count,
        "minimum_relative_improvement": MIN_CV_MAE_IMPROVEMENT,
        "best_model": best,
        "best_cv_mae": best_mae,
        "best_standard_error": stats[best]["standard_error"],
        "one_se_limit": one_se_limit,
        "relative_improvement_over_baseline": improvement,
        "eligible_by_one_se": eligible,
        "simplicity_order": list(MODEL_SIMPLICITY_ORDER),
        "selected_model": selected,
    }
    return selected, stats, rule


def run_model_selection(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ModelSelectionResult:
    """Compare all candidates on the same grouped training folds and select conservatively."""
    folds = build_grouped_folds(X, y, groups)
    candidates = build_candidate_models(include_tree=True, include_forest=True, random_state=random_state)
    results = {name: cross_validate_model(model, X, y, groups, folds) for name, model in candidates.items()}
    fold_mae = {
        name: [fold.clipped_metrics["mae"] for fold in result.folds]
        for name, result in results.items()
    }
    selected, stats, rule = select_model_by_fold_mae(fold_mae)
    return ModelSelectionResult(
        results=results, selected_model=selected, folds=folds,
        cv_mae_stats=stats, selection_rule=rule,
    )


def print_model_selection_report(selection: ModelSelectionResult) -> None:
    """Report training-only CV, population fold deviations and pooled OOF losses separately."""
    print("Training-only grouped cross-validation on synthetic sales; held-out test is reserved.")
    for name, result in selection.results.items():
        print(f"\n{name}: {result.parameters}")
        rows = [{
            "fold": f.fold, "train_rows": f.training_rows, "validation_rows": f.validation_rows,
            "train_scenarios": f.training_scenarios, "validation_scenarios": f.validation_scenarios,
            "raw_mae": f.raw_metrics["mae"], "raw_rmse": f.raw_metrics["rmse"],
            "clipped_mae": f.clipped_metrics["mae"], "clipped_rmse": f.clipped_metrics["rmse"],
        } for f in result.folds]
        print(pd.DataFrame(rows).to_string(index=False))
        print("Scenario separation and complete OOF coverage verified before fitting.")
        print(f"Fold mean/std (ddof=0):\n{result.fold_summary.to_string()}")
        print(f"Pooled OOF raw: {result.raw_metrics}; clipped: {result.clipped_metrics}")
        print(f"Below zero: {result.below_zero}; above stock: {result.above_stock}; "
              f"changed by clipping: {result.changed_by_clipping}")
    comparison = pd.DataFrame([{
        "candidate": name,
        **{f"oof_raw_{key}": value for key, value in result.raw_metrics.items()},
        **{f"oof_clipped_{key}": value for key, value in result.clipped_metrics.items()},
        **{f"{key}_{stat}": value for key, row in result.fold_summary.iterrows()
           for stat, value in row.items()},
    } for name, result in selection.results.items()])
    print(f"\nCandidate comparison:\n{comparison.to_string(index=False)}")
    baseline = selection.results["DummyRegressor"]
    for name, result in selection.results.items():
        if name == "DummyRegressor":
            continue
        improvement = {
            metric: 100 * (baseline.clipped_metrics[metric] - result.clipped_metrics[metric])
            / baseline.clipped_metrics[metric] if baseline.clipped_metrics[metric] else None
            for metric in ("mae", "rmse")
        }
        print(f"{name} improvement over baseline, pooled clipped (%): {improvement}")
        if not all(result.clipped_metrics[key] < baseline.clipped_metrics[key] for key in ("mae", "rmse")):
            print(f"{name} did not improve both pooled clipped metrics over the baseline.")
    print("Fold MAE mean, sample std and standard error:")
    print(pd.DataFrame.from_dict(selection.cv_mae_stats, orient="index").to_string())
    print(f"Selection rule: {selection.selection_rule}")
    print(f"Selected model: {selection.selected_model}.")
    print("The selected configuration is ready for final training in Step 6. "
          "Stored results contain OOF predictions and metrics.")


@dataclass(frozen=True)
class TrainingResult:
    """Fitted training-only pipelines and their in-sample diagnostics."""

    model_pipeline: Pipeline
    baseline_pipeline: Pipeline
    selected_model: str
    baseline_model: str
    observation_count: int
    scenario_count: int | None
    target_mean: float
    feature_names: tuple[str, ...]
    transformed_feature_names: tuple[str, ...]
    learned_categories: tuple[str, ...]
    transformed_shape: tuple[int, int]
    training_predictions: pd.DataFrame
    training_metrics: dict[str, dict[str, dict[str, float]]]
    clipping_counts: dict[str, dict[str, int]]
    examples: pd.DataFrame


def _validate_training_inputs(
    X_train: pd.DataFrame, y_train: pd.Series, groups_train: pd.Series | None = None
) -> None:
    """Require aligned, valid active observations for final training."""
    if not isinstance(X_train, pd.DataFrame) or tuple(X_train.columns) not in (FEATURE_COLUMNS, FEATURE_COLUMNS_8):
        raise ValueError("X_train must contain the seven official features or those features plus demand_level in order.")
    if X_train.empty:
        raise ValueError("X_train must contain at least one observation.")
    if not isinstance(y_train, pd.Series) or y_train.name != TARGET_COLUMN:
        raise ValueError("y_train must be a pandas Series named units_sold.")
    if len(X_train) != len(y_train) or not X_train.index.equals(y_train.index):
        raise ValueError("X_train and y_train must have equal lengths and aligned indices.")
    if groups_train is not None:
        if not isinstance(groups_train, pd.Series) or groups_train.name != GROUP_COLUMN:
            raise ValueError("groups_train must be a pandas Series named scenario_id.")
        if len(X_train) != len(groups_train) or not X_train.index.equals(groups_train.index):
            raise ValueError("X_train and groups_train must have equal lengths and aligned indices.")
        if not groups_train.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError("groups_train must contain nonempty scenario IDs.")

    numeric_fields = NUMERIC_FEATURES_8 if "demand_level" in X_train else NUMERIC_FEATURES
    numeric = {field: _numeric_vector(X_train[field], field) for field in numeric_fields}
    if "demand_level" in X_train and (
        not pd.api.types.is_integer_dtype(X_train["demand_level"].dtype)
        or not X_train["demand_level"].isin(DEMAND_LEVEL_ENCODING.values()).all()
    ):
        raise ValueError("demand_level must be encoded as integer 0, 1, or 2.")
    if (numeric["price"] < 0).any():
        raise ValueError("price must be nonnegative.")
    if ((numeric["discount"] < 0) | (numeric["discount"] > 1)).any():
        raise ValueError("discount must be between zero and one.")
    if not X_train["category"].isin(CATEGORY_RANGES).all():
        raise ValueError("category must be one of the approved product categories.")
    for field in ("stock", "day", "hour"):
        if not pd.api.types.is_integer_dtype(X_train[field].dtype):
            raise ValueError(f"{field} must have an integer dtype.")
    if (numeric["stock"] <= 0).any():
        raise ValueError("stock must be a positive integer for active observations.")
    if (numeric["remaining_time"] <= 0).any() or (
        numeric["remaining_time"] % (INTERVAL_MINUTES / 60) != 0
    ).any():
        raise ValueError("remaining_time must be positive and on the 15-minute grid.")
    if ((numeric["day"] < 0) | (numeric["day"] > 6)).any():
        raise ValueError("day must be an integer from zero through six.")
    if ((numeric["hour"] < 0) | (numeric["hour"] > 23)).any():
        raise ValueError("hour must be an integer from zero through 23.")
    if not pd.api.types.is_integer_dtype(y_train.dtype):
        raise ValueError("y_train must contain integer units_sold values.")
    target = _numeric_vector(y_train, "y_train")
    if (target < 0).any() or (y_train.to_numpy() > X_train["stock"].to_numpy()).any():
        raise ValueError("y_train must contain nonnegative units_sold values not exceeding stock.")


def train_final_model(
    X_train: pd.DataFrame, y_train: pd.Series, model_name: str = "LinearRegression",
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Pipeline:
    """Fit a selected regressor on validated training rows."""
    _validate_training_inputs(X_train, y_train)
    candidates = build_candidate_models(include_tree=True, include_forest=True, random_state=random_state)
    if model_name not in candidates:
        raise ValueError("model_name must be DummyRegressor, LinearRegression, DecisionTreeRegressor, or RandomForestRegressor.")
    pipeline = build_model_pipeline(candidates[model_name], include_demand_level="demand_level" in X_train)
    pipeline.fit(X_train, y_train)
    return pipeline


def train_final_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit a fresh mean DummyRegressor pipeline on the same kind of training rows."""
    _validate_training_inputs(X_train, y_train)
    pipeline = build_model_pipeline(
        build_candidate_models()["DummyRegressor"], include_demand_level="demand_level" in X_train
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def train_final_models(
    X_train: pd.DataFrame, y_train: pd.Series, groups_train: pd.Series | None = None,
    *, selected_model: str = "LinearRegression", random_state: int = DEFAULT_RANDOM_STATE,
) -> TrainingResult:
    """Fit independent final pipelines and summarize training-only predictions."""
    _validate_training_inputs(X_train, y_train, groups_train)
    model_pipeline = train_final_model(X_train, y_train, selected_model, random_state)
    baseline_pipeline = train_final_baseline(X_train, y_train)
    for pipeline in (model_pipeline, baseline_pipeline):
        check_is_fitted(pipeline)
        check_is_fitted(pipeline.named_steps["preprocessor"])
        check_is_fitted(pipeline.named_steps["model"])

    preprocessor = model_pipeline.named_steps["preprocessor"]
    learned_categories = tuple(preprocessor.named_transformers_["categorical"].categories_[0])
    transformed_feature_names = tuple(preprocessor.get_feature_names_out())
    transformed_shape = preprocessor.transform(X_train).shape
    baseline_preprocessor = baseline_pipeline.named_steps["preprocessor"]
    if (tuple(baseline_preprocessor.get_feature_names_out()) != transformed_feature_names
            or tuple(baseline_preprocessor.named_transformers_["categorical"].categories_[0]) != learned_categories):
        raise RuntimeError("The two fitted preprocessors disagree on their learned features.")

    _validate_approved_pipeline(model_pipeline)
    target_mean = float(y_train.mean())
    baseline_constant = float(np.ravel(baseline_pipeline.named_steps["model"].constant_)[0])
    if not np.isclose(baseline_constant, target_mean, rtol=1e-12, atol=1e-12):
        raise RuntimeError("The baseline constant disagrees with the training target mean.")

    predictions = pd.DataFrame(index=X_train.index)
    predictions["actual_units_sold"] = y_train.to_numpy()
    metrics = {}
    clipping_counts = {}
    pipelines = {selected_model: model_pipeline, "DummyRegressor": baseline_pipeline}
    for name, pipeline in pipelines.items():
        raw = _numeric_vector(pipeline.predict(X_train), f"{name} training predictions")
        if raw.shape != (len(X_train),):
            raise ValueError(f"{name} must return one prediction per training observation.")
        if name == "DummyRegressor" and not np.allclose(raw, baseline_constant, rtol=1e-12, atol=1e-12):
            raise RuntimeError("The baseline raw predictions must be constant.")
        clipped = clip_predictions(raw, X_train["stock"].to_numpy())
        predictions[f"{name}_raw"] = raw
        predictions[f"{name}_clipped"] = clipped
        metrics[name] = {
            "raw": calculate_regression_metrics(y_train, raw),
            "clipped": calculate_regression_metrics(y_train, clipped),
        }
        clipping_counts[name] = {
            "below_zero": int((raw < 0).sum()),
            "above_stock": int((raw > X_train["stock"].to_numpy()).sum()),
            "changed": int((raw != clipped).sum()),
        }

    example_positions = np.linspace(0, len(X_train) - 1, min(5, len(X_train)), dtype=int)
    examples = X_train.iloc[example_positions].copy()
    for field in predictions:
        examples[field] = predictions[field].iloc[example_positions].to_numpy()
    return TrainingResult(
        model_pipeline=model_pipeline, baseline_pipeline=baseline_pipeline,
        selected_model=selected_model, baseline_model="DummyRegressor",
        observation_count=len(X_train),
        scenario_count=groups_train.nunique() if groups_train is not None else None,
        target_mean=target_mean, feature_names=tuple(X_train.columns),
        transformed_feature_names=transformed_feature_names,
        learned_categories=learned_categories, transformed_shape=transformed_shape,
        training_predictions=predictions, training_metrics=metrics,
        clipping_counts=clipping_counts, examples=examples,
    )


def print_training_report(
    result: TrainingResult, *, selection: ModelSelectionResult | None = None,
    reproducibility: dict[str, object] | None = None,
    invalid_input_checks: dict[str, bool] | None = None,
) -> None:
    """Print final-fit facts, optional verification, and separate evaluation stages."""
    model = result.model_pipeline.named_steps["model"]
    baseline = result.baseline_pipeline.named_steps["model"]
    preprocessor = result.model_pipeline.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["categorical"]
    print("Step 6 final training on synthetic data; held-out testing is reserved for Step 7.")
    print(f"Selected: {result.selected_model}; baseline: {result.baseline_model}(strategy={baseline.strategy!r})")
    print(f"Training observations: {result.observation_count}; scenarios: {result.scenario_count}; "
          f"target mean: {result.target_mean:.12g}")
    print(f"Original features: {result.feature_names}")
    print(f"Preprocessing: numeric={preprocessor.transformers_[0][2]}, "
          f"category={preprocessor.transformers_[1][2]}, remainder={preprocessor.remainder!r}, "
          f"handle_unknown={encoder.handle_unknown!r}, sparse_output={encoder.sparse_output}")
    print(f"Learned categories: {result.learned_categories}; transformed shape: {result.transformed_shape}")
    if hasattr(model, "coef_"):
        print(f"Intercept: {model.intercept_:.12g}; coefficients:")
        for feature, coefficient in zip(result.transformed_feature_names, model.coef_):
            print(f"  {feature}: {coefficient:.12g}")
        if hasattr(model, "rank_"):
            print(f"Design rank: {model.rank_}; transformed features: {model.n_features_in_}")
        if hasattr(model, "singular_"):
            print(f"Singular values: {model.singular_.tolist()}")
    print(f"Baseline constant: {float(np.ravel(baseline.constant_)[0]):.12g}")
    print("Systematic training examples at evenly spaced row positions:")
    print(result.examples.to_string())
    for name in dict.fromkeys((result.selected_model, "DummyRegressor")):
        print(f"{name} in-sample training metrics: {result.training_metrics[name]}")
        print(f"{name} clipping counts: {result.clipping_counts[name]}")
    if selection is not None:
        print("Step 5 training-only grouped cross-validation, pooled clipped metrics:")
        for name, validation in selection.results.items():
            print(f"  {name}: {validation.clipped_metrics}")
    if reproducibility is not None:
        print(f"Independent training reproducibility checks: {reproducibility}")
    if invalid_input_checks is not None:
        print(f"Invalid input checks: {invalid_input_checks}")
    print("Step 7 final held-out test metrics: not calculated.")


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Aligned held-out predictions and diagnostics for one fitted pipeline."""

    model_name: str
    actual: pd.Series
    raw_predictions: pd.Series
    clipped_predictions: pd.Series
    residuals: pd.Series
    raw_metrics: dict[str, float]
    clipped_metrics: dict[str, float]
    clipping_statistics: dict[str, int | float]
    residual_statistics: dict[str, int | float]
    observation_count: int
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationResult:
    """Final held-out comparisons and examples, without fitting or saving models."""

    selected_model: str
    baseline_model: str
    results: dict[str, ModelEvaluationResult]
    comparison: pd.DataFrame
    baseline_differences: dict[str, dict[str, dict[str, float | None]]]
    observation_count: int
    scenario_count: int | None
    zero_sales_count: int
    scenario_separation_verified: bool | None
    examples: pd.DataFrame
    training_metrics: dict[str, dict[str, dict[str, float]]]


def _validate_evaluation_inputs(
    X_test: pd.DataFrame, y_test: pd.Series, groups_test: pd.Series | None = None
) -> None:
    """Reuse the approved active-observation rules without repairing test data."""
    try:
        _validate_training_inputs(X_test, y_test, groups_test)
    except ValueError as error:
        message = str(error).replace("X_train", "X_test").replace("y_train", "y_test")
        raise ValueError(message.replace("groups_train", "groups_test")) from error


def analyze_residuals(y_true, predictions, *, tolerance: float = 1e-9) -> dict[str, int | float]:
    """Describe actual minus predicted; exact means absolute residual <= tolerance, std uses ddof=0."""
    if (isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, (int, float))
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("tolerance must be a finite nonnegative number.")
    actual, predicted = _aligned_vectors(y_true, predictions, "y_true", "predictions")
    try:
        with np.errstate(over="raise", invalid="raise"):
            residuals = actual - predicted
            absolute = np.abs(residuals)
            statistics = {
                "mean": float(residuals.mean()), "median": float(np.median(residuals)),
                "std": float(residuals.std(ddof=0)),
                "minimum": float(residuals.min()), "maximum": float(residuals.max()),
                "mean_absolute": float(absolute.mean()), "maximum_absolute": float(absolute.max()),
                "underpredictions": int((residuals > tolerance).sum()),
                "overpredictions": int((residuals < -tolerance).sum()),
                "approximately_exact": int((absolute <= tolerance).sum()),
                "tolerance": float(tolerance),
            }
    except FloatingPointError as error:
        raise ValueError("Residual statistics exceed the finite float range.") from error
    if not all(np.isfinite(value) for value in statistics.values()):
        raise ValueError("Residual statistics must be finite.")
    return statistics


def evaluate_model(
    fitted_pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> ModelEvaluationResult:
    """Predict once with fitted preprocessing; preserve test order, fractions and raw predictions."""
    _validate_evaluation_inputs(X_test, y_test)
    if not isinstance(fitted_pipeline, Pipeline) or tuple(fitted_pipeline.named_steps) != ("preprocessor", "model"):
        raise ValueError("fitted_pipeline must contain the approved preprocessor and model steps.")
    check_is_fitted(fitted_pipeline)
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]
    check_is_fitted(preprocessor, attributes=["transformers_", "feature_names_in_"])
    check_is_fitted(estimator)
    if not is_regressor(estimator) or tuple(preprocessor.feature_names_in_) != tuple(X_test.columns):
        raise ValueError("fitted_pipeline must be a regressor fitted using the supplied feature setup.")
    raw = _numeric_vector(fitted_pipeline.predict(X_test), "test predictions")
    if raw.shape != (len(X_test),):
        raise ValueError("The pipeline must return one prediction per test observation.")
    stock = X_test["stock"].to_numpy()
    clipped = clip_predictions(raw, stock)
    changed = raw != clipped
    return ModelEvaluationResult(
        model_name=type(estimator).__name__, actual=y_test.copy(),
        raw_predictions=pd.Series(raw.copy(), index=X_test.index, name="raw_prediction"),
        clipped_predictions=pd.Series(clipped, index=X_test.index, name="clipped_prediction"),
        residuals=pd.Series(y_test.to_numpy() - clipped, index=X_test.index, name="residual"),
        raw_metrics=calculate_regression_metrics(y_test, raw),
        clipped_metrics=calculate_regression_metrics(y_test, clipped),
        clipping_statistics={
            "below_zero": int((raw < 0).sum()), "above_stock": int((raw > stock).sum()),
            "changed": int(changed.sum()), "changed_percent": float(changed.mean() * 100),
            "unchanged": int((~changed).sum()),
            "raw_minimum": float(raw.min()), "raw_maximum": float(raw.max()),
            "clipped_minimum": float(clipped.min()), "clipped_maximum": float(clipped.max()),
        },
        residual_statistics=analyze_residuals(y_test, clipped),
        observation_count=len(X_test), feature_names=tuple(X_test.columns),
    )


def evaluate_final_models(
    training_result: TrainingResult, X_test: pd.DataFrame, y_test: pd.Series,
    groups_test: pd.Series | None = None, *, groups_train: pd.Series | None = None,
) -> EvaluationResult:
    """Evaluate the two approved fitted models; optional training IDs verify scenario separation."""
    if not isinstance(training_result, TrainingResult):
        raise ValueError("training_result must be a TrainingResult from train_final_models().")
    _validate_evaluation_inputs(X_test, y_test, groups_test)
    separated = None
    if groups_train is not None:
        if groups_test is None:
            raise ValueError("groups_test is required when verifying separation with groups_train.")
        if (not isinstance(groups_train, pd.Series) or groups_train.name != GROUP_COLUMN
                or not groups_train.index.equals(training_result.training_predictions.index)
                or not groups_train.map(lambda value: isinstance(value, str) and bool(value.strip())).all()):
            raise ValueError("groups_train must contain aligned nonempty training scenario IDs.")
        if set(groups_train) & set(groups_test):
            raise ValueError("Training and testing scenarios must be disjoint.")
        separated = True
    results = {
        training_result.selected_model: evaluate_model(training_result.model_pipeline, X_test, y_test),
        training_result.baseline_model: evaluate_model(training_result.baseline_pipeline, X_test, y_test),
    }
    comparison = pd.DataFrame([{
        "model": name,
        **{f"{kind}_{metric}": value
           for kind, metrics in (("raw", result.raw_metrics), ("clipped", result.clipped_metrics))
           for metric, value in metrics.items()},
    } for name, result in results.items()])
    selected, baseline = results[training_result.selected_model], results[training_result.baseline_model]
    differences = {}
    for kind in ("raw", "clipped"):
        model_metrics = getattr(selected, f"{kind}_metrics")
        baseline_metrics = getattr(baseline, f"{kind}_metrics")
        differences[kind] = {}
        for metric in ("mae", "rmse"):
            absolute = baseline_metrics[metric] - model_metrics[metric]
            differences[kind][metric] = {
                "absolute_improvement": absolute,
                "improvement_percent": 100 * absolute / baseline_metrics[metric] if baseline_metrics[metric] else None,
            }
    positions = np.linspace(0, len(X_test) - 1, min(5, len(X_test)), dtype=int)
    examples = X_test.iloc[positions].copy()
    if groups_test is not None:
        examples.insert(0, GROUP_COLUMN, groups_test.iloc[positions].to_numpy())
    examples[TARGET_COLUMN] = y_test.iloc[positions].to_numpy()
    for name, result in results.items():
        examples[f"{name}_raw"] = result.raw_predictions.iloc[positions].to_numpy()
        examples[f"{name}_clipped"] = result.clipped_predictions.iloc[positions].to_numpy()
    examples["residual"] = selected.residuals.iloc[positions].to_numpy()
    return EvaluationResult(
        selected_model=training_result.selected_model, baseline_model=training_result.baseline_model,
        results=results, comparison=comparison, baseline_differences=differences,
        observation_count=len(X_test), scenario_count=groups_test.nunique() if groups_test is not None else None,
        zero_sales_count=int(y_test.eq(0).sum()), scenario_separation_verified=separated,
        examples=examples,
        training_metrics={name: {kind: metrics.copy() for kind, metrics in values.items()}
                          for name, values in training_result.training_metrics.items()},
    )


def print_evaluation_report(
    evaluation: EvaluationResult, *, cv_clipped_metrics: dict[str, dict[str, float]] | None = None,
) -> None:
    """Report final held-out losses separately from supplied historical CV and training diagnostics."""
    print("Step 7 final held-out evaluation on unseen synthetic scenarios.")
    print(f"Selected: {evaluation.selected_model}; baseline: {evaluation.baseline_model}")
    print(f"Test observations: {evaluation.observation_count}; scenarios: {evaluation.scenario_count}; "
          f"zero-sales observations: {evaluation.zero_sales_count}")
    print(f"Scenario separation verified by supplied IDs: {evaluation.scenario_separation_verified}")
    print(evaluation.comparison.to_string(index=False))
    print(f"Primary operational result: {evaluation.selected_model} clipped "
          f"{evaluation.results[evaluation.selected_model].clipped_metrics}")
    print(f"Baseline differences (positive = improvement, negative = deterioration): {evaluation.baseline_differences}")
    print("A zero baseline error makes percentage improvement undefined (None).")
    for name, result in evaluation.results.items():
        print(f"{name} clipping: {result.clipping_statistics}")
        print(f"{name} clipped residuals (actual - predicted, std ddof=0): {result.residual_statistics}")
    print("Systematic examples at evenly spaced test-row positions; index is the original row identifier:")
    print(evaluation.examples.to_string())
    stages = []
    for name, result in evaluation.results.items():
        if cv_clipped_metrics is not None:
            stages.append({"stage": "Step 5 training-only grouped CV (pooled)", "model": name,
                           **cv_clipped_metrics[name]})
        stages.append({"stage": "Step 6 in-sample training", "model": name,
                       **evaluation.training_metrics[name]["clipped"]})
        stages.append({"stage": "Step 7 final held-out testing", "model": name, **result.clipped_metrics})
    print("Clipped metrics across evaluation stages:")
    print(pd.DataFrame(stages).to_string(index=False))
    print("Synthetic results do not establish real-sales accuracy. No minimum accuracy threshold was specified.")
    print("Selection used training-only folds; held-out metrics were reported afterward.")


def _sha256_file(path: Path) -> str:
    """Hash a local file without reading it all into memory."""
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_metadata_path(model_path: Path) -> Path:
    """Use a predictable companion filename for a model artifact."""
    return model_path.with_name(f"{model_path.stem}_metadata.json")


def _reference_model_path(model_path: Path) -> Path:
    """Name the seven-feature reference beside the eight-feature production model."""
    return model_path.with_name(f"{model_path.stem}_reference_7{model_path.suffix}")


def _dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "joblib": joblib.__version__,
    }


def _validate_approved_pipeline(pipeline: Pipeline) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Require a fitted supported regressor with either approved feature setup."""
    if not isinstance(pipeline, Pipeline) or tuple(pipeline.named_steps) != ("preprocessor", "model"):
        raise ValueError("Model must be a Pipeline with preprocessor and model steps.")
    preprocessor, model = pipeline.named_steps["preprocessor"], pipeline.named_steps["model"]
    if not isinstance(preprocessor, ColumnTransformer) or type(model) not in (
        DummyRegressor, LinearRegression, DecisionTreeRegressor, RandomForestRegressor
    ):
        raise ValueError("Model must use ColumnTransformer and a supported regressor.")
    check_is_fitted(pipeline)
    check_is_fitted(preprocessor, attributes=["transformers_", "feature_names_in_"])
    check_is_fitted(model)
    feature_names = tuple(preprocessor.feature_names_in_)
    if feature_names not in (FEATURE_COLUMNS, FEATURE_COLUMNS_8) or preprocessor.remainder != "drop":
        raise ValueError("Fitted preprocessing must use seven or eight supported features and drop other columns.")
    if len(preprocessor.transformers_) != 2:
        raise ValueError("Fitted preprocessing must contain only numeric and category transformations.")
    numeric, categorical = preprocessor.transformers_
    numeric_features = NUMERIC_FEATURES_8 if feature_names == FEATURE_COLUMNS_8 else NUMERIC_FEATURES
    if (numeric[0] != "numeric" or preprocessor.transformers[0][1] != "passthrough"
            or tuple(numeric[2]) != numeric_features):
        raise ValueError("The numeric features must pass through in the supported order.")
    if categorical[0] != "categorical" or tuple(categorical[2]) != CATEGORICAL_FEATURES:
        raise ValueError("Only category may use the categorical transformer.")
    encoder = categorical[1]
    if (type(encoder) is not OneHotEncoder or encoder.handle_unknown != "ignore"
            or encoder.sparse_output is not False or encoder.drop is not None):
        raise ValueError("The category encoder configuration does not match the approved pipeline.")
    check_is_fitted(encoder, attributes=["categories_"])
    learned_categories = tuple(str(category) for category in encoder.categories_[0])
    if not learned_categories or set(learned_categories) - set(CATEGORY_RANGES):
        raise ValueError("The model learned unsupported or missing category values.")
    transformed_names = tuple(preprocessor.get_feature_names_out())
    expected_names = tuple(f"numeric__{field}" for field in numeric_features) + tuple(
        f"categorical__category_{category}" for category in learned_categories
    )
    if transformed_names != expected_names or model.n_features_in_ != len(transformed_names):
        raise ValueError("Transformed features and model inputs must align.")
    if type(model) is LinearRegression and (
        np.asarray(model.coef_).shape != (len(transformed_names),)
        or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_)
    ):
        raise ValueError("LinearRegression coefficients and intercept must be finite.")
    return learned_categories, transformed_names


def validate_prediction_inputs(
    *, price: float, discount: float, category: str, stock: int,
    remaining_time: float, day: int, hour: int, demand_level: str | None = None,
) -> dict[str, int | float | str]:
    """Validate seven UTC features and optionally encode a pre-sale demand level."""
    for field, value in (("price", price), ("discount", discount), ("remaining_time", remaining_time)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{field} must be a finite numeric value, excluding booleans.")
        try:
            finite = isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            finite = False
        if not finite:
            raise ValueError(f"{field} must be a finite numeric value, excluding booleans.")
    if price < 0:
        raise ValueError("price must be nonnegative.")
    if not 0 <= discount <= 1:
        raise ValueError("discount must be between zero and one.")
    if not isinstance(category, str) or category not in CATEGORY_RANGES:
        raise ValueError("category must be one of bakery, meals, fruits or dairy.")
    for field, value in (("stock", stock), ("day", day), ("hour", hour)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{field} must be an integer, excluding booleans.")
    if stock < 0 or stock > MAX_INT64:
        raise ValueError("stock must be a nonnegative int64 quantity.")
    if remaining_time < 0:
        raise ValueError("remaining_time must be nonnegative hours.")
    if not 0 <= day <= 6:
        raise ValueError("day must be an integer from 0 to 6, Monday=0 (UTC).")
    if not 0 <= hour <= 23:
        raise ValueError("hour must be an integer from 0 to 23 (UTC).")
    features = dict(zip(FEATURE_COLUMNS, (price, discount, category, stock, remaining_time, day, hour)))
    if demand_level is not None:
        if not isinstance(demand_level, str) or demand_level not in DEMAND_LEVEL_ENCODING:
            raise ValueError("demand_level must be low, medium, or high.")
        features["demand_level"] = DEMAND_LEVEL_ENCODING[demand_level]
    return features


def predict_demand(
    fitted_pipeline: Pipeline, *, price: float, discount: float, category: str,
    stock: int, remaining_time: float, day: int, hour: int,
    demand_level: str | None = None,
) -> dict[str, float | int | bool | str | None]:
    """Predict expected units for 15 minutes from a trusted fitted pipeline."""
    features = validate_prediction_inputs(
        price=price, discount=discount, category=category, stock=stock,
        remaining_time=remaining_time, day=day, hour=hour, demand_level=demand_level,
    )
    _validate_approved_pipeline(fitted_pipeline)
    expected_columns = tuple(fitted_pipeline.named_steps["preprocessor"].feature_names_in_)
    if tuple(features) != expected_columns:
        raise ValueError("demand_level is required for the eight-feature model and must be omitted for the seven-feature model.")
    reason = "expired" if remaining_time == 0 else "out_of_stock" if stock == 0 else None
    if reason is not None:
        return {"predicted_units_sold": 0.0, "raw_prediction": None,
                "prediction_interval_minutes": INTERVAL_MINUTES, "available": False, "reason": reason}
    raw = _numeric_vector(fitted_pipeline.predict(pd.DataFrame([features], columns=expected_columns)), "prediction")
    if raw.shape != (1,):
        raise ValueError("The fitted model must return exactly one finite prediction.")
    clipped = clip_predictions(raw, [stock])
    return {"predicted_units_sold": float(clipped[0]), "raw_prediction": float(raw[0]),
            "prediction_interval_minutes": INTERVAL_MINUTES, "available": True, "reason": None}


def _scenario_membership_hash(groups: pd.Series) -> str:
    return sha256("\n".join(sorted(groups.unique())).encode("utf-8")).hexdigest()


def _build_approved_metadata(
    pipeline: Pipeline, split: ScenarioSplit, evaluation: EvaluationResult, dataset_sha256: str,
    *, dataset_path: Path, selection: ModelSelectionResult,
    candidate_comparison: dict[str, dict[str, dict[str, float]]],
) -> dict:
    """Record the actual dataset, training selection and held-out evaluation."""
    categories, transformed = _validate_approved_pipeline(pipeline)
    return {
        "metadata_schema_version": MODEL_METADATA_SCHEMA_VERSION,
        "project": "Akhir El-Yom (آخر اليوم)", "synthetic_data": True,
        "algorithm": type(pipeline.named_steps["model"]).__name__,
        "estimator_parameters": pipeline.named_steps["model"].get_params(deep=False),
        "prediction_interval_minutes": INTERVAL_MINUTES,
        "feature_names": list(FEATURE_COLUMNS),
        "feature_units_and_conventions": {
            "price": "EGP, nonnegative", "discount": "fraction from 0 to 1",
            "category": "bakery, meals, fruits or dairy", "stock": "opening units, nonnegative integer",
            "remaining_time": "hours to expiry, nonnegative", "day": "UTC weekday, Monday=0",
            "hour": "UTC hour, 0 to 23",
        },
        "learned_categories": list(categories), "transformed_feature_names": list(transformed),
        "transformed_feature_count": len(transformed), "target_column": TARGET_COLUMN,
        "prediction_clipping_policy": "min(stock, max(0, raw_prediction)); no integer rounding",
        "dataset_filename": dataset_path.name, "dataset_sha256": dataset_sha256,
        "training_observations": len(split.X_train), "testing_observations": len(split.X_test),
        "training_scenarios": split.groups_train.nunique(), "testing_scenarios": split.groups_test.nunique(),
        "training_scenario_membership_sha256": _scenario_membership_hash(split.groups_train),
        "testing_scenario_membership_sha256": _scenario_membership_hash(split.groups_test),
        "test_size": split.test_size, "random_state": split.random_state,
        "code_file": Path(__file__).name, "code_sha256": _sha256_file(Path(__file__)),
        "dependency_versions": _dependency_versions(),
        "training_cv_clipped_metrics": {
            "source": "Grouped cross-validation on training scenarios",
            "models": {name: result.clipped_metrics for name, result in selection.results.items()},
        },
        "selection_rule": selection.selection_rule,
        "candidate_comparison": candidate_comparison,
        "final_heldout_metrics": {
            name: {"raw": result.raw_metrics, "clipped": result.clipped_metrics}
            for name, result in evaluation.results.items()
        },
        "baseline_comparison": evaluation.baseline_differences,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "limitations": [
            "Metrics measure unseen synthetic scenarios from the simulator, not real customer sales.",
            "Performance depends on the synthetic scenario distribution and may not beat the mean baseline.",
            "The model estimates a full 15-minute interval; shorter final intervals are not calibrated.",
            "Merchant price limits and remaining_time <= total_time require backend listing context.",
            "Valid inputs outside the training distribution may extrapolate unreliably.",
        ],
    }


def _validate_model_metadata(metadata: dict, model_path: Path) -> None:
    """Check the companion JSON before loading pickle-based model bytes."""
    if not isinstance(metadata, dict) or metadata.get("metadata_schema_version") != MODEL_METADATA_SCHEMA_VERSION:
        raise ValueError("Unsupported or invalid model metadata schema.")
    required = {
        "project", "synthetic_data", "estimator_parameters", "feature_units_and_conventions",
        "dataset_filename", "dataset_sha256", "training_observations", "testing_observations",
        "training_scenarios", "testing_scenarios", "training_scenario_membership_sha256",
        "testing_scenario_membership_sha256", "test_size", "random_state", "code_file",
        "code_sha256", "training_cv_clipped_metrics", "final_heldout_metrics",
        "baseline_comparison", "created_utc", "limitations", "prediction_clipping_policy",
    }
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"Model metadata is missing required fields: {sorted(missing)}.")
    if metadata.get("model_artifact_filename") != model_path.name:
        raise ValueError("Model metadata does not match the artifact filename.")
    if not isinstance(metadata.get("model_artifact_sha256"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", metadata["model_artifact_sha256"]
    ):
        raise ValueError("Model metadata has no valid artifact SHA-256.")
    if (metadata.get("algorithm") not in MODEL_SIMPLICITY_ORDER
            or metadata.get("feature_names") != list(FEATURE_COLUMNS)
            or metadata.get("target_column") != TARGET_COLUMN
            or metadata.get("prediction_interval_minutes") != INTERVAL_MINUTES):
        raise ValueError("Model metadata describes an incompatible prediction interface.")
    for field in ("dataset_sha256", "code_sha256", "training_scenario_membership_sha256",
                  "testing_scenario_membership_sha256"):
        if not isinstance(metadata[field], str) or not re.fullmatch(r"[0-9a-f]{64}", metadata[field]):
            raise ValueError(f"Model metadata has an invalid {field}.")
    if (metadata["synthetic_data"] is not True or not isinstance(metadata["dataset_filename"], str)
            or not metadata["dataset_filename"] or not isinstance(metadata["test_size"], (int, float))
            or not 0 < metadata["test_size"] < 1
            or isinstance(metadata["random_state"], bool) or not isinstance(metadata["random_state"], int)
            or not 0 <= metadata["random_state"] < 2**32):
        raise ValueError("Model metadata has incompatible synthetic-data provenance.")
    if (any(not isinstance(metadata[field], int) or isinstance(metadata[field], bool) or metadata[field] <= 0
            for field in ("training_observations", "testing_observations", "training_scenarios", "testing_scenarios"))
            or not isinstance(metadata["estimator_parameters"], dict)
            or not isinstance(metadata["feature_units_and_conventions"], dict)
            or set(metadata["feature_units_and_conventions"]) != set(FEATURE_COLUMNS)
            or not isinstance(metadata["limitations"], list)
            or not all(isinstance(item, str) for item in metadata["limitations"])):
        raise ValueError("Model metadata has invalid counts, feature conventions or limitations.")
    if (not isinstance(metadata.get("learned_categories"), list)
            or not isinstance(metadata.get("transformed_feature_names"), list)
            or metadata.get("transformed_feature_count") != len(metadata["transformed_feature_names"])):
        raise ValueError("Model metadata has invalid fitted feature information.")
    if (not isinstance(metadata["training_cv_clipped_metrics"], dict)
            or not isinstance(metadata["final_heldout_metrics"], dict)
            or not isinstance(metadata["baseline_comparison"], dict)):
        raise ValueError("Model metadata has invalid evaluation results.")
    if "selection_rule" in metadata or "candidate_comparison" in metadata:
        rule = metadata.get("selection_rule")
        comparison = metadata.get("candidate_comparison")
        if (not isinstance(rule, dict) or rule.get("selected_model") != metadata["algorithm"]
                or rule.get("name") != "two_percent_gate_then_one_standard_error"
                or not isinstance(comparison, dict)
                or set(comparison) != set(MODEL_SIMPLICITY_ORDER)):
            raise ValueError("Model metadata has invalid candidate selection results.")
        for name in MODEL_SIMPLICITY_ORDER:
            scores = comparison[name]
            if not isinstance(scores, dict) or set(scores) != {"cv", "heldout"}:
                raise ValueError(f"Model metadata has invalid comparison scores for {name}.")
            for stage, required_scores in (("cv", {"mae", "mae_std", "mae_se", "rmse", "r2"}),
                                           ("heldout", {"mae", "rmse", "r2"})):
                values = scores[stage]
                if (not isinstance(values, dict) or not required_scores <= values.keys()
                        or any(isinstance(values[key], bool) or not isinstance(values[key], (int, float))
                               or not isfinite(values[key]) for key in required_scores)):
                    raise ValueError(f"Model metadata has invalid {stage} scores for {name}.")
    try:
        created = datetime.fromisoformat(metadata["created_utc"].replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("Model metadata has an invalid UTC creation timestamp.") from error
    if created.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Model metadata creation timestamp must be UTC.")
    versions = metadata.get("dependency_versions")
    if not isinstance(versions, dict) or any(versions.get(name) != current for name, current in _dependency_versions().items()):
        raise RuntimeError("Model dependency versions differ from this Python environment; retrain in this environment.")


def _validate_bundle_metadata(metadata: dict, model_path: Path) -> dict:
    """Validate a shared metadata record before loading either model artifact."""
    if not isinstance(metadata, dict) or metadata.get("metadata_schema_version") != MODEL_BUNDLE_SCHEMA_VERSION:
        raise ValueError("Unsupported model bundle metadata.")
    setups = metadata.get("feature_setups")
    if (not isinstance(setups, dict) or set(setups) != {"seven_features", "eight_features"}
            or metadata.get("production_setup") != "eight_features"
            or metadata.get("feature_encoding") != DEMAND_LEVEL_ENCODING):
        raise ValueError("Model bundle has invalid feature setup information.")
    for field in ("dataset_sha256", "code_sha256"):
        if not isinstance(metadata.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", metadata[field]):
            raise ValueError(f"Model bundle has an invalid {field}.")
    versions = metadata.get("dependency_versions")
    if not isinstance(versions, dict) or versions != _dependency_versions():
        raise RuntimeError("Model dependency versions differ from this Python environment; retrain in this environment.")
    filenames = []
    for label, expected_features in (("seven_features", FEATURE_COLUMNS), ("eight_features", FEATURE_COLUMNS_8)):
        entry = setups[label]
        if (not isinstance(entry, dict) or entry.get("feature_names") != list(expected_features)
                or entry.get("selected_model") not in MODEL_SIMPLICITY_ORDER
                or not isinstance(entry.get("selection_rule"), dict)
                or entry["selection_rule"].get("selected_model") != entry["selected_model"]
                or entry["selection_rule"].get("name") != "two_percent_gate_then_one_standard_error"
                or not isinstance(entry.get("candidate_comparison"), dict)
                or set(entry["candidate_comparison"]) != set(MODEL_SIMPLICITY_ORDER)
                or not isinstance(entry.get("model_artifact_filename"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("model_artifact_sha256")))):
            raise ValueError(f"Model bundle has invalid {label} results.")
        filenames.append(entry["model_artifact_filename"])
        for scores in entry["candidate_comparison"].values():
            if not isinstance(scores, dict) or set(scores) != {"cv", "heldout"}:
                raise ValueError(f"Model bundle has invalid {label} scores.")
            for stage, required in (("cv", {"mae", "mae_std", "mae_se", "rmse", "r2"}),
                                    ("heldout", {"mae", "rmse", "r2"})):
                values = scores[stage]
                if (not isinstance(values, dict) or not required <= values.keys()
                        or any(isinstance(values[key], bool) or not isinstance(values[key], (int, float))
                               or not isfinite(values[key]) for key in required)):
                    raise ValueError(f"Model bundle has invalid {label} {stage} metrics.")
    if len(set(filenames)) != 2 or model_path.name not in filenames:
        raise ValueError("Model bundle does not identify this artifact uniquely.")
    return next(entry for entry in setups.values() if entry["model_artifact_filename"] == model_path.name)


def _save_model_bundle(
    production_pipeline: Pipeline, reference_pipeline: Pipeline,
    model_path: Path, metadata: dict, *, overwrite: bool,
) -> tuple[Path, Path]:
    """Save both fitted models with one shared metadata file beside them."""
    selected_model = metadata.get("feature_setups", {}).get("eight_features", {}).get("selected_model")
    if (not isinstance(production_pipeline.named_steps["model"], LinearRegression)
            or selected_model != "LinearRegression"):
        raise ValueError("Portable production export requires a selected LinearRegression model; no artifacts were written.")
    reference_path = _reference_model_path(model_path)
    metadata_path = _model_metadata_path(model_path)
    destinations = (model_path, reference_path, metadata_path)
    if not overwrite and any(path.exists() for path in destinations):
        raise FileExistsError("Model bundle already exists; pass overwrite=True to replace it.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = []
    created = []
    try:
        record = json.loads(json.dumps(metadata, allow_nan=False))
        for label, pipeline, destination in (
            ("eight_features", production_pipeline, model_path),
            ("seven_features", reference_pipeline, reference_path),
        ):
            _validate_approved_pipeline(pipeline)
            with tempfile.NamedTemporaryFile(dir=model_path.parent, prefix=".demand-bundle-",
                                             suffix=".joblib", delete=False) as stream:
                model_temp = Path(stream.name)
            temporary.append(model_temp)
            dumped = joblib.dump(pipeline, model_temp, compress=3)
            if len(dumped) != 1 or Path(dumped[0]) != model_temp:
                raise RuntimeError("Joblib must produce exactly one artifact per feature setup.")
            entry = record["feature_setups"][label]
            entry["model_artifact_filename"] = destination.name
            entry["model_artifact_sha256"] = _sha256_file(model_temp)
        _validate_bundle_metadata(record, model_path)
        _validate_bundle_metadata(record, reference_path)
        with tempfile.NamedTemporaryFile(dir=model_path.parent, prefix=".demand-bundle-",
                                         suffix=".json", mode="w", encoding="utf-8",
                                         newline="\n", delete=False) as stream:
            metadata_temp = Path(stream.name)
            json.dump(record, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.append(metadata_temp)
        for source, destination in zip(temporary, destinations):
            if overwrite:
                os.replace(source, destination)
            else:
                source.rename(destination)
                created.append(destination)
    except Exception:
        for destination in created:
            destination.unlink(missing_ok=True)
        raise
    finally:
        for source in temporary:
            source.unlink(missing_ok=True)
    return model_path, metadata_path


def save_demand_model(
    fitted_pipeline: Pipeline, path: str | Path | None = None, overwrite: bool = False,
    *, metadata: dict | None = None,
) -> tuple[Path, Path]:
    """Publish a trusted fitted pipeline and verified provenance as two companion files."""
    _validate_approved_pipeline(fitted_pipeline)
    if metadata is None:
        raise ValueError("metadata with verified training and evaluation provenance is required.")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean.")
    model_path = DEFAULT_MODEL_PATH if path is None else Path(path).resolve()
    metadata_path = _model_metadata_path(model_path)
    if not overwrite and (model_path.exists() or metadata_path.exists()):
        raise FileExistsError("Model or metadata already exists; pass overwrite=True to replace both.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_temp = metadata_temp = None
    created_model = False
    try:
        with tempfile.NamedTemporaryFile(dir=model_path.parent, prefix=".demand-model-", suffix=".joblib", delete=False) as stream:
            model_temp = Path(stream.name)
        dumped = joblib.dump(fitted_pipeline, model_temp, compress=3)
        if len(dumped) != 1 or Path(dumped[0]) != model_temp:
            raise RuntimeError("Joblib must produce exactly one model artifact.")
        record = json.loads(json.dumps(metadata, allow_nan=False))
        record["model_artifact_filename"] = model_path.name
        record["model_artifact_sha256"] = _sha256_file(model_temp)
        _validate_model_metadata(record, model_path)
        with tempfile.NamedTemporaryFile(dir=model_path.parent, prefix=".demand-metadata-", suffix=".json",
                                         mode="w", encoding="utf-8", newline="\n", delete=False) as stream:
            metadata_temp = Path(stream.name)
            json.dump(record, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        if overwrite:
            os.replace(model_temp, model_path)
            os.replace(metadata_temp, metadata_path)
        else:
            model_temp.rename(model_path)
            created_model = True
            metadata_temp.rename(metadata_path)
    except Exception:
        if created_model:
            model_path.unlink(missing_ok=True)
        raise
    finally:
        if model_temp is not None:
            model_temp.unlink(missing_ok=True)
        if metadata_temp is not None:
            metadata_temp.unlink(missing_ok=True)
    return model_path, metadata_path


def load_demand_model(path: str | Path | None = None) -> Pipeline:
    """Load only trusted project artifacts after checking metadata, versions and SHA-256.

    Joblib uses pickle and may execute code during load; never pass untrusted uploads.
    A matching checksum alone does not make an untrusted model/metadata pair safe.
    """
    model_path = DEFAULT_MODEL_PATH if path is None else Path(path).resolve()
    metadata_path = _model_metadata_path(model_path)
    if not metadata_path.is_file() and model_path.stem.endswith("_reference_7"):
        production = model_path.with_name(model_path.stem.removesuffix("_reference_7") + model_path.suffix)
        metadata_path = _model_metadata_path(production)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
    try:
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read valid model metadata: {metadata_path}") from error
    if metadata.get("metadata_schema_version") == MODEL_BUNDLE_SCHEMA_VERSION:
        entry = _validate_bundle_metadata(metadata, model_path)
    else:
        _validate_model_metadata(metadata, model_path)
        entry = metadata
    if _sha256_file(model_path) != entry["model_artifact_sha256"]:
        raise ValueError("Model artifact SHA-256 does not match its metadata.")
    try:
        pipeline = joblib.load(model_path)
    except Exception as error:
        raise ValueError("Trusted project model artifact could not be deserialized.") from error
    categories, transformed = _validate_approved_pipeline(pipeline)
    expected_algorithm = entry.get("selected_model", entry.get("algorithm"))
    if (type(pipeline.named_steps["model"]).__name__ != expected_algorithm
            or list(pipeline.named_steps["preprocessor"].feature_names_in_) != entry["feature_names"]
            or list(categories) != entry["learned_categories"]
            or list(transformed) != entry["transformed_feature_names"]
            or pipeline.named_steps["model"].get_params(deep=False) != entry.get("estimator_parameters")):
        raise ValueError("Loaded model disagrees with its recorded metadata.")
    return pipeline


def _compare_all_candidates(
    split: ScenarioSplit, selection: ModelSelectionResult,
    training: TrainingResult, evaluation: EvaluationResult, random_state: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """Measure every candidate on the same held-out scenarios after selection."""
    comparison = {}
    for name in MODEL_SIMPLICITY_ORDER:
        heldout = evaluation.results.get(name)
        if heldout is None:
            pipeline = train_final_model(split.X_train, split.y_train, name, random_state)
            heldout = evaluate_model(pipeline, split.X_test, split.y_test)
        cv_result = selection.results[name]
        cv_stats = selection.cv_mae_stats[name]
        comparison[name] = {
            "cv": {
                "mae": cv_stats["mean"], "mae_std": cv_stats["std"],
                "mae_se": cv_stats["standard_error"],
                "rmse": cv_result.clipped_metrics["rmse"],
                "r2": float(r2_score(split.y_train, cv_result.clipped_predictions)),
            },
            "heldout": {
                **heldout.clipped_metrics,
                "r2": float(r2_score(split.y_test, heldout.clipped_predictions)),
            },
        }
    return comparison


def create_approved_demand_artifact(
    path: str | Path | None = None, *, overwrite: bool = False,
    dataset_path: str | Path | None = None, random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[Path, Path]:
    """Train seven- and eight-feature variants; publish the eight-feature selection."""
    model_path = DEFAULT_MODEL_PATH if path is None else Path(path).resolve()
    destinations = (model_path, _reference_model_path(model_path), _model_metadata_path(model_path))
    if not overwrite and any(destination.exists() for destination in destinations):
        raise FileExistsError("Model bundle already exists; pass overwrite=True to replace it.")
    source = DEFAULT_DATASET_PATH if dataset_path is None else Path(dataset_path).resolve()
    frame = load_dataset(source)
    setups = {}
    selected_pipelines = {}
    partitions = None
    for label, include_demand_level in (("seven_features", False), ("eight_features", True)):
        split = split_by_scenario(
            frame, test_size=DEFAULT_TEST_SIZE, random_state=random_state,
            include_demand_level=include_demand_level,
        )
        membership = (
            _scenario_membership_hash(split.groups_train),
            _scenario_membership_hash(split.groups_test),
        )
        if partitions is None:
            partitions = membership
        elif membership != partitions:
            raise RuntimeError("Feature setups must use identical training and held-out scenarios.")
        selection = run_model_selection(
            split.X_train, split.y_train, split.groups_train, random_state=random_state
        )
        training = train_final_models(
            split.X_train, split.y_train, split.groups_train,
            selected_model=selection.selected_model, random_state=random_state,
        )
        evaluation = evaluate_final_models(
            training, split.X_test, split.y_test, split.groups_test, groups_train=split.groups_train
        )
        categories, transformed = _validate_approved_pipeline(training.model_pipeline)
        setups[label] = {
            "role": "production" if include_demand_level else "reference",
            "feature_names": list(split.X_train.columns),
            "selected_model": selection.selected_model,
            "selection_rule": selection.selection_rule,
            "candidate_comparison": _compare_all_candidates(
                split, selection, training, evaluation, random_state
            ),
            "training_observations": len(split.X_train),
            "testing_observations": len(split.X_test),
            "learned_categories": list(categories),
            "transformed_feature_names": list(transformed),
            "estimator_parameters": training.model_pipeline.named_steps["model"].get_params(deep=False),
        }
        selected_pipelines[label] = training.model_pipeline

    try:
        recorded_dataset_path = source.relative_to(Path(__file__).resolve().parent).as_posix()
    except ValueError:
        recorded_dataset_path = source.as_posix()

    metadata = {
        "metadata_schema_version": MODEL_BUNDLE_SCHEMA_VERSION,
        "project": "Akhir El-Yom (آخر اليوم)", "synthetic_data": True,
        "dataset_path": recorded_dataset_path,
        "dataset_filename": source.name, "dataset_sha256": _sha256_file(source),
        "test_size": DEFAULT_TEST_SIZE, "random_state": random_state,
        "training_scenario_membership_sha256": partitions[0],
        "testing_scenario_membership_sha256": partitions[1],
        "production_setup": "eight_features",
        "feature_encoding": DEMAND_LEVEL_ENCODING,
        "feature_setups": setups,
        "code_file": Path(__file__).name, "code_sha256": _sha256_file(Path(__file__)),
        "dependency_versions": _dependency_versions(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "limitations": [
            "Synthetic scenario metrics do not establish real-sales accuracy.",
            "The eight-feature model requires a demand level estimated before the selling interval.",
            "Using observed sales or a demand label derived from the upcoming interval would leak the target.",
        ],
    }
    return _save_model_bundle(
        selected_pipelines["eight_features"], selected_pipelines["seven_features"],
        model_path, metadata, overwrite=overwrite,
    )


def print_eda_report(frame: pd.DataFrame) -> None:
    """Print descriptive counts and numeric summaries for a validated dataset."""
    print(f"Synthetic sales: {len(frame):,} observations, {len(frame.columns)} columns")
    print(f"Scenarios: {frame['scenario_id'].nunique()}, trajectories: {frame.groupby(['scenario_id', 'strategy']).ngroups}")
    print(pd.DataFrame({"dtype": frame.dtypes.astype(str), "missing": frame.isna().sum()}).to_string())
    print(f"Duplicate rows: {frame.duplicated().sum()}, duplicate identities: {frame.duplicated(IDENTITY).sum()}")
    print("\nFirst five observations")
    print(frame.head().to_string(index=False))
    for field in ("strategy", "category", "demand", "price_sensitivity"):
        print(f"\nObservations by {field}: {frame[field].value_counts().sort_index().to_dict()}")
    print("\nNumeric summaries (sample standard deviation)")
    print(frame.select_dtypes(include="number").describe().T.to_string())
    target = frame["units_sold"]
    zeros = int(target.eq(0).sum())
    print(f"\nZero-sales intervals: {zeros:,} ({zeros / len(frame):.4%}), positive-sales intervals: {len(frame) - zeros:,}")
    print(f"Units sold frequencies: {target.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    print_eda_report(load_dataset())
