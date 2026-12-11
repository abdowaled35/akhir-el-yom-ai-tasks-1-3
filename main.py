"""FastAPI adapter for the existing pricing, demand and optimization functions."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from portable_demand import load_portable_model, predict_portable_demand
from price_optimizer import optimize_price
from pricing_engine import PricingBoundsNotApplicable, calculate_price, get_unavailability_reason
from simulation_service import run_sales_simulation


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_JSON = ROOT / "models/retrained/published_original_production_portable.json"

# Add backend aliases here only after confirming that they mean the same model category.
CATEGORY_TO_MODEL = {
    "bakery": "bakery",
    "dairy": "dairy",
    "fruits": "fruits",
    "meals": "meals",
}


class ApiModel(BaseModel):
    """Reject extra fields and implicit type coercion at the HTTP boundary."""

    model_config = ConfigDict(strict=True, extra="forbid")


class CalculateRequest(ApiModel):
    """Inputs used by the existing pricing engine; time is in hours."""

    base_price: int | float
    total_time: int | float
    remaining_time: int | float
    stock: int
    min_discount: int | float
    max_discount: int | float
    strategy: Literal["fixed", "linear", "nonlinear", "adaptive"]
    fixed_discount_rate: int | float | None = None
    gamma: int | float | None = None
    demand_level: Literal["low", "medium", "high"] | None = None
    last_published_price: int | float | None = None

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "base_price": 100, "total_time": 10, "remaining_time": 5,
        "stock": 20, "min_discount": 0.2, "max_discount": 0.6,
        "strategy": "linear", "last_published_price": None,
    }]})


class CalculateResponse(ApiModel):
    """Published price or a valid unavailable listing state."""

    original_price: int | float
    current_price: float | None
    discount: float | None
    strategy: Literal["fixed", "linear", "nonlinear", "adaptive"]
    available: bool
    reason: str | None
    cap_applied: bool

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "original_price": 100, "current_price": 60.0, "discount": 0.4,
        "strategy": "linear", "available": True, "reason": None,
        "cap_applied": False,
    }]})


class PredictRequest(ApiModel):
    """The eight pre-sale demand features; time is in hours and UTC fields."""

    price: int | float
    discount: int | float
    category: str
    stock: int
    remaining_time: int | float
    day: int
    hour: int
    demand_level: Literal["low", "medium", "high"]

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "price": 60, "discount": 0.4, "category": "bakery", "stock": 10,
        "remaining_time": 5, "day": 2, "hour": 12, "demand_level": "medium",
    }]})


class PredictResponse(ApiModel):
    """Raw and stock-clipped expected units for the next 15 minutes."""

    raw_prediction: float | None
    predicted_units_sold: float
    prediction_interval_minutes: int
    available: bool
    reason: str | None
    demand_level_used: Literal["low", "medium", "high"]

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "raw_prediction": 1.5975169272932683,
        "predicted_units_sold": 1.5975169272932683,
        "prediction_interval_minutes": 15, "available": True,
        "reason": None, "demand_level_used": "medium",
    }]})


class OptimizeRequest(ApiModel):
    """Pricing limits plus pre-sale features for the B1 optimizer."""

    base_price: int | float
    total_time: int | float
    remaining_time: int | float
    stock: int
    min_discount: int | float
    max_discount: int | float
    category: str
    day: int
    hour: int
    demand_level: Literal["low", "medium", "high"]
    last_published_price: int | float | None = None
    candidate_count: int = 11
    unsold_penalty_fraction: int | float = 0.40

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "base_price": 100, "total_time": 10, "remaining_time": 5,
        "stock": 10, "min_discount": 0.2, "max_discount": 0.6,
        "category": "bakery", "day": 2, "hour": 12,
        "demand_level": "medium", "last_published_price": None,
        "candidate_count": 2,
    }]})


class CandidateResponse(ApiModel):
    """One legal price evaluated by the optimizer."""

    current_price: float
    discount: float
    predicted_units_sold: float
    expected_revenue: float
    expected_unsold_stock: float
    score: float
    reason: str | None

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "current_price": 80.0, "discount": 0.2,
        "predicted_units_sold": 1.3146226512065473,
        "expected_revenue": 105.16981209652378,
        "expected_unsold_stock": 8.685377348793452,
        "score": -155.39150836727976, "reason": None,
    }]})


class OptimizeResponse(ApiModel):
    """Selected B1 decision and the legal candidates considered."""

    original_price: int | float
    strategy: Literal["ml_optimized"]
    available: bool
    current_price: float | None
    discount: float | None
    predicted_units_sold: float
    expected_revenue: float
    expected_unsold_stock: float
    score: float | None
    reason: str | None
    unsold_penalty_per_unit: float
    prediction_interval_minutes: int
    candidates: list[CandidateResponse]
    cap_applied: bool

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "original_price": 100, "strategy": "ml_optimized", "available": True,
        "current_price": 80.0, "discount": 0.2,
        "predicted_units_sold": 1.3146226512065473,
        "expected_revenue": 105.16981209652378,
        "expected_unsold_stock": 8.685377348793452,
        "score": -155.39150836727976, "reason": None,
        "unsold_penalty_per_unit": 30.0,
        "prediction_interval_minutes": 15, "cap_applied": False,
        "candidates": [{
            "current_price": 80.0, "discount": 0.2,
            "predicted_units_sold": 1.3146226512065473,
            "expected_revenue": 105.16981209652378,
            "expected_unsold_stock": 8.685377348793452,
            "score": -155.39150836727976, "reason": None,
        }, {
            "current_price": 40.0, "discount": 0.6,
            "predicted_units_sold": 1.8804112033799891,
            "expected_revenue": 75.21644813519957,
            "expected_unsold_stock": 8.119588796620011,
            "score": -168.37121576340076, "reason": None,
        }],
    }]})


class HealthResponse(ApiModel):
    """Readiness and model provenance without loading Joblib."""

    status: Literal["ok"]
    model_loaded: bool
    model_dataset_sha256: str

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "status": "ok", "model_loaded": True,
        "model_dataset_sha256": "2f4a21978bd9f4dd1e97475f9eb5a3baf55fb2b00d9443ef96b501e570304285",
    }]})


class SimulateRequest(ApiModel):
    """Current listing state and a bounded, reproducible synthetic experiment."""

    category: str
    base_price: int | float = Field(gt=0, allow_inf_nan=False)
    stock: int = Field(ge=0)
    total_time_hours: int | float = Field(gt=0, allow_inf_nan=False)
    remaining_time_hours: int | float = Field(ge=0, le=24, allow_inf_nan=False)
    day_of_week: int = Field(ge=0, le=6)
    hour: int = Field(ge=0, le=23)
    demand_level: Literal["low", "medium", "high"]
    scenarios: int = Field(default=100, ge=1, le=500)
    seed: int = 42

    @model_validator(mode="after")
    def validate_window(self):
        """Match the simulator's 15-minute grid and original listing duration."""
        if self.remaining_time_hours > self.total_time_hours:
            raise ValueError("remaining_time_hours must not exceed total_time_hours.")
        if self.remaining_time_hours * 4 != int(self.remaining_time_hours * 4):
            raise ValueError("remaining_time_hours must be a multiple of 0.25 hours.")
        return self

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "category": "bakery", "base_price": 100, "stock": 20,
        "total_time_hours": 10, "remaining_time_hours": 5,
        "day_of_week": 2, "hour": 12, "demand_level": "medium",
        "scenarios": 2, "seed": 42,
    }]})


class ScenarioPreview(ApiModel):
    """One completed synthetic listing in the first-ten preview."""

    scenario_id: str
    initial_demand_level: Literal["low", "medium", "high"]
    remaining_time_hours: float
    price_sensitivity: float
    revenue: float
    units_sold: int
    wasted: int
    average_realized_discount: float | None
    average_price: float | None

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "scenario_id": "S00001", "initial_demand_level": "medium",
        "remaining_time_hours": 5.0, "price_sensitivity": 0.5,
        "revenue": 1342.4, "units_sold": 20, "wasted": 0,
        "average_realized_discount": 0.3288, "average_price": 67.12,
    }]})


class SimulateResponse(ApiModel):
    """Synthetic aggregate outcomes and a bounded inspection preview."""

    available: bool
    reason: str | None
    scenarios_run: int
    total_revenue: float
    total_units_sold: int
    total_wasted: int
    average_realized_discount: float | None
    average_price: float | None
    scenario_preview: list[ScenarioPreview]

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "available": True, "reason": None, "scenarios_run": 2,
        "total_revenue": 2576.94, "total_units_sold": 40, "total_wasted": 0,
        "average_realized_discount": 0.355765, "average_price": 64.4235,
        "scenario_preview": [{
            "scenario_id": "S00001", "initial_demand_level": "medium",
            "remaining_time_hours": 5.0, "price_sensitivity": 0.5,
            "revenue": 1342.4, "units_sold": 20, "wasted": 0,
            "average_realized_discount": 0.3288, "average_price": 67.12,
        }, {
            "scenario_id": "S00002", "initial_demand_level": "high",
            "remaining_time_hours": 2.5, "price_sensitivity": 1.0,
            "revenue": 1234.54, "units_sold": 20, "wasted": 0,
            "average_realized_discount": 0.38273, "average_price": 61.727,
        }],
    }]})


def _model_path() -> Path:
    """Resolve an optional model path relative to this repository, not the caller's CWD."""
    configured = os.environ.get("AI_MODEL_JSON_PATH")
    path = Path(configured) if configured else DEFAULT_MODEL_JSON
    return path if path.is_absolute() else ROOT / path


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Fail startup if the portable production model cannot be loaded."""
    application.state.portable_model = load_portable_model(_model_path())
    yield


app = FastAPI(title="Akhir El-Yom AI pricing", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def request_validation_error(_request: Request, error: RequestValidationError):
    """Name the first invalid field in a concise 422 response."""
    first = error.errors()[0]
    field = ".".join(str(part) for part in first["loc"] if part != "body")
    detail = f"{field}: {first['msg']}" if field else first["msg"]
    return JSONResponse(status_code=422, content={"detail": detail})


def _model_category(category: str) -> str:
    """Map only explicitly approved backend category names to model categories."""
    if category not in CATEGORY_TO_MODEL:
        accepted = ", ".join(sorted(CATEGORY_TO_MODEL))
        raise HTTPException(status_code=422, detail=f"category must be one of: {accepted}.")
    return CATEGORY_TO_MODEL[category]


def _bounds_error(error: PricingBoundsNotApplicable) -> JSONResponse:
    """Report incompatible merchant bounds and publication cap without a price."""
    return JSONResponse(status_code=422, content={
        "available": False, "reason": "pricing_bounds_not_applicable", "detail": str(error),
    })


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    """Confirm that the JSON model loaded successfully at startup."""
    model = getattr(request.app.state, "portable_model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Portable demand model is not loaded.")
    return {"status": "ok", "model_loaded": True,
            "model_dataset_sha256": model["dataset_sha256"]}


@app.post("/pricing/calculate", response_model=CalculateResponse)
def calculate(payload: CalculateRequest):
    """Expose the existing pricing engine without demand-model inputs."""
    try:
        result = calculate_price(**payload.model_dump())
    except PricingBoundsNotApplicable as error:
        return _bounds_error(error)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {**result, "cap_applied": result["reason"] == "capped_by_last_published_price"}


@app.post("/pricing/predict-demand", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    """Expose raw and clipped predictions from the portable production model."""
    values = payload.model_dump()
    values["category"] = _model_category(values["category"])
    try:
        result = predict_portable_demand(request.app.state.portable_model, **values)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {**result, "demand_level_used": payload.demand_level}


@app.post("/pricing/optimize", response_model=OptimizeResponse)
def optimize(payload: OptimizeRequest, request: Request):
    """Expose B1's candidate search with merchant bounds and prior-price cap."""
    values = payload.model_dump()
    values["category"] = _model_category(values["category"])
    try:
        result = optimize_price(portable_model=request.app.state.portable_model, **values)
    except PricingBoundsNotApplicable as error:
        return _bounds_error(error)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {**result, "cap_applied": result["reason"] == "capped_by_last_published_price"}


@app.post("/pricing/simulate", response_model=SimulateResponse)
def simulate(payload: SimulateRequest):
    """Run existing synthetic interval sales on seeded adaptive listings."""
    category = _model_category(payload.category)
    reason = get_unavailability_reason(payload.remaining_time_hours, payload.stock)
    if reason is not None:
        return {
            "available": False, "reason": reason, "scenarios_run": 0,
            "total_revenue": 0.0, "total_units_sold": 0, "total_wasted": 0,
            "average_realized_discount": None, "average_price": None,
            "scenario_preview": [],
        }
    try:
        return run_sales_simulation(**{**payload.model_dump(), "category": category})
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
