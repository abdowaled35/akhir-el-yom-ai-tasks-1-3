"""Generate synthetic selling conditions and simulate interval sales for Akhir El-Yom.

The category ranges are simulation assumptions, not market statistics or food
safety guidance. Listing duration describes a selling window.
"""

import argparse
import csv
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
from sys import float_info
from tempfile import NamedTemporaryFile
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np

from pricing_engine import calculate_price, strategy_discount, validate_inputs


# Inclusive ranges in EGP per unit, units of stock, and listing hours.
CATEGORY_RANGES = {
    "bakery": {"price": (20, 100), "stock": (5, 50), "hours": (2, 8)},
    "meals": {"price": (60, 250), "stock": (5, 40), "hours": (2, 6)},
    "fruits": {"price": (20, 120), "stock": (10, 60), "hours": (4, 24)},
    "dairy": {"price": (15, 100), "stock": (5, 40), "hours": (4, 24)},
}
DEFAULT_REFERENCE_DATE = date(2026, 1, 5)
START_WINDOW_DAYS = 7
INTERVAL_MINUTES = 15
INTERVALS_PER_HOUR = 60 // INTERVAL_MINUTES
INTERVAL_DURATION = timedelta(minutes=INTERVAL_MINUTES)

# Synthetic mean potential customer arrivals per 15-minute interval.
DEMAND_RATES = {"low": 2.0, "medium": 4.0, "high": 7.0}

# Optional synthetic arrival assumptions, interpreted in Cairo local time.
CAIRO_LUNCH = (12, 15, 1.35)
CAIRO_DINNER = (19, 22, 1.50)
CAIRO_WEEKEND_DAYS = (4, 5)  # Monday = 0.
CAIRO_WEEKEND_FACTOR = 1.15

# Synthetic probabilities of the next demand level given the current level.
DEMAND_TRANSITIONS = {
    "low":    {"low": 0.80, "medium": 0.20, "high": 0.00},
    "medium": {"low": 0.10, "medium": 0.80, "high": 0.10},
    "high":   {"low": 0.00, "medium": 0.20, "high": 0.80},
}

# Synthetic customer response to a relative discount.
PRICE_SENSITIVITIES = (0.5, 1.0, 1.5)
BASE_PURCHASE_PROBABILITY = 0.20
DISCOUNT_EFFECT = 0.50

# Fixed uses the engine's default. Adaptive receives demand from each interval.
PRICING_STRATEGIES = ("fixed", "linear", "nonlinear", "adaptive")
B2_PRICING_STRATEGIES = (*PRICING_STRATEGIES, "ml_based")
NONLINEAR_GAMMA = 2.0

DATASET_COLUMNS = (
    "scenario_id", "category", "base_price", "total_time", "initial_stock",
    "strategy", "price", "discount", "min_discount", "max_discount", "remaining_time",
    "timestamp", "day", "hour", "demand", "price_sensitivity", "stock",
    "units_sold", "revenue", "remaining_stock", "waste",
)
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "published" / "synthetic_sales.csv"
DEFAULT_SCENARIO_COUNT = 240
TARGET_OBSERVATIONS = 12_000


@dataclass(frozen=True)
class Scenario:
    """Starting conditions shared by all pricing strategies for one product."""

    scenario_id: str
    category: str
    base_price: float
    initial_stock: int
    total_time: float
    start_timestamp: datetime
    expiry_timestamp: datetime
    min_discount: float
    max_discount: float
    price_sensitivity: float
    initial_demand: str


def generate_scenarios(
    count: int, seed: int = 42, *, reference_date: date = DEFAULT_REFERENCE_DATE
) -> list[Scenario]:
    """Generate count scenarios with starts in the UTC week beginning on reference_date.

    Count must be a positive integer. Any integer seed is supported. IDs are
    unique within the returned list. Each call uses its own random generator.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if not isinstance(reference_date, date) or isinstance(reference_date, datetime):
        raise ValueError("reference_date must be a date without a time component.")

    origin = datetime.combine(reference_date, time.min, tzinfo=timezone.utc)
    interval = timedelta(minutes=INTERVAL_MINUTES)
    start_slots = START_WINDOW_DAYS * 24 * INTERVALS_PER_HOUR
    rng = Random(seed)
    scenarios = []

    for number in range(1, count + 1):
        category = rng.choice(tuple(CATEGORY_RANGES))
        limits = CATEGORY_RANGES[category]
        low_price, high_price = limits["price"]
        base_price = rng.randint(low_price * 100, high_price * 100) / 100
        initial_stock = rng.randint(*limits["stock"])
        low_hours, high_hours = limits["hours"]
        duration_slots = rng.randint(low_hours * INTERVALS_PER_HOUR, high_hours * INTERVALS_PER_HOUR)
        try:
            start = origin + rng.randrange(start_slots) * interval
            expiry = start + duration_slots * interval
        except OverflowError as error:
            raise ValueError("reference_date places a generated timestamp outside the datetime range.") from error

        scenarios.append(Scenario(
            scenario_id=f"S{number:05d}",
            category=category,
            base_price=base_price,
            initial_stock=initial_stock,
            total_time=duration_slots / INTERVALS_PER_HOUR,
            start_timestamp=start,
            expiry_timestamp=expiry,
            min_discount=rng.randint(10, 30) / 100,
            max_discount=rng.randint(40, 80) / 100,
            price_sensitivity=rng.choice(PRICE_SENSITIVITIES),
            initial_demand=rng.choice(("low", "medium", "high")),
        ))

    return scenarios


@dataclass(frozen=True)
class IntervalDemand:
    """External conditions for the selling interval starting at timestamp (UTC)."""

    timestamp: datetime
    remaining_time: float
    demand: str
    potential_customers: int


def _validate_demand(demand: str) -> None:
    if not isinstance(demand, str) or demand not in DEMAND_RATES:
        raise ValueError("demand must be low, medium, or high.")


def sample_customer_count(
    demand: str, rng: np.random.Generator, *, shopping_timestamp: datetime | None = None
) -> int:
    """Draw interval arrivals, optionally applying the Cairo shopping profile."""
    _validate_demand(demand)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a NumPy random Generator.")
    rate = DEMAND_RATES[demand]
    if shopping_timestamp is not None:
        if shopping_timestamp.utcoffset() is None:
            raise ValueError("The shopping interval must have a timezone.")
        local = shopping_timestamp.astimezone(ZoneInfo("Africa/Cairo"))
        for start, end, factor in (CAIRO_LUNCH, CAIRO_DINNER):
            if start <= local.hour < end:
                rate *= factor
                break
        if local.weekday() in CAIRO_WEEKEND_DAYS:
            rate *= CAIRO_WEEKEND_FACTOR
    return int(rng.poisson(rate))


def _next_demand(demand: str, rng: np.random.Generator) -> str:
    """Draw the next level from the current level's synthetic transition row."""
    row = DEMAND_TRANSITIONS[demand]
    return str(rng.choice(tuple(row), p=tuple(row.values())))


def _listing_interval_count(scenario: Scenario) -> int:
    """Validate the UTC selling window and return its exact number of intervals."""
    for field in ("start_timestamp", "expiry_timestamp"):
        timestamp = getattr(scenario, field)
        if not isinstance(timestamp, datetime) or timestamp.utcoffset() != timedelta(0):
            raise ValueError(f"{field} must be a timezone-aware UTC datetime.")
        if timestamp.minute % INTERVAL_MINUTES or timestamp.second or timestamp.microsecond:
            raise ValueError(f"{field} must fall on a 15-minute boundary.")

    duration = scenario.expiry_timestamp - scenario.start_timestamp
    if duration <= timedelta(0):
        raise ValueError("expiry_timestamp must be later than start_timestamp.")
    interval_count = duration // INTERVAL_DURATION
    hours = scenario.total_time
    if isinstance(hours, bool) or not isinstance(hours, (int, float)):
        raise ValueError("total_time must be a number of hours.")
    if hours != interval_count / INTERVALS_PER_HOUR:
        raise ValueError("total_time must match the duration from start_timestamp to expiry_timestamp.")
    return interval_count


def _validate_scenario_identity(scenario: Scenario) -> None:
    if not isinstance(scenario, Scenario):
        raise ValueError("scenario must be a Scenario instance.")
    if not isinstance(scenario.scenario_id, str) or not scenario.scenario_id.strip():
        raise ValueError("scenario_id must be a nonempty string.")


def _validate_profile_inputs(scenario: Scenario, seed: int) -> int:
    """Check shared profile inputs and return the number of selling intervals."""
    _validate_scenario_identity(scenario)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    _validate_demand(scenario.initial_demand)
    return _listing_interval_count(scenario)


def _scenario_seed_sequence(scenario_id: str, seed: int) -> np.random.SeedSequence:
    """Return a fresh, stable root for the scenario's independent random streams."""
    key = f"{seed:x}:{scenario_id}".encode("utf-8")
    scenario_seed = int.from_bytes(sha256(key).digest(), "big")
    return np.random.SeedSequence(scenario_seed)


def generate_demand_profile(
    scenario: Scenario, seed: int = 42, *, cairo_peaks: bool = False
) -> list[IntervalDemand]:
    """Generate a full UTC demand profile shared by all strategies for this scenario."""
    interval_count = _validate_profile_inputs(scenario, seed)
    demand = scenario.initial_demand
    transition_seed, arrival_seed = _scenario_seed_sequence(scenario.scenario_id, seed).spawn(2)
    transition_rng = np.random.default_rng(transition_seed)
    arrival_rng = np.random.default_rng(arrival_seed)

    start = scenario.start_timestamp.astimezone(timezone.utc)
    profile = []
    for index in range(interval_count):
        if index > 0:
            demand = _next_demand(demand, transition_rng)
        timestamp = start + index * INTERVAL_DURATION
        profile.append(IntervalDemand(
            timestamp=timestamp,
            remaining_time=(interval_count - index) / INTERVALS_PER_HOUR,
            demand=demand,
            potential_customers=sample_customer_count(
                demand, arrival_rng, shopping_timestamp=timestamp if cairo_peaks else None
            ),
        ))
    return profile


@dataclass(frozen=True)
class IntervalPurchaseDraws:
    """One uniform draw per potential customer in the interval starting at timestamp."""

    timestamp: datetime
    customer_draws: tuple[float, ...]


def _validate_finite_number(field: str, value: float) -> None:
    """Accept Python integers and finite floats, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number (int or float).")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{field} must be finite.")


def _validate_price_sensitivity(price_sensitivity: float) -> None:
    _validate_finite_number("price_sensitivity", price_sensitivity)
    if price_sensitivity not in PRICE_SENSITIVITIES:
        raise ValueError("price_sensitivity must be 0.5, 1.0, or 1.5.")


def calculate_purchase_probability(discount: float, price_sensitivity: float) -> float:
    """Return one potential customer's willingness probability at a relative discount.

    This synthetic model is separate from the proposal's pricing equation. Its
    coefficients have not been calibrated on customer data. The baseline is 0.20
    at zero discount, and greater sensitivity increases the discount response.
    Absolute price has no separate effect. Demand already determines arrivals.
    """
    _validate_finite_number("discount", discount)
    if not 0 <= discount <= 1:
        raise ValueError("discount must be between 0 and 1 inclusive.")
    _validate_price_sensitivity(price_sensitivity)
    probability = BASE_PURCHASE_PROBABILITY + DISCOUNT_EFFECT * price_sensitivity * discount
    return float(min(1.0, max(0.0, probability)))


def _validate_demand_profile(
    scenario: Scenario, demand_profile: list[IntervalDemand], interval_count: int
) -> None:
    """Require a complete, ordered UTC profile on the scenario's selling grid."""
    if not isinstance(demand_profile, list):
        raise ValueError("demand_profile must be a list of IntervalDemand objects.")
    if len(demand_profile) != interval_count:
        raise ValueError("demand_profile must contain one entry for every selling interval.")
    start = scenario.start_timestamp.astimezone(timezone.utc)
    for index, interval in enumerate(demand_profile):
        if not isinstance(interval, IntervalDemand):
            raise ValueError(f"demand_profile[{index}] must be an IntervalDemand.")
        timestamp = interval.timestamp
        if not isinstance(timestamp, datetime) or timestamp.utcoffset() != timedelta(0):
            raise ValueError(f"demand_profile[{index}].timestamp must be a timezone-aware UTC datetime.")
        if timestamp != start + index * INTERVAL_DURATION:
            raise ValueError(f"demand_profile[{index}].timestamp does not match the selling interval.")
        _validate_finite_number("remaining_time", interval.remaining_time)
        if interval.remaining_time != (interval_count - index) / INTERVALS_PER_HOUR:
            raise ValueError(f"demand_profile[{index}].remaining_time does not match the selling interval.")
        _validate_demand(interval.demand)
        if index == 0 and interval.demand != scenario.initial_demand:
            raise ValueError("The first interval's demand must match scenario.initial_demand.")
        count = interval.potential_customers
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"demand_profile[{index}].potential_customers must be a nonnegative integer.")


def generate_purchase_draws(
    scenario: Scenario, demand_profile: list[IntervalDemand], seed: int = 42
) -> list[IntervalPurchaseDraws]:
    """Draw once per arrival for the full profile. Every strategy reuses these draws.

    A customer is willing to buy when their draw is below the purchase probability.
    """
    interval_count = _validate_profile_inputs(scenario, seed)
    _validate_demand_profile(scenario, demand_profile, interval_count)
    # Children 0 and 1 drive demand transitions and arrivals. Child 2 is for purchases.
    purchase_seed = _scenario_seed_sequence(scenario.scenario_id, seed).spawn(3)[2]
    rng = np.random.default_rng(purchase_seed)
    return [
        IntervalPurchaseDraws(
            timestamp=interval.timestamp,
            customer_draws=tuple(rng.random(interval.potential_customers).tolist()),
        )
        for interval in demand_profile
    ]


@dataclass(frozen=True)
class IntervalSalesResult:
    """Sales, revenue and closing inventory for one completed selling interval."""

    purchase_probability: float
    willing_customers: int
    units_sold: int
    revenue: float
    remaining_stock: int
    waste: int


@dataclass(frozen=True)
class PricingSnapshot:
    """Current listing state supplied to each B2 strategy's price function."""

    scenario: Scenario
    timestamp: datetime
    remaining_time: float
    stock: int
    demand_level: str
    last_published_price: float | None
    portable_model: dict


def _validate_customer_draws(customer_draws: tuple[float, ...] | list[float]) -> None:
    if not isinstance(customer_draws, (tuple, list)):
        raise ValueError("customer_draws must be a tuple or list of numbers.")
    for index, draw in enumerate(customer_draws):
        _validate_finite_number(f"customer_draws[{index}]", draw)
        if not 0 <= draw < 1:
            raise ValueError(f"customer_draws[{index}] must be at least 0 and less than 1.")


def count_willing_customers(
    customer_draws: tuple[float, ...] | list[float], purchase_probability: float
) -> int:
    """Count pre-generated customer draws strictly below the purchase probability."""
    _validate_finite_number("purchase_probability", purchase_probability)
    if not 0 <= purchase_probability <= 1:
        raise ValueError("purchase_probability must be between 0 and 1 inclusive.")
    _validate_customer_draws(customer_draws)
    return sum(1 for draw in customer_draws if draw < purchase_probability)


def _validate_quantity(field: str, value: int) -> None:
    """Require a nonnegative integer quantity, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer.")


def calculate_units_sold(willing_customers: int, stock: int) -> int:
    """Assume each willing customer buys one unit while stock is available."""
    _validate_quantity("willing_customers", willing_customers)
    _validate_quantity("stock", stock)
    return int(min(willing_customers, stock))


def calculate_revenue(price: float, units_sold: int) -> float:
    """Return unit price times units sold, before costs and without currency rounding."""
    _validate_finite_number("price", price)
    if price < 0:
        raise ValueError("price must be nonnegative.")
    _validate_quantity("units_sold", units_sold)

    # Multiply before converting to float so a large integer quantity can have a small price.
    numerator, denominator = price.as_integer_ratio()
    try:
        revenue = (numerator * units_sold) / denominator
    except OverflowError as error:
        raise ValueError("revenue exceeds the finite float range.") from error
    if not isfinite(revenue):
        raise ValueError("revenue must be finite.")
    return revenue


def simulate_sales_interval(
    *,
    price: float,
    discount: float,
    stock: int,
    remaining_time: float,
    price_sensitivity: float,
    customer_draws: tuple[float, ...] | list[float],
) -> IntervalSalesResult:
    """Simulate one 15-minute interval from its opening stock, supplied price and draws."""
    _validate_finite_number("remaining_time", remaining_time)
    if remaining_time <= 0:
        raise ValueError("remaining_time must be positive at the start of a selling interval.")
    interval_hours = 1 / INTERVALS_PER_HOUR
    if isinstance(remaining_time, float) and remaining_time % interval_hours != 0:
        raise ValueError("remaining_time must be a multiple of 0.25 hours.")

    probability = calculate_purchase_probability(discount, price_sensitivity)
    willing_customers = count_willing_customers(customer_draws, probability)
    units_sold = calculate_units_sold(willing_customers, stock)
    revenue = calculate_revenue(price, units_sold)

    stock_after_sales = stock - units_sold
    waste = stock_after_sales if remaining_time == interval_hours else 0
    remaining_stock = stock_after_sales - waste
    if units_sold + remaining_stock + waste != stock:
        raise RuntimeError("Sales, remaining stock and waste must add up to opening stock.")

    return IntervalSalesResult(
        purchase_probability=probability,
        willing_customers=willing_customers,
        units_sold=units_sold,
        revenue=revenue,
        remaining_stock=remaining_stock,
        waste=waste,
    )


def _pricing_inputs(
    scenario: Scenario, strategy: str, remaining_time: float, stock: int, demand: str
) -> dict:
    """Build exactly the arguments accepted by the selected pricing strategy."""
    inputs = {
        "base_price": scenario.base_price,
        "total_time": scenario.total_time,
        "remaining_time": remaining_time,
        "stock": stock,
        "min_discount": scenario.min_discount,
        "max_discount": scenario.max_discount,
        "strategy": strategy,
    }
    if strategy == "nonlinear":
        inputs["gamma"] = NONLINEAR_GAMMA
    elif strategy == "adaptive":
        inputs["demand_level"] = demand
    return inputs


def _validate_purchase_profile(
    demand_profile: list[IntervalDemand], purchase_draws: list[IntervalPurchaseDraws]
) -> None:
    """Check every purchase interval against the already validated demand profile."""
    if not isinstance(purchase_draws, list) or len(purchase_draws) != len(demand_profile):
        raise ValueError("purchase_draws must be a list covering every demand interval.")
    for index, (demand, purchases) in enumerate(zip(demand_profile, purchase_draws, strict=True)):
        if not isinstance(purchases, IntervalPurchaseDraws):
            raise ValueError(f"purchase_draws[{index}] must be an IntervalPurchaseDraws.")
        timestamp = purchases.timestamp
        if (not isinstance(timestamp, datetime) or timestamp.utcoffset() != timedelta(0)
                or timestamp != demand.timestamp):
            raise ValueError(f"purchase_draws[{index}].timestamp must match the demand timestamp in UTC.")
        draws = purchases.customer_draws
        if not isinstance(draws, tuple) or len(draws) != demand.potential_customers:
            raise ValueError(f"purchase_draws[{index}] must have a tuple with one draw per potential customer.")
        _validate_customer_draws(draws)


def historical_simulation_quote(inputs: dict) -> dict:
    """Replay a sellable interval from the archived, pre-publication experiment."""
    validate_inputs(**inputs)
    if inputs["remaining_time"] == 0 or inputs["stock"] == 0:
        raise ValueError("Historical simulation rows must describe a sellable interval.")
    rate = strategy_discount(
        inputs["strategy"], inputs["total_time"], inputs["remaining_time"], inputs["min_discount"],
        inputs["max_discount"], inputs.get("demand_level"), inputs.get("gamma"), inputs.get("fixed_discount_rate"),
    )
    return {"available": True, "current_price": inputs["base_price"] * (1 - rate), "discount": rate}


def simulate_strategy(
    scenario: Scenario,
    strategy: str,
    demand_profile: list[IntervalDemand],
    purchase_draws: list[IntervalPurchaseDraws],
    *, historical_quotes: bool = False,
    price_strategy: Callable[[PricingSnapshot], float] | None = None,
    portable_model: dict | None = None,
    pricing_total_time: float | None = None,
) -> list[dict]:
    """Simulate a selling window; optionally price against its original listing duration."""
    _validate_scenario_identity(scenario)
    allowed = B2_PRICING_STRATEGIES if price_strategy is not None else PRICING_STRATEGIES
    if not isinstance(strategy, str) or strategy not in allowed:
        raise ValueError(f"strategy must be one of: {', '.join(allowed)}.")
    if price_strategy is not None and (not callable(price_strategy) or portable_model is None):
        raise ValueError("B2 price_strategy requires a callable and portable_model.")
    if price_strategy is not None and historical_quotes:
        raise ValueError("B2 strategies cannot use historical quotes.")
    if not isinstance(scenario.category, str) or scenario.category not in CATEGORY_RANGES:
        raise ValueError("category must be one of the configured scenario categories.")
    _validate_quantity("initial_stock", scenario.initial_stock)
    _validate_price_sensitivity(scenario.price_sensitivity)
    _validate_demand(scenario.initial_demand)
    interval_count = _listing_interval_count(scenario)
    stock = int(scenario.initial_stock)
    validation_strategy = "fixed" if strategy == "ml_based" else strategy
    pricing_duration = scenario.total_time if pricing_total_time is None else pricing_total_time
    initial_inputs = _pricing_inputs(scenario, validation_strategy, scenario.total_time, stock,
                                     scenario.initial_demand)
    initial_inputs["total_time"] = pricing_duration
    validate_inputs(**initial_inputs)
    if scenario.base_price > float_info.max:
        raise ValueError("base_price exceeds the finite float range.")
    _validate_demand_profile(scenario, demand_profile, interval_count)
    _validate_purchase_profile(demand_profile, purchase_draws)

    last_published_price = None
    observations = []
    for interval, purchases in zip(demand_profile, purchase_draws, strict=True):
        if stock == 0:
            break
        if price_strategy is not None:
            snapshot = PricingSnapshot(scenario, interval.timestamp, interval.remaining_time, stock,
                                       interval.demand, last_published_price, portable_model)
            proposed_price = price_strategy(snapshot)
            _validate_finite_number("current_price", proposed_price)
            base = Decimal(str(scenario.base_price))
            price_amount = Decimal(str(proposed_price))
            if price_amount != price_amount.quantize(Decimal("0.01")):
                raise ValueError(f"{strategy} returned a price outside whole piastres.")
            lower = base * (1 - Decimal(str(scenario.max_discount)))
            upper = base * (1 - Decimal(str(scenario.min_discount)))
            if not lower <= price_amount <= upper:
                raise ValueError(f"{strategy} returned a price outside merchant discount bounds.")
            if last_published_price is not None and proposed_price > last_published_price:
                raise ValueError(f"{strategy} increased the last published price.")
            quote = {"available": True, "current_price": proposed_price,
                     "discount": float((base - price_amount) / base)}
        else:
            inputs = _pricing_inputs(scenario, strategy, interval.remaining_time, stock, interval.demand)
            inputs["total_time"] = pricing_duration
            if historical_quotes:
                quote = historical_simulation_quote(inputs)
            else:
                quote = calculate_price(**inputs, last_published_price=last_published_price)
        if quote.get("available") is not True:
            raise RuntimeError(
                f"Pricing engine returned unavailable for {scenario.scenario_id}, {strategy}, "
                f"{interval.timestamp.isoformat()} with stock {stock}: {quote.get('reason')}."
            )
        price, discount = quote.get("current_price"), quote.get("discount")
        _validate_finite_number("current_price", price)
        _validate_finite_number("discount", discount)
        if not scenario.min_discount <= discount <= scenario.max_discount:
            raise ValueError("Pricing engine returned a discount outside the merchant limits.")

        sales = simulate_sales_interval(
            price=price, discount=discount, stock=stock, remaining_time=interval.remaining_time,
            price_sensitivity=scenario.price_sensitivity, customer_draws=purchases.customer_draws,
        )
        timestamp = interval.timestamp.astimezone(timezone.utc)
        observations.append({
            "scenario_id": str(scenario.scenario_id),
            "category": str(scenario.category),
            "base_price": float(scenario.base_price),
            "total_time": float(scenario.total_time),
            "initial_stock": int(scenario.initial_stock),
            "strategy": str(strategy),
            "price": float(price),
            "discount": float(discount),
            "min_discount": float(scenario.min_discount),
            "max_discount": float(scenario.max_discount),
            "remaining_time": float(interval.remaining_time),
            "timestamp": timestamp,
            "day": timestamp.weekday(),
            "hour": timestamp.hour,
            "demand": str(interval.demand),
            "price_sensitivity": float(scenario.price_sensitivity),
            "stock": stock,
            "units_sold": sales.units_sold,
            "revenue": sales.revenue,
            "remaining_stock": sales.remaining_stock,
            "waste": sales.waste,
        })
        stock = sales.remaining_stock
        last_published_price = price
    return observations


def simulate_scenario(
    scenario: Scenario, seed: int = 42, *, cairo_peaks: bool = False, historical_quotes: bool = False,
    price_strategies: dict[str, Callable[[PricingSnapshot], float]] | None = None,
    portable_model: dict | None = None,
) -> dict[str, list[dict]]:
    """Run each pricing strategy on the same customers, with its own opening inventory."""
    demand_profile = generate_demand_profile(scenario, seed, cairo_peaks=cairo_peaks)
    purchase_draws = generate_purchase_draws(scenario, demand_profile, seed)
    strategies = PRICING_STRATEGIES if price_strategies is None else tuple(price_strategies)
    if price_strategies is not None and strategies != B2_PRICING_STRATEGIES:
        raise ValueError("B2 price_strategies must contain the four rules and ml_based in order.")
    return {
        strategy: simulate_strategy(scenario, strategy, demand_profile, purchase_draws,
                                    historical_quotes=historical_quotes,
                                    price_strategy=None if price_strategies is None else price_strategies[strategy],
                                    portable_model=portable_model)
        for strategy in strategies
    }


def generate_dataset(
    scenario_count: int = DEFAULT_SCENARIO_COUNT, seed: int = 42, *, cairo_peaks: bool = False,
    historical_quotes: bool = False,
) -> list[dict]:
    """Return all observations for exactly scenario_count generated scenarios, in order."""
    observations = []
    for scenario in generate_scenarios(scenario_count, seed):
        trajectories = simulate_scenario(scenario, seed, cairo_peaks=cairo_peaks, historical_quotes=historical_quotes)
        for strategy in PRICING_STRATEGIES:
            rows = trajectories[strategy]
            if not rows or rows[0]["stock"] != scenario.initial_stock or rows[-1]["remaining_stock"] != 0:
                raise ValueError(f"Incomplete trajectory for {scenario.scenario_id}, {strategy}.")
            observations.extend(rows)
    return observations


def _validate_export_rows(observations: list[dict]) -> None:
    """Check the observation schema, basic selling conditions and unique row identities."""
    if not isinstance(observations, list) or not observations:
        raise ValueError("observations must be a nonempty list of observation dictionaries.")
    identities = set()
    required_fields = set(DATASET_COLUMNS)
    text_columns = {"scenario_id", "category", "strategy", "demand"}
    quantity_columns = {"initial_stock", "day", "hour", "stock", "units_sold", "remaining_stock", "waste"}
    for index, row in enumerate(observations, start=1):
        if not isinstance(row, dict) or row.keys() != required_fields:
            raise ValueError(f"Observation {index} must have exactly the approved 21 fields.")
        for field in DATASET_COLUMNS:
            value = row[field]
            if field in text_columns:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Observation {index}: {field} must be a nonempty string.")
            elif field in quantity_columns:
                _validate_quantity(field, value)
            elif field == "timestamp":
                if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
                    raise ValueError(f"Observation {index}: timestamp must be a timezone-aware UTC datetime.")
            else:
                _validate_finite_number(field, value)
        if row["stock"] == 0 or not 0 < row["remaining_time"] <= row["total_time"]:
            raise ValueError(f"Observation {index} is outside a sellable interval.")
        if not 0 <= row["min_discount"] <= row["discount"] <= row["max_discount"] <= 1:
            raise ValueError(f"Observation {index} has invalid discount fractions.")
        identity = (row["scenario_id"], row["strategy"], row["timestamp"])
        if identity in identities:
            raise ValueError(f"Duplicate observation identity: {identity}.")
        identities.add(identity)


def export_dataset_csv(
    observations: list[dict], output_path: str | Path = DEFAULT_DATASET_PATH, *, overwrite: bool = False
) -> Path:
    """Validate observations and publish a complete UTF-8 CSV, preserving existing files by default."""
    path = Path(output_path)
    if not overwrite and path.exists():
        raise FileExistsError(f"{path} already exists. Choose another path or request overwrite.")
    _validate_export_rows(observations)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stage:
        temporary_path = Path(stage.name)
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=DATASET_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in observations:
                stamp = row["timestamp"].isoformat().removesuffix("+00:00") + "Z"
                writer.writerow({**row, "timestamp": stamp})
        if overwrite:
            temporary_path.replace(path)
        elif os.name == "nt":
            # On Windows rename fails if another writer has claimed the destination.
            temporary_path.rename(path)
        else:
            # POSIX rename replaces existing files, but creating a hard link never does.
            path.hardlink_to(temporary_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def main() -> None:
    """Generate the project dataset, extending the scenario count if the target is missed."""
    parser = argparse.ArgumentParser(description="Generate the synthetic Akhir El-Yom sales dataset.")
    parser.add_argument("--scenario-count", type=int, default=DEFAULT_SCENARIO_COUNT,
                        help="Starting number of complete scenarios (default: 240).")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible generation seed (default: 42).")
    parser.add_argument("--cairo-peaks", action="store_true",
                        help="Apply synthetic lunch, dinner and Fri/Sat arrival multipliers in Africa/Cairo time.")
    parser.add_argument("--output", type=Path,
                        help="CSV destination (default: under data/published, optionally in cairo_peaks/).")
    parser.add_argument("--historical-quotes", action="store_true",
                        help="Replay the pre-A1 experiment; requires an explicit --output.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace the selected output file.")
    args = parser.parse_args()
    if args.historical_quotes and args.output is None:
        parser.error("Use --output for an explicit historical replay destination.")
    if args.output is None:
        args.output = (DEFAULT_DATASET_PATH.parent / "cairo_peaks" / DEFAULT_DATASET_PATH.name
                       if args.cairo_peaks else DEFAULT_DATASET_PATH)
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Use another --output or pass --overwrite.")
    count = args.scenario_count
    try:
        options = dict(cairo_peaks=args.cairo_peaks, historical_quotes=args.historical_quotes)
        observations = generate_dataset(count, args.seed, **options)
        while len(observations) < TARGET_OBSERVATIONS:
            shortfall = TARGET_OBSERVATIONS - len(observations)
            print(f"{len(observations):,} observations from {count} scenarios, short by {shortfall:,}.")
            count = (count * TARGET_OBSERVATIONS + len(observations) - 1) // len(observations)
            # Rebuild one full run with the same seed. Never append overlapping batches.
            observations = generate_dataset(count, args.seed, **options)
        path = export_dataset_csv(observations, args.output, overwrite=args.overwrite)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved {len(observations):,} synthetic observations from {count} scenarios to {path}.")


if __name__ == "__main__":
    main()
