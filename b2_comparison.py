"""Compare the four rule prices with JSON-model optimization on paired simulations."""

import argparse
from pathlib import Path

import pandas as pd

from portable_demand import load_portable_model
from price_optimizer import optimize_price
from pricing_engine import calculate_price
from sales_simulator import (
    B2_PRICING_STRATEGIES, DATASET_COLUMNS, DEFAULT_SCENARIO_COUNT, NONLINEAR_GAMMA,
    PricingSnapshot, Scenario, generate_scenarios, simulate_scenario,
)
from strategy_comparison import (
    FIGURE_SPECS, calculate_strategy_tradeoffs, compare_pricing_strategies,
    export_comparison_results, plot_strategy_comparison, summarize_scenario_strategies,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_JSON = ROOT / "models/retrained/published_original_production_portable.json"
DEFAULT_B2_RESULTS_DIR = ROOT / "results/b2"
DEFAULT_B2_SEED = 2027  # Different from the published training simulation's seed 42.


def _rule_price(snapshot: PricingSnapshot, strategy: str) -> float:
    """Get one published price from the existing pricing engine."""
    listing = snapshot.scenario
    inputs = dict(
        base_price=listing.base_price, total_time=listing.total_time,
        remaining_time=snapshot.remaining_time, stock=snapshot.stock,
        min_discount=listing.min_discount, max_discount=listing.max_discount,
        strategy=strategy, last_published_price=snapshot.last_published_price,
    )
    if strategy == "nonlinear":
        inputs["gamma"] = NONLINEAR_GAMMA
    elif strategy == "adaptive":
        inputs["demand_level"] = snapshot.demand_level
    quote = calculate_price(**inputs)
    if not quote["available"]:
        raise RuntimeError(f"{strategy} returned no price for an available interval.")
    return quote["current_price"]


def fixed(snapshot: PricingSnapshot) -> float:
    """Return the existing fixed-rule price for this interval."""
    return _rule_price(snapshot, "fixed")


def linear(snapshot: PricingSnapshot) -> float:
    """Return the existing linear-rule price for this interval."""
    return _rule_price(snapshot, "linear")


def nonlinear(snapshot: PricingSnapshot) -> float:
    """Return the existing nonlinear-rule price for this interval."""
    return _rule_price(snapshot, "nonlinear")


def adaptive(snapshot: PricingSnapshot) -> float:
    """Return the existing rule-based adaptive price for this interval."""
    return _rule_price(snapshot, "adaptive")


def optimized_price(snapshot: PricingSnapshot, penalty_fraction: float | None = None) -> float:
    """Return the existing optimizer price, optionally varying its penalty for analysis."""
    listing = snapshot.scenario
    penalty_option = ({} if penalty_fraction is None
                      else {"unsold_penalty_fraction": penalty_fraction})
    result = optimize_price(
        portable_model=snapshot.portable_model,
        base_price=listing.base_price, total_time=listing.total_time,
        remaining_time=snapshot.remaining_time, stock=snapshot.stock,
        min_discount=listing.min_discount, max_discount=listing.max_discount,
        category=listing.category, day=snapshot.timestamp.weekday(),
        hour=snapshot.timestamp.hour, demand_level=snapshot.demand_level,
        last_published_price=snapshot.last_published_price,
        **penalty_option,
    )
    if not result["available"]:
        raise RuntimeError("ml_based returned no price for an available interval.")
    return result["current_price"]


def ml_based(snapshot: PricingSnapshot) -> float:
    """Return the existing optimizer's default price using the JSON demand model."""
    return optimized_price(snapshot)


PRICE_STRATEGIES = {
    "fixed": fixed,
    "linear": linear,
    "nonlinear": nonlinear,
    "adaptive": adaptive,
    "ml_based": ml_based,
}


def simulate_shared_scenarios(
    scenarios: list[Scenario], portable_model: dict, seed: int, *, cairo_peaks: bool = False,
) -> pd.DataFrame:
    """Run the identical scenario and customer draws through all five strategies."""
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("scenarios must be a nonempty shared list.")
    identifiers = [scenario.scenario_id for scenario in scenarios]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("scenario_id values must be unique in the shared list.")
    observations = []
    for scenario in scenarios:
        trajectories = simulate_scenario(
            scenario, seed, cairo_peaks=cairo_peaks,
            price_strategies=PRICE_STRATEGIES, portable_model=portable_model,
        )
        for strategy in B2_PRICING_STRATEGIES:
            observations.extend(trajectories[strategy])
    frame = pd.DataFrame.from_records(observations, columns=DATASET_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def b2_results(
    scenario_count: int = DEFAULT_SCENARIO_COUNT, seed: int = DEFAULT_B2_SEED, *,
    cairo_peaks: bool = False, model_json: str | Path = DEFAULT_MODEL_JSON,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate one seeded scenario list and summarize its five paired outcomes."""
    model = load_portable_model(model_json)
    scenarios = generate_scenarios(scenario_count, seed)
    frame = simulate_shared_scenarios(scenarios, model, seed, cairo_peaks=cairo_peaks)
    scenario_summary = summarize_scenario_strategies(
        frame, expected_strategies=B2_PRICING_STRATEGIES,
    )
    strategy_summary = compare_pricing_strategies(
        scenario_summary, expected_strategies=B2_PRICING_STRATEGIES,
    )
    return frame, scenario_summary, strategy_summary


def report_table(strategy_summary: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Label and name the five simulated B2 comparison columns clearly."""
    return pd.DataFrame({
        "result_type": "simulated",
        "seed": seed,
        "scenario_count": strategy_summary["scenario_count"],
        "strategy": strategy_summary["strategy"],
        "revenue": strategy_summary["total_revenue_egp"].round(2),
        "sold": strategy_summary["total_units_sold"],
        "wasted": strategy_summary["total_waste"],
        "avg_discount_percent": strategy_summary["average_discount_pct"].round(4),
    })


def main() -> None:
    """Write the simulated B2 table, audit CSV and four paired bar charts."""
    parser = argparse.ArgumentParser(description="Compare five pricing strategies on paired simulated listings.")
    parser.add_argument("--scenario-count", type=int, default=DEFAULT_SCENARIO_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_B2_SEED)
    parser.add_argument("--cairo-peaks", action="store_true")
    parser.add_argument("--model-json", type=Path, default=DEFAULT_MODEL_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_B2_RESULTS_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    expected = [args.output_dir / "strategy_comparison.csv", args.output_dir / "scenario_comparison.csv"]
    expected.extend(args.output_dir / "figures" / name for name, *_ in FIGURE_SPECS)
    if not args.overwrite and any(path.exists() for path in expected):
        parser.error("B2 output already exists. Choose another --output-dir or pass --overwrite.")
    frame, scenarios, strategies = b2_results(
        args.scenario_count, args.seed, cairo_peaks=args.cairo_peaks,
        model_json=args.model_json,
    )
    table = report_table(strategies, args.seed)
    tradeoffs = calculate_strategy_tradeoffs(strategies, expected_strategies=B2_PRICING_STRATEGIES)
    print(f"SIMULATED B2: {len(frame):,} intervals, {args.scenario_count} shared scenarios, "
          f"seed {args.seed}; source model {args.model_json.name}.")
    print(table.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print("SIMULATED changes versus fixed (revenue is not profit):")
    print(tradeoffs.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    audited_scenarios = scenarios.assign(result_type="simulated", seed=args.seed)
    csv_paths = export_comparison_results(
        table, audited_scenarios, args.output_dir, overwrite=args.overwrite,
        strategy_float_format="%.4f",
    )
    png_paths = plot_strategy_comparison(
        strategies, args.output_dir / "figures", overwrite=args.overwrite,
        expected_strategies=B2_PRICING_STRATEGIES,
    )
    for path in (*csv_paths, *png_paths):
        print(f"Saved {path} ({path.stat().st_size:,} bytes).")


if __name__ == "__main__":
    main()
