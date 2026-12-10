"""Compare complete synthetic pricing trajectories across shared scenarios."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from demand_model import load_dataset, validate_dataset
from pricing_engine import calculate_price
from sales_simulator import (
    B2_PRICING_STRATEGIES, DEFAULT_DATASET_PATH, INTERVAL_MINUTES, NONLINEAR_GAMMA,
    PRICING_STRATEGIES, historical_simulation_quote,
)


DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "published"
FIGURE_SPECS = (
    ("revenue_comparison.png", "total_revenue_egp", "Total revenue (EGP)", "Revenue", "{:,.2f}"),
    ("sold_stock_comparison.png", "total_units_sold", "Units sold", "Sold stock", "{:,.0f}"),
    ("waste_comparison.png", "total_waste", "Wasted units", "Waste", "{:,.0f}"),
    ("average_discount_comparison.png", "average_discount_pct",
     "Scenario-weighted average discount (%)", "Average discount", "{:,.2f}%"),
)
STRATEGY_COLORS = ("#4477AA", "#228833", "#EEAA33", "#AA3377", "#8833AA")


def validate_comparison_dataset(
    frame: pd.DataFrame, *, historical_quotes: bool = False,
    expected_strategies: tuple[str, ...] = PRICING_STRATEGIES,
) -> None:
    """Check complete paired paths, shared conditions, inventory and recorded prices."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("frame must be a pandas DataFrame with the approved observation schema.")
    if expected_strategies not in (PRICING_STRATEGIES, B2_PRICING_STRATEGIES):
        raise ValueError("expected_strategies must be the four rules or the five B2 strategies.")
    if expected_strategies == B2_PRICING_STRATEGIES:
        # The Task 3 training schema allows only the original four labels.
        validate_dataset(frame.loc[frame["strategy"].isin(PRICING_STRATEGIES)].copy())
        ml_rows = frame.loc[frame["strategy"].eq("ml_based")].copy()
        ml_rows["strategy"] = "fixed"
        validate_dataset(ml_rows)
    else:
        validate_dataset(frame)
    if set(frame["strategy"]) != set(expected_strategies):
        raise ValueError("The dataset must contain exactly the selected strategies.")
    groups = frame.groupby(["scenario_id", "strategy"], sort=False)
    scenario_strategies = frame.groupby("scenario_id")["strategy"].agg(lambda values: set(values))
    if not scenario_strategies.map(lambda values: values == set(expected_strategies)).all():
        raise ValueError("Every scenario must contain all selected pricing strategies.")

    interval = pd.Timedelta(minutes=INTERVAL_MINUTES)
    hours = INTERVAL_MINUTES / 60
    for (scenario_id, strategy), positions in groups.indices.items():
        if len(positions) == 0 or (len(positions) > 1 and not np.all(np.diff(positions) == 1)):
            raise ValueError(f"Noncontiguous observation block for {scenario_id}/{strategy}.")
        path = frame.iloc[positions]
        if not path["timestamp"].is_monotonic_increasing:
            raise ValueError(f"Unordered timestamps for {scenario_id}/{strategy}.")
        if len(path) > 1 and not path["timestamp"].diff().iloc[1:].eq(interval).all():
            raise ValueError(f"Missing or duplicated selling interval for {scenario_id}/{strategy}.")
        if len(path) > 1 and not np.allclose(
            path["remaining_time"].diff().iloc[1:], -hours, rtol=0, atol=1e-12
        ):
            raise ValueError(f"Discontinuous remaining time for {scenario_id}/{strategy}.")
        for field in ("category", "base_price", "total_time", "initial_stock",
                      "min_discount", "max_discount", "price_sensitivity"):
            if path[field].nunique() != 1:
                raise ValueError(f"{field} changes within {scenario_id}/{strategy}.")
        first, last = path.iloc[0], path.iloc[-1]
        if (not np.isclose(first["remaining_time"], first["total_time"], rtol=0, atol=1e-12)
                or first["stock"] != first["initial_stock"]):
            raise ValueError(f"Incomplete listing start for {scenario_id}/{strategy}.")
        if len(path) > 1 and not np.array_equal(
            path["stock"].to_numpy()[1:], path["remaining_stock"].to_numpy()[:-1]
        ):
            raise ValueError(f"Stock continuity fails for {scenario_id}/{strategy}.")
        stock_after_sales = path["stock"] - path["units_sold"]
        if not (stock_after_sales.eq(path["remaining_stock"] + path["waste"])).all():
            raise ValueError(f"Interval inventory accounting fails for {scenario_id}/{strategy}.")
        if not np.isclose(path["revenue"], path["price"] * path["units_sold"],
                          rtol=1e-12, atol=1e-12).all():
            raise ValueError(f"Interval revenue accounting fails for {scenario_id}/{strategy}.")
        if (last["remaining_stock"] != 0
                or int(path["units_sold"].sum()) + int(path["waste"].sum()) != first["initial_stock"]):
            raise ValueError(f"Incomplete terminal inventory for {scenario_id}/{strategy}.")
        positive_waste = path["waste"].gt(0)
        if (positive_waste.sum() > 1 or (positive_waste.any()
                and (not positive_waste.iloc[-1] or last["remaining_time"] != hours))
                or (last["remaining_time"] > hours and last["waste"] != 0)):
            raise ValueError(f"Waste occurs outside expiry for {scenario_id}/{strategy}.")

    derived = frame.assign(
        _listing_start=frame["timestamp"] - pd.to_timedelta(
            frame["total_time"] - frame["remaining_time"], unit="h"),
        _expiry=frame["timestamp"] + pd.to_timedelta(frame["remaining_time"], unit="h"),
    )
    shared_fields = ("category", "base_price", "initial_stock", "total_time",
                     "min_discount", "max_discount", "price_sensitivity",
                     "_listing_start", "_expiry")
    for field in shared_fields:
        if not derived.groupby("scenario_id")[field].nunique().eq(1).all():
            raise ValueError(f"Scenario starting conditions disagree across strategies: {field}.")
    if not frame.groupby(["scenario_id", "timestamp"])["demand"].nunique().le(1).all():
        raise ValueError("Demand differs between strategies at a shared scenario timestamp.")

    # Blocks were checked above for chronological order and continuity.
    previous_key, last_published_price = None, None
    for row in frame.itertuples(index=False):
        key = (row.scenario_id, row.strategy)
        if key != previous_key:
            last_published_price = None
        if row.strategy == "ml_based":
            if last_published_price is not None and row.price > last_published_price:
                raise ValueError(f"Recorded price increases in {row.scenario_id}/ml_based.")
            previous_key, last_published_price = key, row.price
            continue
        inputs = dict(
            base_price=row.base_price, total_time=row.total_time,
            remaining_time=row.remaining_time, stock=int(row.stock),
            min_discount=row.min_discount, max_discount=row.max_discount,
            strategy=row.strategy,
        )
        if row.strategy == "nonlinear":
            inputs["gamma"] = NONLINEAR_GAMMA
        if row.strategy == "adaptive":
            inputs["demand_level"] = row.demand
        quote = (historical_simulation_quote(inputs) if historical_quotes
                 else calculate_price(**inputs, last_published_price=last_published_price))
        price_matches = (np.isclose(quote["current_price"], row.price, rtol=1e-12, atol=1e-12)
                         if historical_quotes else quote["current_price"] == row.price)
        if (not quote["available"]
                or not np.isclose(quote["discount"], row.discount, rtol=1e-12, atol=1e-12)
                or not price_matches):
            raise ValueError(f"Recorded pricing disagrees with {row.scenario_id}/{row.strategy}.")
        previous_key, last_published_price = key, quote["current_price"]


def summarize_scenario_strategies(
    frame: pd.DataFrame, *, historical_quotes: bool = False,
    expected_strategies: tuple[str, ...] = PRICING_STRATEGIES,
) -> pd.DataFrame:
    """Return one full-precision summary per scenario and strategy."""
    validate_comparison_dataset(frame, historical_quotes=historical_quotes,
                                expected_strategies=expected_strategies)
    summary = frame.groupby(["scenario_id", "strategy"], sort=False).agg(
        category=("category", "first"),
        initial_stock=("initial_stock", "first"),
        total_units_sold=("units_sold", "sum"),
        total_revenue_egp=("revenue", "sum"),
        total_waste=("waste", "sum"),
        average_discount=("discount", "mean"),
        active_intervals=("timestamp", "size"),
        final_remaining_time=("remaining_time", "last"),
    ).reset_index()
    summary["sell_through_rate_pct"] = 100 * summary["total_units_sold"] / summary["initial_stock"]
    summary["waste_rate_pct"] = 100 * summary["total_waste"] / summary["initial_stock"]
    summary["ended_by_stock_depletion"] = summary["final_remaining_time"].gt(INTERVAL_MINUTES / 60)
    summary["ended_with_waste"] = summary["total_waste"].gt(0)
    order = {strategy: index for index, strategy in enumerate(expected_strategies)}
    summary["_order"] = summary["strategy"].map(order)
    return summary.sort_values(["scenario_id", "_order"]).drop(columns="_order").reset_index(drop=True)


def compare_pricing_strategies(
    scenario_summary: pd.DataFrame, *, expected_strategies: tuple[str, ...] = PRICING_STRATEGIES,
) -> pd.DataFrame:
    """Aggregate complete scenario summaries, weighting each scenario equally for discount."""
    required = {
        "scenario_id", "strategy", "initial_stock", "total_units_sold", "total_revenue_egp",
        "total_waste", "average_discount", "active_intervals",
        "ended_by_stock_depletion", "ended_with_waste",
    }
    if not isinstance(scenario_summary, pd.DataFrame) or not required.issubset(scenario_summary.columns):
        raise ValueError("scenario_summary is missing required trajectory fields.")
    if scenario_summary.duplicated(["scenario_id", "strategy"]).any():
        raise ValueError("scenario_summary contains duplicate trajectories.")
    paired = scenario_summary.groupby("scenario_id")["strategy"].agg(lambda values: set(values))
    if paired.empty or not paired.map(lambda values: values == set(expected_strategies)).all():
        raise ValueError("scenario_summary must contain one complete path per selected strategy.")
    summary = scenario_summary.groupby("strategy", sort=False).agg(
        scenario_count=("scenario_id", "nunique"),
        observation_count=("active_intervals", "sum"),
        initial_stock=("initial_stock", "sum"),
        total_units_sold=("total_units_sold", "sum"),
        total_revenue_egp=("total_revenue_egp", "sum"),
        total_waste=("total_waste", "sum"),
        average_discount_pct=("average_discount", lambda values: 100 * values.mean()),
        mean_active_intervals_per_scenario=("active_intervals", "mean"),
        average_revenue_per_scenario_egp=("total_revenue_egp", "mean"),
        average_units_sold_per_scenario=("total_units_sold", "mean"),
        average_waste_per_scenario=("total_waste", "mean"),
        ended_by_stock_depletion_count=("ended_by_stock_depletion", "sum"),
        ended_with_waste_count=("ended_with_waste", "sum"),
    )
    interval_weighted = (
        (scenario_summary["average_discount"] * scenario_summary["active_intervals"])
        .groupby(scenario_summary["strategy"]).sum()
        / scenario_summary.groupby("strategy")["active_intervals"].sum()
    )
    summary["interval_weighted_average_discount_pct"] = 100 * interval_weighted
    summary["sell_through_rate_pct"] = 100 * summary["total_units_sold"] / summary["initial_stock"]
    summary["waste_rate_pct"] = 100 * summary["total_waste"] / summary["initial_stock"]
    if not summary["initial_stock"].eq(summary["total_units_sold"] + summary["total_waste"]).all():
        raise ValueError("Strategy inventory totals do not balance.")
    if not np.allclose(summary["sell_through_rate_pct"] + summary["waste_rate_pct"], 100):
        raise ValueError("Strategy sell-through and waste rates do not add to 100%.")
    return summary.loc[list(expected_strategies)].reset_index()


def calculate_strategy_tradeoffs(
    strategy_summary: pd.DataFrame, *, expected_strategies: tuple[str, ...] = PRICING_STRATEGIES,
) -> pd.DataFrame:
    """Compare each other strategy with Fixed using signed descriptive changes."""
    if not isinstance(strategy_summary, pd.DataFrame) or list(strategy_summary["strategy"]) != list(expected_strategies):
        raise ValueError("strategy_summary must contain the selected strategies in order.")
    rows = strategy_summary.set_index("strategy")
    fixed = rows.loc["fixed"]

    def percentage(change: float, reference: float) -> float | None:
        return 100 * change / reference if reference != 0 else None

    comparisons = []
    for strategy in expected_strategies[1:]:
        current = rows.loc[strategy]
        revenue_change = current["total_revenue_egp"] - fixed["total_revenue_egp"]
        sold_change = int(current["total_units_sold"] - fixed["total_units_sold"])
        waste_reduction = int(fixed["total_waste"] - current["total_waste"])
        comparisons.append({
            "strategy": strategy,
            "revenue_difference_egp": revenue_change,
            "revenue_change_pct": percentage(revenue_change, fixed["total_revenue_egp"]),
            "additional_units_sold": sold_change,
            "sold_change_pct": percentage(sold_change, fixed["total_units_sold"]),
            "waste_reduction_units": waste_reduction,
            "waste_reduction_pct": percentage(waste_reduction, fixed["total_waste"]),
            "average_discount_difference_pp": current["average_discount_pct"] - fixed["average_discount_pct"],
        })
    return pd.DataFrame(comparisons)


def _leaders(summary: pd.DataFrame, field: str, highest: bool) -> list[str]:
    """Return every tied leader in approved strategy order."""
    values = summary[field].to_numpy(dtype=float)
    best = max(values) if highest else min(values)
    return [strategy for strategy, value in zip(summary["strategy"], values, strict=True)
            if np.isclose(value, best, rtol=1e-12, atol=1e-9)]


def print_strategy_comparison_report(
    frame: pd.DataFrame, scenario_summary: pd.DataFrame,
    strategy_summary: pd.DataFrame, tradeoffs: pd.DataFrame,
) -> None:
    """Print actual synthetic totals and paired-strategy tradeoffs."""
    print(f"Synthetic simulation: {len(frame):,} observations, {frame['scenario_id'].nunique()} "
          f"shared scenarios, {len(scenario_summary)} complete trajectories.")
    print(f"Zero-sales observations: {int(frame['units_sold'].eq(0).sum()):,}.")
    print("Scenario-weighted discount is the mean of the 240 scenario-level interval means.")
    print("Strategy comparison (EGP, units and percentages):")
    print(strategy_summary.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print("Changes versus Fixed (positive waste reduction means less waste):")
    print(tradeoffs.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    for label, field, highest in (
        ("Highest revenue", "total_revenue_egp", True),
        ("Highest sold stock", "total_units_sold", True),
        ("Lowest waste", "total_waste", False),
        ("Lowest average discount", "average_discount_pct", False),
    ):
        print(f"{label}: {', '.join(_leaders(strategy_summary, field, highest))}")
    print(f"Inventory across all {len(strategy_summary)} strategies: {int(strategy_summary['initial_stock'].sum())} "
          f"= {int(strategy_summary['total_units_sold'].sum())} sold "
          f"+ {int(strategy_summary['total_waste'].sum())} waste.")
    print("Revenue is not profit; higher revenue and lower waste are separate objectives.")
    print("Customer purchase draws are shared by the simulator implementation but are not exported in the CSV.")


def _publish_staged(staged: list[tuple[Path, Path]], *, overwrite: bool) -> None:
    """Publish complete temporary files, rolling back newly created paths on failure."""
    created = []
    try:
        for temporary, destination in staged:
            if overwrite:
                temporary.replace(destination)
            else:
                temporary.rename(destination)  # Exclusive on the project Windows filesystem.
                created.append(destination)
    except Exception:
        for destination in created:
            destination.unlink(missing_ok=True)
        raise
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def export_comparison_results(
    strategy_summary: pd.DataFrame, scenario_summary: pd.DataFrame,
    output_dir: str | Path = DEFAULT_RESULTS_DIR, *, overwrite: bool = False,
    strategy_float_format: str = "%.17g",
) -> tuple[Path, Path]:
    """Save UTF-8 summaries and verify their read-back."""
    output_dir = Path(output_dir)
    paths = (output_dir / "strategy_comparison.csv", output_dir / "scenario_comparison.csv")
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Comparison CSV already exists; pass overwrite=True to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        for index, (frame, destination) in enumerate(zip((strategy_summary, scenario_summary), paths, strict=True)):
            with NamedTemporaryFile(dir=output_dir, prefix=".comparison-", suffix=".csv", delete=False) as stream:
                temporary = Path(stream.name)
            staged.append((temporary, destination))
            float_format = strategy_float_format if index == 0 else "%.17g"
            frame.to_csv(temporary, index=False, encoding="utf-8", float_format=float_format,
                         lineterminator="\n")
            check = pd.read_csv(temporary)
            if list(check.columns) != list(frame.columns) or len(check) != len(frame):
                raise ValueError(f"CSV read-back shape or schema disagrees: {destination.name}.")
            for field in frame.columns:
                if pd.api.types.is_numeric_dtype(frame[field]) and not pd.api.types.is_bool_dtype(frame[field]):
                    matched = np.allclose(check[field], frame[field], rtol=1e-12, atol=1e-12)
                else:
                    matched = check[field].astype(str).equals(frame[field].astype(str))
                if not matched:
                    raise ValueError(f"CSV read-back changed {field} in {destination.name}.")
        _publish_staged(staged, overwrite=overwrite)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
    return paths


def plot_strategy_comparison(
    strategy_summary: pd.DataFrame, output_dir: str | Path = DEFAULT_RESULTS_DIR / "figures",
    *, overwrite: bool = False, expected_strategies: tuple[str, ...] = PRICING_STRATEGIES,
) -> tuple[Path, ...]:
    """Save four annotated 220-DPI bar charts from the calculated strategy totals."""
    if list(strategy_summary["strategy"]) != list(expected_strategies):
        raise ValueError("Charts require the selected strategies in order.")
    output_dir = Path(output_dir)
    paths = tuple(output_dir / filename for filename, *_ in FIGURE_SPECS)
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Comparison chart already exists; pass overwrite=True to replace it.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        for (filename, field, ylabel, title, annotation), destination in zip(FIGURE_SPECS, paths, strict=True):
            values = strategy_summary[field].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Chart values for {field} must be finite and nonnegative.")
            with NamedTemporaryFile(dir=output_dir, prefix=".comparison-", suffix=".png", delete=False) as stream:
                temporary = Path(stream.name)
            staged.append((temporary, destination))
            fig, ax = plt.subplots(figsize=(8.5, 5.4))
            try:
                bars = ax.bar(expected_strategies, values, color=STRATEGY_COLORS[:len(expected_strategies)],
                              width=0.62)
                ax.bar_label(bars, labels=[annotation.format(value) for value in values], padding=4)
                ax.set_ylim(0, max(values) * 1.16 if max(values) else 1)
                ax.set_ylabel(ylabel)
                ax.set_xlabel("Pricing strategy")
                ax.set_title(f"{title} by pricing strategy\nSynthetic simulation · "
                             f"{int(strategy_summary['scenario_count'].iloc[0])} shared scenarios")
                ax.grid(axis="y", alpha=0.25)
                ax.set_axisbelow(True)
                fig.tight_layout()
                fig.savefig(temporary, dpi=220, bbox_inches="tight")
            finally:
                plt.close(fig)
        _publish_staged(staged, overwrite=overwrite)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
    return paths


def main() -> None:
    """Run the approved comparison intentionally from the command line."""
    parser = argparse.ArgumentParser(description="Compare four synthetic pricing strategies.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing comparison outputs.")
    args = parser.parse_args()
    csv_paths = (args.output_dir / "strategy_comparison.csv", args.output_dir / "scenario_comparison.csv")
    png_paths = tuple(args.output_dir / "figures" / name for name, *_ in FIGURE_SPECS)
    if not args.overwrite and any(path.exists() for path in (*csv_paths, *png_paths)):
        parser.error("Comparison output already exists. Use --overwrite to replace it.")
    frame = load_dataset(args.dataset)
    scenarios = summarize_scenario_strategies(frame)
    strategies = compare_pricing_strategies(scenarios)
    tradeoffs = calculate_strategy_tradeoffs(strategies)
    print_strategy_comparison_report(frame, scenarios, strategies, tradeoffs)
    exported = export_comparison_results(strategies, scenarios, args.output_dir, overwrite=args.overwrite)
    figures = plot_strategy_comparison(strategies, args.output_dir / "figures", overwrite=args.overwrite)
    for path in (*exported, *figures):
        print(f"Saved {path} ({path.stat().st_size:,} bytes).")


if __name__ == "__main__":
    main()
