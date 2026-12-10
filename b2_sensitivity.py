"""Measure how the existing optimizer's unsold-stock penalty changes B2 outcomes."""

import argparse
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import pandas as pd

from b2_comparison import DEFAULT_B2_RESULTS_DIR, DEFAULT_B2_SEED, DEFAULT_MODEL_JSON, optimized_price
from portable_demand import load_portable_model
from sales_simulator import (
    DEFAULT_SCENARIO_COUNT, Scenario, generate_demand_profile, generate_purchase_draws,
    generate_scenarios, simulate_strategy,
)


PENALTY_LEVELS = (0.0, 0.10, 0.20, 0.30, 0.40)


def _at_max_discount(row: dict) -> bool:
    """Identify the lowest legal whole-piastre price at the merchant's maximum discount."""
    base = Decimal(str(row["base_price"]))
    maximum = Decimal(str(row["max_discount"]))
    floor = (base * (1 - maximum)).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    return Decimal(str(row["price"])) == floor


def _price_at_penalty(penalty: float):
    """Bind one penalty while keeping the strategy signature snapshot -> price."""
    def strategy(snapshot):
        return optimized_price(snapshot, penalty)
    return strategy


def sweep_scenarios(
    scenarios: list[Scenario], portable_model: dict, seed: int, *, cairo_peaks: bool = False,
) -> pd.DataFrame:
    """Reuse each scenario's demand and customer draws for fixed and five ML settings."""
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("scenarios must be a nonempty shared list.")
    if len({scenario.scenario_id for scenario in scenarios}) != len(scenarios):
        raise ValueError("scenario_id values must be unique.")
    totals = {penalty: {"revenue": 0.0, "sold": 0, "wasted": 0,
                        "decisions": 0, "at_bound": 0, "discount_means": []}
              for penalty in PENALTY_LEVELS}
    fixed_revenue = 0.0
    fixed_wasted = 0
    for scenario in scenarios:
        profile = generate_demand_profile(scenario, seed, cairo_peaks=cairo_peaks)
        purchases = generate_purchase_draws(scenario, profile, seed)
        fixed_rows = simulate_strategy(scenario, "fixed", profile, purchases)
        fixed_revenue += sum(row["revenue"] for row in fixed_rows)
        fixed_wasted += sum(row["waste"] for row in fixed_rows)
        for penalty in PENALTY_LEVELS:
            rows = simulate_strategy(
                scenario, "ml_based", profile, purchases,
                price_strategy=_price_at_penalty(penalty), portable_model=portable_model,
            )
            sold = sum(row["units_sold"] for row in rows)
            wasted = sum(row["waste"] for row in rows)
            if sold + wasted != scenario.initial_stock:
                raise ValueError(f"Inventory does not balance for {scenario.scenario_id}/{penalty}.")
            total = totals[penalty]
            total["revenue"] += sum(row["revenue"] for row in rows)
            total["sold"] += sold
            total["wasted"] += wasted
            total["decisions"] += len(rows)
            total["at_bound"] += sum(_at_max_discount(row) for row in rows)
            total["discount_means"].append(sum(row["discount"] for row in rows) / len(rows))
    return pd.DataFrame([
        {
            "result_type": "simulated", "seed": seed, "scenario_count": len(scenarios),
            "model_dataset_sha256": portable_model["dataset_sha256"],
            "penalty_fraction": penalty, "revenue": round(totals[penalty]["revenue"], 2),
            "sold": totals[penalty]["sold"], "wasted": totals[penalty]["wasted"],
            "avg_discount_percent": round(
                100 * sum(totals[penalty]["discount_means"]) / len(scenarios), 4),
            "pricing_decisions": totals[penalty]["decisions"],
            "at_max_discount_count": totals[penalty]["at_bound"],
            "at_max_discount_percent": round(
                100 * totals[penalty]["at_bound"] / totals[penalty]["decisions"], 4),
            "fixed_revenue": round(fixed_revenue, 2), "fixed_wasted": fixed_wasted,
        }
        for penalty in PENALTY_LEVELS
    ])


def plot_sensitivity(table: pd.DataFrame, path: Path) -> None:
    """Save revenue and expiry waste curves with the fixed-price reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    penalties = 100 * table["penalty_fraction"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    try:
        for ax, field, reference, ylabel in (
            (axes[0], "revenue", "fixed_revenue", "Revenue (EGP)"),
            (axes[1], "wasted", "fixed_wasted", "Wasted units at expiry"),
        ):
            ax.plot(penalties, table[field], marker="o", linewidth=2, label="ML-based")
            ax.axhline(table[reference].iloc[0], color="#666666", linestyle="--", label="Fixed")
            ax.set_xticks(penalties)
            ax.set_xlabel("Unsold penalty fraction of base price (%)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle(f"Synthetic penalty sensitivity · {int(table['scenario_count'].iloc[0])} "
                     f"shared scenarios · seed {int(table['seed'].iloc[0])}")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, bbox_inches="tight")
    finally:
        plt.close(fig)


def main() -> None:
    """Write the simulated sensitivity table and its two-panel PNG."""
    parser = argparse.ArgumentParser(description="Sweep the B1 penalty on paired simulated scenarios.")
    parser.add_argument("--scenario-count", type=int, default=DEFAULT_SCENARIO_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_B2_SEED)
    parser.add_argument("--cairo-peaks", action="store_true")
    parser.add_argument("--model-json", type=Path, default=DEFAULT_MODEL_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_B2_RESULTS_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    csv_path = args.output_dir / "penalty_sweep.csv"
    png_path = args.output_dir / "figures" / "penalty_sensitivity.png"
    if not args.overwrite and (csv_path.exists() or png_path.exists()):
        parser.error("Sensitivity outputs already exist. Choose another directory or pass --overwrite.")
    model = load_portable_model(args.model_json)
    scenarios = generate_scenarios(args.scenario_count, args.seed)
    table = sweep_scenarios(scenarios, model, args.seed, cairo_peaks=args.cairo_peaks)
    print("SIMULATED penalty sensitivity (fixed is the common benchmark):")
    print(table[["penalty_fraction", "revenue", "wasted", "at_max_discount_percent",
                 "fixed_revenue", "fixed_wasted"]].to_string(index=False))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False, float_format="%.4f", lineterminator="\n")
    plot_sensitivity(table, png_path)
    print(f"Saved {csv_path} and {png_path}.")


if __name__ == "__main__":
    main()
