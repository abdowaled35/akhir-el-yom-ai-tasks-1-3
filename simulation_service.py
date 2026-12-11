"""HTTP-facing summary of the existing synthetic sales simulator."""

from dataclasses import replace
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from random import Random

from sales_simulator import (
    DEFAULT_REFERENCE_DATE,
    PRICE_SENSITIVITIES,
    generate_demand_profile,
    generate_purchase_draws,
    generate_scenarios,
    simulate_strategy,
)


def _result_for_scenario(rows: list[dict], initial_stock: int, demand_level: str,
                         remaining_hours: float, price_sensitivity: float) -> dict:
    """Summarize one complete synthetic listing, counting only realized sales."""
    units_sold = sum(row["units_sold"] for row in rows)
    wasted = sum(row["waste"] for row in rows)
    if units_sold + wasted != initial_stock:
        raise RuntimeError("Simulated sales and waste must equal opening stock at expiry.")
    revenue = sum((Decimal(str(row["price"])) * row["units_sold"] for row in rows), Decimal(0))
    discount_sum = sum((Decimal(str(row["discount"])) * row["units_sold"] for row in rows),
                       Decimal(0))
    return {
        "scenario_id": rows[0]["scenario_id"],
        "initial_demand_level": demand_level,
        "remaining_time_hours": remaining_hours,
        "price_sensitivity": price_sensitivity,
        "revenue": float(revenue),
        "units_sold": units_sold,
        "wasted": wasted,
        "average_realized_discount": float(discount_sum / units_sold) if units_sold else None,
        "average_price": float(revenue / units_sold) if units_sold else None,
        "_revenue": revenue,
        "_discount_sum": discount_sum,
    }


def run_sales_simulation(*, category: str, base_price: float, stock: int,
                         total_time_hours: float, remaining_time_hours: float,
                         day_of_week: int, hour: int, demand_level: str,
                         scenarios: int, seed: int) -> dict:
    """Simulate adaptive pricing from the current interval over seeded listings."""
    anchor = datetime.combine(DEFAULT_REFERENCE_DATE, time.min, tzinfo=timezone.utc)
    start = anchor + timedelta(days=day_of_week, hours=hour)
    remaining_slots = int(remaining_time_hours * 4)
    rng = Random(seed)
    summaries = []

    for index, template in enumerate(generate_scenarios(scenarios, seed)):
        if index == 0:
            slots = remaining_slots
            initial_demand = demand_level
        else:
            shortest = max(1, (remaining_slots + 1) // 2)
            slots = shortest if index == 1 else rng.randint(shortest, remaining_slots)
            if index == 1:
                initial_demand = "high" if demand_level != "high" else "low"
            elif index == 2:
                initial_demand = "low" if demand_level != "low" else "high"
            else:
                initial_demand = rng.choice(("low", "high"))
        window_hours = slots / 4
        sensitivity = PRICE_SENSITIVITIES[index % len(PRICE_SENSITIVITIES)]
        listing = replace(
            template, category=category, base_price=base_price, initial_stock=stock,
            total_time=window_hours, start_timestamp=start,
            expiry_timestamp=start + timedelta(minutes=15 * slots),
            price_sensitivity=sensitivity, initial_demand=initial_demand,
        )
        demand = generate_demand_profile(listing, seed, cairo_peaks=True)
        draws = generate_purchase_draws(listing, demand, seed)
        rows = simulate_strategy(listing, "adaptive", demand, draws,
                                 pricing_total_time=total_time_hours)
        summaries.append(_result_for_scenario(rows, stock, initial_demand,
                                              window_hours, sensitivity))

    revenue = sum((item["_revenue"] for item in summaries), Decimal(0))
    units_sold = sum(item["units_sold"] for item in summaries)
    discount_sum = sum((item["_discount_sum"] for item in summaries), Decimal(0))
    return {
        "available": True,
        "reason": None,
        "scenarios_run": scenarios,
        "total_revenue": float(revenue),
        "total_units_sold": units_sold,
        "total_wasted": sum(item["wasted"] for item in summaries),
        "average_realized_discount": float(discount_sum / units_sold) if units_sold else None,
        "average_price": float(revenue / units_sold) if units_sold else None,
        "scenario_preview": [
            {key: value for key, value in item.items() if not key.startswith("_")}
            for item in summaries[:10]
        ],
    }
