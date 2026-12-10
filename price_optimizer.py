"""Choose a legal listing price using predicted next-interval sales."""

from math import isfinite

from portable_demand import predict_portable_demand
from pricing_engine import calculate_price


def optimize_price(
    *,
    portable_model: dict,
    base_price: float,
    total_time: float,
    remaining_time: float,
    stock: int,
    min_discount: float,
    max_discount: float,
    category: str,
    day: int,
    hour: int,
    demand_level: str,
    last_published_price: float | None = None,
    candidate_count: int = 11,
    unsold_penalty_fraction: float = 0.40,
) -> dict:
    """Balance next-interval revenue and unsold stock with rising expiry urgency.

    The caller supplies the current listing's authoritative last published price.
    The demand model predicts fractional expected units, not actual sales or waste.
    """
    if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or not 2 <= candidate_count <= 101:
        raise ValueError("candidate_count must be an integer from 2 to 101.")
    if (isinstance(unsold_penalty_fraction, bool)
            or not isinstance(unsold_penalty_fraction, (int, float))
            or not isfinite(unsold_penalty_fraction) or unsold_penalty_fraction < 0):
        raise ValueError("unsold_penalty_fraction must be a finite nonnegative number.")

    def quote_at(discount_rate: float) -> dict:
        return calculate_price(
            base_price=base_price, total_time=total_time, remaining_time=remaining_time,
            stock=stock, min_discount=min_discount, max_discount=max_discount,
            strategy="fixed", fixed_discount_rate=discount_rate,
            last_published_price=last_published_price,
        )

    first_quote = quote_at(min_discount)
    first_prediction = predict_portable_demand(
        portable_model, price=first_quote["current_price"] if first_quote["available"] else 0.0,
        discount=first_quote["discount"] if first_quote["available"] else 0.0,
        category=category, stock=stock, remaining_time=remaining_time,
        day=day, hour=hour, demand_level=demand_level,
    )
    elapsed_fraction = (total_time - remaining_time) / total_time
    urgency_multiplier = 0.5 + 0.5 * elapsed_fraction
    penalty_per_unit = base_price * unsold_penalty_fraction * urgency_multiplier
    if not isfinite(penalty_per_unit):
        raise ValueError("unsold_penalty_fraction produces a non-finite penalty.")
    if not first_quote["available"]:
        return {
            "original_price": base_price, "current_price": None, "discount": None,
            "strategy": "ml_optimized", "available": False, "reason": first_quote["reason"],
            "predicted_units_sold": 0.0, "expected_revenue": 0.0,
            "expected_unsold_stock": stock, "score": None,
            "unsold_penalty_per_unit": penalty_per_unit,
            "prediction_interval_minutes": first_prediction["prediction_interval_minutes"],
            "candidates": [],
        }

    candidates = []
    seen_prices = set()
    for index in range(candidate_count):
        rate = min_discount + (max_discount - min_discount) * index / (candidate_count - 1)
        rate = min(max_discount, max(min_discount, rate))
        quote = first_quote if index == 0 else quote_at(rate)
        price = quote["current_price"]
        if price in seen_prices:
            continue
        seen_prices.add(price)
        prediction = first_prediction if index == 0 else predict_portable_demand(
            portable_model, price=price, discount=quote["discount"], category=category,
            stock=stock, remaining_time=remaining_time, day=day, hour=hour,
            demand_level=demand_level,
        )
        units = prediction["predicted_units_sold"]
        revenue = price * units
        unsold = stock - units
        score = revenue - penalty_per_unit * unsold
        if not all(isfinite(value) for value in (revenue, unsold, score)):
            raise ValueError("Optimizer produced a non-finite expected result.")
        candidates.append({
            "current_price": price, "discount": quote["discount"],
            "predicted_units_sold": units, "expected_revenue": revenue,
            "expected_unsold_stock": unsold, "score": score, "reason": quote["reason"],
        })

    best = max(candidates, key=lambda item: (item["score"], item["expected_revenue"], -item["current_price"]))
    return {
        "original_price": base_price, "strategy": "ml_optimized", "available": True,
        **best, "unsold_penalty_per_unit": penalty_per_unit,
        "prediction_interval_minutes": first_prediction["prediction_interval_minutes"],
        "candidates": candidates,
    }
