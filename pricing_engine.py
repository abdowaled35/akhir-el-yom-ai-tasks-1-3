"""Shared input validation and product availability for Akhir El-Yom."""

from math import isfinite
from sys import float_info


def _validate_number(field: str, value: float) -> None:
    """Require an integer or finite float, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number (int or float).")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{field} must be finite.")


def validate_inputs(
    *,
    base_price: float,
    total_time: float,
    remaining_time: float,
    stock: int,
    min_discount: float,
    max_discount: float,
    strategy: str,
    demand_level: str | None = None,
    gamma: float | None = None,
    fixed_discount_rate: float | None = None,
) -> None:
    """Validate one pricing request and raise ValueError on the first invalid field."""
    _validate_number("base_price", base_price)
    if base_price <= 0:
        raise ValueError("base_price must be greater than zero.")
    _validate_number("total_time", total_time)
    if total_time <= 0:
        raise ValueError("total_time must be greater than zero.")
    _validate_number("remaining_time", remaining_time)
    if not 0 <= remaining_time <= total_time:
        raise ValueError("remaining_time must be between zero and total_time inclusive.")
    if isinstance(stock, bool) or not isinstance(stock, int) or stock < 0:
        raise ValueError("stock must be a nonnegative integer.")

    for field, rate in (("min_discount", min_discount), ("max_discount", max_discount)):
        _validate_number(field, rate)
        if not 0 <= rate <= 1:
            raise ValueError(f"{field} must be between 0 and 1 inclusive.")
    if min_discount > max_discount:
        raise ValueError("min_discount must not exceed max_discount.")

    if not isinstance(strategy, str) or strategy not in ("fixed", "linear", "nonlinear", "adaptive"):
        raise ValueError("strategy must be fixed, linear, nonlinear, or adaptive.")

    if fixed_discount_rate is not None:
        if strategy != "fixed":
            raise ValueError("fixed_discount_rate is only allowed for fixed pricing.")
        _validate_number("fixed_discount_rate", fixed_discount_rate)
        if not min_discount <= fixed_discount_rate <= max_discount:
            raise ValueError("fixed_discount_rate must be within min_discount and max_discount inclusive.")

    if strategy == "nonlinear":
        if gamma is None:
            raise ValueError("gamma is required for nonlinear pricing.")
        _validate_number("gamma", gamma)
        if gamma <= 0:
            raise ValueError("gamma must be greater than zero.")
    elif gamma is not None:
        raise ValueError("gamma is only allowed for nonlinear pricing.")

    if strategy == "adaptive":
        if demand_level is None:
            raise ValueError("demand_level is required for adaptive pricing.")
        if not isinstance(demand_level, str) or demand_level not in ("low", "medium", "high"):
            raise ValueError("demand_level must be low, medium, or high.")
    elif demand_level is not None:
        raise ValueError("demand_level is only allowed for adaptive pricing.")


def get_unavailability_reason(remaining_time: float, stock: int) -> str | None:
    """Return the unavailability reason for validated inputs, prioritizing expiry."""
    if remaining_time == 0:
        return "expired"
    if stock == 0:
        return "out_of_stock"
    return None


def fixed_discount(
    min_discount: float,
    max_discount: float,
    fixed_discount_rate: float | None = None,
) -> float:
    """Return the fixed rate or merchant minimum after validate_inputs() has succeeded."""
    if fixed_discount_rate is None:
        return min_discount
    return fixed_discount_rate


def linear_discount(
    total_time: float,
    remaining_time: float,
    min_discount: float,
    max_discount: float,
) -> float:
    """Return the linear discount after validate_inputs() succeeds and availability is confirmed."""
    elapsed_fraction = (total_time - remaining_time) / total_time
    discount = min_discount + (max_discount - min_discount) * elapsed_fraction
    # Floating-point arithmetic can put the result just above the merchant's maximum.
    return min(discount, max_discount)


def nonlinear_discount(
    total_time: float,
    remaining_time: float,
    min_discount: float,
    max_discount: float,
    gamma: float,
) -> float:
    """Return the discount after validate_inputs() succeeds and availability is confirmed."""
    elapsed_fraction = (total_time - remaining_time) / total_time
    discount = min_discount + (max_discount - min_discount) * elapsed_fraction ** gamma
    return min(discount, max_discount)


def adaptive_discount(
    total_time: float,
    remaining_time: float,
    min_discount: float,
    max_discount: float,
    demand_level: str,
) -> float:
    """Return the demand-based discount after validate_inputs() succeeds and availability is confirmed."""
    gamma_mapping = {"low": 0.5, "medium": 1.0, "high": 2.0}
    gamma = gamma_mapping[demand_level]
    return nonlinear_discount(total_time, remaining_time, min_discount, max_discount, gamma)


def calculate_price(
    *,
    base_price: float,
    total_time: float,
    remaining_time: float,
    stock: int,
    min_discount: float,
    max_discount: float,
    strategy: str,
    demand_level: str | None = None,
    gamma: float | None = None,
    fixed_discount_rate: float | None = None,
) -> dict:
    """Return the unit price and discount, or the reason a product is unavailable."""
    validate_inputs(
        base_price=base_price, total_time=total_time, remaining_time=remaining_time,
        stock=stock, min_discount=min_discount, max_discount=max_discount,
        strategy=strategy, demand_level=demand_level, gamma=gamma,
        fixed_discount_rate=fixed_discount_rate,
    )
    # Python integers can exceed the range of the floating-point pricing formula.
    for field, value in (("base_price", base_price), ("total_time", total_time), ("gamma", gamma)):
        if value is not None and value > float_info.max:
            raise ValueError(f"{field} exceeds the finite float range.")

    reason = get_unavailability_reason(remaining_time, stock)
    discount = current_price = None
    if reason is None:
        if strategy == "fixed":
            discount = fixed_discount(min_discount, max_discount, fixed_discount_rate)
        elif strategy == "linear":
            discount = linear_discount(total_time, remaining_time, min_discount, max_discount)
        elif strategy == "nonlinear":
            discount = nonlinear_discount(total_time, remaining_time, min_discount, max_discount, gamma)
        else:
            discount = adaptive_discount(total_time, remaining_time, min_discount, max_discount, demand_level)

        if not min_discount <= discount <= max_discount:
            raise ValueError("Calculated discount is outside the merchant discount limits.")
        current_price = base_price * (1.0 - discount)
        minimum_price = base_price * (1.0 - max_discount)
        maximum_price = base_price * (1.0 - min_discount)
        if not isfinite(current_price) or not minimum_price <= current_price <= maximum_price:
            raise ValueError("Calculated price is nonfinite or outside the merchant price limits.")

    return {
        "original_price": base_price,
        "current_price": current_price,
        "discount": discount,
        "strategy": strategy,
        "available": reason is None,
        "reason": reason,
    }
