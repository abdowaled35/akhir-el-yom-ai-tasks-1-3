"""Public-interface tests for the Akhir El-Yom pricing engine."""

import json
import math
import unittest
from decimal import Decimal
from random import Random
from unittest.mock import DEFAULT, patch

import pricing_engine


STRATEGY_OPTIONS = (
    {"strategy": "fixed"}, {"strategy": "linear"},
    {"strategy": "nonlinear", "gamma": 2}, {"strategy": "adaptive", "demand_level": "medium"},
)


class PricingEngineTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "base_price": 100, "total_time": 10, "remaining_time": 5, "stock": 20,
            "min_discount": 0.20, "max_discount": 0.60, "strategy": "linear",
        }

    def quote(self, **changes):
        return pricing_engine.calculate_price(**(self.inputs | changes))

    def assert_quote(self, discount, price, **changes):
        result = self.quote(**changes)
        self.assertTrue(result["available"])
        self.assertAlmostEqual(result["discount"], discount, places=12)
        self.assertAlmostEqual(result["current_price"], price, places=10)

    def assert_invalid(self, field, **changes):
        with self.assertRaises(ValueError) as error:
            self.quote(**changes)
        self.assertIn(field, str(error.exception))

    def assert_unavailable(self, reason, **changes):
        result = self.quote(**changes)
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], reason)
        self.assertIsNone(result["discount"])
        self.assertIsNone(result["current_price"])

    # A. Strategy behavior and independent reference values
    def test_fixed_default_discount(self):
        self.assert_quote(0.20, 80, strategy="fixed")

    def test_fixed_custom_discount(self):
        self.assert_quote(0.30, 70, strategy="fixed", fixed_discount_rate=0.30)

    def test_fixed_discount_is_independent_of_remaining_time(self):
        for hours in (10, 5, 0.25):
            with self.subTest(hours=hours):
                self.assert_quote(0.30, 70, strategy="fixed", fixed_discount_rate=0.30,
                                  remaining_time=hours)

    def test_linear_at_listing_start(self):
        self.assert_quote(0.20, 80, remaining_time=10)

    def test_linear_at_midpoint(self):
        self.assert_quote(0.40, 60)

    def test_linear_near_expiry(self):
        self.assert_quote(0.59, 41, remaining_time=0.25)

    def test_nonlinear_gamma_half(self):
        self.assert_quote(0.4828, 51.72, strategy="nonlinear", gamma=0.5)
        self.assertAlmostEqual(pricing_engine.nonlinear_discount(10, 5, .2, .6, .5), .482842712474619)

    def test_nonlinear_gamma_one_matches_linear(self):
        for hours, discount, price in ((10, 0.20, 80), (5, 0.40, 60), (0.25, 0.59, 41)):
            with self.subTest(hours=hours):
                self.assert_quote(discount, price, strategy="linear", remaining_time=hours)
                self.assert_quote(discount, price, strategy="nonlinear", gamma=1, remaining_time=hours)

    def test_nonlinear_gamma_two(self):
        self.assert_quote(0.30, 70, strategy="nonlinear", gamma=2)

    def test_adaptive_low_demand(self):
        self.assert_quote(0.4828, 51.72, strategy="adaptive", demand_level="low")

    def test_adaptive_medium_demand(self):
        self.assert_quote(0.40, 60, strategy="adaptive", demand_level="medium")

    def test_adaptive_high_demand(self):
        self.assert_quote(0.30, 70, strategy="adaptive", demand_level="high")

    def test_adaptive_discount_order_at_same_time(self):
        for hours in (8, 5, 1):
            with self.subTest(hours=hours):
                low, medium, high = [
                    self.quote(strategy="adaptive", demand_level=level, remaining_time=hours)["discount"]
                    for level in ("low", "medium", "high")
                ]
                self.assertGreater(low, medium)
                self.assertGreater(medium, high)

    def test_adaptive_discount_does_not_decrease_at_constant_demand(self):
        for level in ("low", "medium", "high"):
            with self.subTest(level=level):
                rates = [
                    self.quote(strategy="adaptive", demand_level=level, remaining_time=hours)["discount"]
                    for hours in (10, 8, 5, 1, 0.25)
                ]
                self.assertEqual(rates, sorted(rates))

    def test_published_price_when_demand_rises_in_scenario_s00001(self):
        listing = dict(strategy="adaptive", base_price=22.04, total_time=3.75, min_discount=.14, max_discount=.46)
        earlier = self.quote(**listing, remaining_time=2, demand_level="medium")
        later = dict(**listing, remaining_time=1.75, demand_level="high")
        self.assertEqual(earlier["current_price"], 15.66)
        first_quote = self.quote(**later, last_published_price=None)
        self.assertEqual(first_quote["current_price"], 16.95)
        self.assertIsNone(first_quote["reason"])
        quote = self.quote(**later, last_published_price=earlier["current_price"])
        self.assertEqual(quote["current_price"], 15.66)
        self.assertAlmostEqual(quote["discount"], 1 - 15.66 / 22.04)
        self.assertTrue(quote["available"])
        self.assertEqual(quote["reason"], "capped_by_last_published_price")

    def test_first_equal_and_falling_prices_have_no_cap_reason(self):
        for previous in (None, 60, 70):
            with self.subTest(previous=previous):
                result = self.quote(last_published_price=previous)
                self.assertEqual(result["current_price"], 60)
                self.assertIsNone(result["reason"])

    def test_zero_published_price_is_valid(self):
        self.assert_quote(1.0, 0, max_discount=1, last_published_price=0)

    def test_switching_strategies_keeps_the_history_of_the_same_listing(self):
        previous = self.quote(strategy="adaptive", demand_level="low")["current_price"]
        for options in STRATEGY_OPTIONS:
            with self.subTest(strategy=options["strategy"]):
                result = self.quote(**options, remaining_time=4, last_published_price=previous)
                self.assertEqual(result["current_price"], previous)
                self.assertEqual(result["reason"], "capped_by_last_published_price")

    def test_history_must_be_a_nonnegative_finite_whole_piastre_amount(self):
        for value in (-.01, .001, True, "15.66", math.inf, math.nan, 10**400):
            with self.subTest(previous=value):
                self.assert_invalid("last_published_price", last_published_price=value)

    def test_round_half_up_and_round_toward_feasible_merchant_limits(self):
        self.assert_quote(.49, .51, strategy="fixed", base_price=1, min_discount=0,
                          max_discount=1, fixed_discount_rate=.495)
        for rate, price in ((.25, .75), (.50, .51)):
            self.assert_quote(1 - price / 1.01, price, strategy="fixed", base_price=1.01,
                              min_discount=.25, max_discount=.50, fixed_discount_rate=rate)

    def test_inapplicable_pricing_bounds_do_not_publish_a_price(self):
        for changes in (dict(last_published_price=39.99),
                        dict(base_price=1.01, min_discount=.5, max_discount=.5)):
            with self.subTest(changes=changes), self.assertRaises(pricing_engine.PricingBoundsNotApplicable):
                self.quote(**changes)
        self.assert_unavailable("expired", remaining_time=0, last_published_price=0)
        self.assert_unavailable("out_of_stock", stock=0, last_published_price=0)

    def test_random_published_sequences_for_every_strategy(self):
        rng = Random(42)
        for strategy in ("fixed", "linear", "nonlinear", "adaptive"):
            for _ in range(25):
                base = Decimal(rng.randint(500, 25000)) / 100
                low = Decimal(rng.randint(0, 25)) / 100
                high = Decimal(rng.randint(35, 100)) / 100
                previous = None
                for quarter in range(40, 0, -1):
                    options = {}
                    if strategy == "adaptive":
                        options["demand_level"] = rng.choice(("low", "medium", "high"))
                    elif strategy == "nonlinear":
                        options["gamma"] = rng.choice((.5, 1, 2))
                    elif strategy == "fixed":
                        options["fixed_discount_rate"] = rng.uniform(float(low), float(high))
                    quote = self.quote(strategy=strategy, remaining_time=quarter / 4, stock=rng.randint(1, 50),
                                       base_price=float(base), min_discount=float(low), max_discount=float(high),
                                       last_published_price=previous, **options)
                    price = Decimal(str(quote["current_price"]))
                    self.assertEqual(price, price.quantize(Decimal(".01")))
                    self.assertLessEqual(base * (1 - high), price)
                    self.assertLessEqual(price, base * (1 - low))
                    self.assertEqual(quote["discount"], float((base - price) / base))
                    if previous is not None:
                        self.assertLessEqual(quote["current_price"], previous)
                    previous = quote["current_price"]

    # B. Shared validation and strategy-specific parameters
    def test_negative_original_price(self):
        self.assert_invalid("base_price", base_price=-1)

    def test_zero_original_price(self):
        self.assert_invalid("base_price", base_price=0)

    def test_zero_total_time(self):
        self.assert_invalid("total_time", total_time=0)

    def test_negative_remaining_time(self):
        self.assert_invalid("remaining_time", remaining_time=-1)

    def test_remaining_time_exceeds_listing_duration(self):
        self.assert_invalid("remaining_time", remaining_time=11)

    def test_negative_stock(self):
        self.assert_invalid("stock", stock=-1)

    def test_fractional_stock(self):
        self.assert_invalid("stock", stock=1.5)

    def test_negative_discount_limits(self):
        for field in ("min_discount", "max_discount"):
            with self.subTest(field=field):
                self.assert_invalid(field, **{field: -0.01})

    def test_discount_limits_above_one(self):
        for field in ("min_discount", "max_discount"):
            with self.subTest(field=field):
                self.assert_invalid(field, **{field: 1.01})

    def test_reversed_discount_limits(self):
        self.assert_invalid("min_discount", min_discount=0.70, max_discount=0.20)

    def test_unknown_strategy(self):
        self.assert_invalid("strategy", strategy="other")

    def test_nonlinear_requires_gamma(self):
        self.assert_invalid("gamma", strategy="nonlinear")

    def test_invalid_gamma_values(self):
        for value in (0, -1, math.nan, math.inf, -math.inf, False, "2"):
            with self.subTest(gamma=value):
                self.assert_invalid("gamma", strategy="nonlinear", gamma=value)

    def test_adaptive_requires_demand_level(self):
        self.assert_invalid("demand_level", strategy="adaptive")

    def test_invalid_demand_levels(self):
        for level in ("urgent", "LOW", "", True, 1):
            with self.subTest(level=level):
                self.assert_invalid("demand_level", strategy="adaptive", demand_level=level)

    def test_fixed_rate_outside_merchant_limits(self):
        for rate in (0.10, 0.70):
            with self.subTest(rate=rate):
                self.assert_invalid("fixed_discount_rate", strategy="fixed", fixed_discount_rate=rate)

    def test_invalid_numeric_values_and_oversized_integers(self):
        for field in ("base_price", "total_time", "remaining_time", "min_discount", "max_discount",
                      "stock", "fixed_discount_rate"):
            for value in (math.nan, math.inf, -math.inf, True, "0.5"):
                with self.subTest(field=field, value=value):
                    self.assert_invalid(field, strategy="fixed", **{field: value})
        for field in ("base_price", "total_time", "gamma"):
            with self.subTest(oversized_field=field):
                inputs = {"strategy": "nonlinear", "gamma": 2}
                inputs[field] = 10**400
                self.assert_invalid(field, **inputs)

    def test_incompatible_strategy_parameters(self):
        for options in STRATEGY_OPTIONS:
            for owner, field, value in (("fixed", "fixed_discount_rate", 0.30),
                                        ("nonlinear", "gamma", 2), ("adaptive", "demand_level", "low")):
                if options["strategy"] != owner:
                    with self.subTest(strategy=options["strategy"], field=field):
                        self.assert_invalid(field, **options, **{field: value})

    # C. Availability and early exits
    def test_expired_product(self):
        self.assert_unavailable("expired", remaining_time=0)

    def test_out_of_stock_product(self):
        self.assert_unavailable("out_of_stock", stock=0)

    def test_expiry_takes_priority_over_empty_stock(self):
        self.assert_unavailable("expired", remaining_time=0, stock=0)

    def test_available_product_has_no_unavailability_reason(self):
        result = self.quote(stock=1, remaining_time=0.25)
        self.assertTrue(result["available"])
        self.assertIsNone(result["reason"])
        self.assertAlmostEqual(result["current_price"], 41)

    def test_invalid_or_unavailable_products_skip_all_strategy_helpers(self):
        with patch.multiple(pricing_engine, fixed_discount=DEFAULT, linear_discount=DEFAULT,
                            nonlinear_discount=DEFAULT, adaptive_discount=DEFAULT) as helpers:
            for options in STRATEGY_OPTIONS:
                with self.subTest(strategy=options["strategy"]):
                    self.assert_invalid("base_price", base_price=-1, **options)
                    self.assert_invalid("base_price", base_price=-1, stock=0, **options)
                    self.assert_unavailable("expired", remaining_time=0, **options)
                    self.assert_unavailable("out_of_stock", stock=0, **options)
                    for helper in helpers.values():
                        helper.assert_not_called()

    # D. Merchant limits, floating-point boundaries and public output
    def test_all_strategies_respect_discount_and_price_bounds(self):
        options_to_test = (
            {"strategy": "fixed", "fixed_discount_rate": 0.15}, {"strategy": "linear"},
            {"strategy": "nonlinear", "gamma": 2},
            {"strategy": "adaptive", "demand_level": "low"},
            {"strategy": "adaptive", "demand_level": "medium"},
            {"strategy": "adaptive", "demand_level": "high"},
        )
        for options in options_to_test:
            for base_price, floor, ceiling in ((100, 71, 97), (200, 142, 194)):
                # The smallest positive remaining time still describes an available product.
                for hours in (10, 5, 0.25, math.nextafter(0.0, 1.0)):
                    with self.subTest(options=options, price=base_price, hours=hours):
                        result = self.quote(**options, base_price=base_price, remaining_time=hours,
                                            min_discount=0.03, max_discount=0.29)
                        self.assertLessEqual(0.03, result["discount"])
                        self.assertLessEqual(result["discount"], 0.29)
                        self.assertLessEqual(floor, result["current_price"])
                        self.assertLessEqual(result["current_price"], ceiling)

    def test_equal_merchant_limits_give_a_constant_discount(self):
        for options in STRATEGY_OPTIONS:
            for hours in (10, 5, 0.25):
                with self.subTest(options=options, hours=hours):
                    self.assert_quote(0.30, 70, **options, min_discount=0.30, max_discount=0.30,
                                      remaining_time=hours)

    def test_zero_discount_preserves_full_price(self):
        self.assert_quote(0.0, 100, strategy="fixed", min_discount=0.0, fixed_discount_rate=0.0)

    def test_full_discount_makes_available_product_free(self):
        self.assert_quote(1.0, 0, strategy="fixed", max_discount=1.0, fixed_discount_rate=1.0)

    def test_exact_response_fields_and_strict_json_serialization(self):
        fields = {"original_price", "current_price", "discount", "strategy", "available", "reason"}
        for options in STRATEGY_OPTIONS:
            for stock in (0, 20):
                with self.subTest(strategy=options["strategy"], stock=stock):
                    result = self.quote(**options, stock=stock)
                    self.assertEqual(set(result), fields)
                    self.assertEqual(result["original_price"], 100)
                    self.assertEqual(result["strategy"], options["strategy"])
                    self.assertIs(result["available"], stock > 0)
                    self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
