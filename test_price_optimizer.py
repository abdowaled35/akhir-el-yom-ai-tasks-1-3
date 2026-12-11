"""Checks for the Week 2 B1 price optimizer."""

import math
import unittest
from pathlib import Path
from unittest.mock import patch

from portable_demand import load_portable_model, predict_portable_demand
from price_optimizer import optimize_price
from pricing_engine import PricingBoundsNotApplicable


MODEL_PATH = Path(__file__).resolve().parent / "models/retrained/published_original_production_portable.json"
CAIRO_MODEL_PATH = Path(__file__).resolve().parent / "models/retrained/published_cairo_production_portable.json"


class PriceOptimizerTests(unittest.TestCase):
    """Use a small controlled linear model for choices and the published model for integration."""

    @classmethod
    def setUpClass(cls):
        cls.production_model = load_portable_model(MODEL_PATH)
        cls.cairo_model = load_portable_model(CAIRO_MODEL_PATH)
        cls.simple_model = dict(cls.production_model)
        cls.simple_model["coefficients"] = [0.0] * len(cls.production_model["coefficients"])
        cls.simple_model["coefficients"][0] = -0.025
        cls.simple_model["intercept"] = 3.0

    def setUp(self):
        self.inputs = dict(
            portable_model=self.simple_model, base_price=100.0, total_time=10.0,
            remaining_time=5.0, stock=10, min_discount=0.20, max_discount=0.60,
            category="bakery", day=2, hour=12, demand_level="medium", candidate_count=3,
        )

    def optimize(self, **changes):
        return optimize_price(**(self.inputs | changes))

    def test_revenue_and_unsold_stock_change_the_selected_price(self):
        revenue_only = self.optimize(unsold_penalty_fraction=0.0)
        balanced = self.optimize(unsold_penalty_fraction=0.40)
        self.assertEqual([item["current_price"] for item in balanced["candidates"]], [80.0, 60.0, 40.0])
        self.assertEqual(revenue_only["current_price"], 60.0)
        self.assertEqual(balanced["current_price"], 40.0)
        self.assertEqual(balanced["predicted_units_sold"], 2.0)
        self.assertEqual(balanced["expected_revenue"], 80.0)
        self.assertEqual(balanced["expected_unsold_stock"], 8.0)
        self.assertEqual(balanced["unsold_penalty_per_unit"], 30.0)
        self.assertEqual(balanced["score"], -160.0)
        for item in balanced["candidates"]:
            self.assertLessEqual(item["predicted_units_sold"], self.inputs["stock"])
            self.assertAlmostEqual(item["expected_revenue"], item["current_price"] * item["predicted_units_sold"])
            self.assertAlmostEqual(item["expected_unsold_stock"], self.inputs["stock"] - item["predicted_units_sold"])

    def test_last_published_price_caps_and_deduplicates_candidates(self):
        result = self.optimize(last_published_price=55.0, unsold_penalty_fraction=0.0)
        self.assertEqual(result["current_price"], 55.0)
        self.assertEqual(result["reason"], "capped_by_last_published_price")
        self.assertEqual(len(result["candidates"]), 2)
        self.assertTrue(all(item["current_price"] <= 55.0 for item in result["candidates"]))
        with self.assertRaises(PricingBoundsNotApplicable):
            self.optimize(last_published_price=35.0)

    def test_model_receives_matching_price_and_effective_discount(self):
        for last_price in (None, 55.0):
            with self.subTest(last_published_price=last_price):
                seen_pairs = []

                def record_prediction(model, **values):
                    seen_pairs.append((values["price"], values["discount"]))
                    return predict_portable_demand(model, **values)

                with patch("price_optimizer.predict_portable_demand", side_effect=record_prediction):
                    result = self.optimize(base_price=100.03, last_published_price=last_price)

                candidates = {item["current_price"]: item["discount"]
                              for item in result["candidates"]}
                self.assertEqual(len(seen_pairs), len(candidates))
                for price, discount in seen_pairs:
                    self.assertIn(price, candidates)
                    self.assertEqual(discount, candidates[price])
                    self.assertAlmostEqual(discount, (100.03 - price) / 100.03, places=12)
                if last_price is not None:
                    self.assertIn(last_price, candidates)
                    self.assertNotAlmostEqual(candidates[last_price], self.inputs["min_discount"])
                else:
                    self.assertNotAlmostEqual(candidates[max(candidates)],
                                              self.inputs["min_discount"])

    def test_equal_discount_limits_produce_one_legal_price(self):
        result = self.optimize(min_discount=0.30, max_discount=0.30)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["current_price"], 70.0)
        self.assertAlmostEqual(result["discount"], 0.30)

    def test_expired_and_out_of_stock_skip_all_candidates(self):
        for changes, reason in (
            ({"remaining_time": 0.0}, "expired"),
            ({"stock": 0}, "out_of_stock"),
            ({"remaining_time": 0.0, "stock": 0}, "expired"),
        ):
            with self.subTest(reason=reason, changes=changes):
                result = self.optimize(**changes)
                self.assertFalse(result["available"])
                self.assertEqual(result["reason"], reason)
                self.assertIsNone(result["current_price"])
                self.assertIsNone(result["discount"])
                self.assertEqual(result["candidates"], [])

    def test_invalid_inputs_are_rejected(self):
        for field, changes in (
            ("candidate_count", {"candidate_count": True}),
            ("candidate_count", {"candidate_count": 1}),
            ("unsold_penalty_fraction", {"unsold_penalty_fraction": float("nan")}),
            ("unsold_penalty_fraction", {"unsold_penalty_fraction": -0.1}),
            ("base_price", {"base_price": -1}),
            ("remaining_time", {"remaining_time": -1}),
            ("stock", {"stock": -1}),
            ("min_discount", {"min_discount": 0.8}),
            ("category", {"category": "other"}),
            ("demand_level", {"demand_level": "unknown"}),
        ):
            with self.subTest(field=field, changes=changes), self.assertRaisesRegex(ValueError, field):
                self.optimize(**changes)

    def test_published_model_respects_bounds_and_no_price_increase(self):
        first = self.optimize(portable_model=self.production_model, demand_level="low", candidate_count=11)
        second = self.optimize(
            portable_model=self.production_model, demand_level="high", remaining_time=4.75,
            last_published_price=first["current_price"], candidate_count=11,
        )
        self.assertTrue(first["available"] and second["available"])
        self.assertLessEqual(second["current_price"], first["current_price"])
        for result in (first, second):
            self.assertTrue(math.isfinite(result["score"]))
            for candidate in result["candidates"]:
                self.assertGreaterEqual(candidate["discount"] + 1e-12, self.inputs["min_discount"])
                self.assertLessEqual(candidate["discount"] - 1e-12, self.inputs["max_discount"])
                self.assertGreaterEqual(candidate["predicted_units_sold"], 0.0)
                self.assertLessEqual(candidate["predicted_units_sold"], self.inputs["stock"])

    def test_high_stock_early_keeps_the_highest_legal_price(self):
        for model in (self.production_model, self.cairo_model):
            with self.subTest(dataset=model["dataset_path"]):
                result = self.optimize(
                    portable_model=model, category="fruits", stock=40,
                    remaining_time=10.0, candidate_count=11,
                )
                self.assertEqual(result["current_price"], 80.0)
                self.assertAlmostEqual(result["discount"], self.inputs["min_discount"])

    def test_high_stock_near_expiry_marks_down_on_repricing(self):
        for model in (self.production_model, self.cairo_model):
            with self.subTest(dataset=model["dataset_path"]):
                common = dict(portable_model=model, category="fruits", stock=40, candidate_count=11)
                early = self.optimize(**common, remaining_time=10.0)
                next_interval = self.optimize(
                    **common, remaining_time=9.75, last_published_price=early["current_price"]
                )
                near_expiry = self.optimize(
                    **common, remaining_time=0.25, last_published_price=next_interval["current_price"]
                )
                self.assertLessEqual(next_interval["current_price"], early["current_price"])
                self.assertLess(near_expiry["current_price"], early["current_price"])
                self.assertLessEqual(near_expiry["current_price"], next_interval["current_price"])
                self.assertGreater(near_expiry["unsold_penalty_per_unit"], early["unsold_penalty_per_unit"])
                self.assertEqual(near_expiry["prediction_interval_minutes"], 15)


if __name__ == "__main__":
    unittest.main()
