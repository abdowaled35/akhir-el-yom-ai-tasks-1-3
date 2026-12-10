"""Regression tests for per-listing publication history in the sales simulator."""

import unittest

from pricing_engine import calculate_price
from sales_simulator import NONLINEAR_GAMMA, generate_scenarios, simulate_scenario


class PublishedSimulationTests(unittest.TestCase):
    def test_scenario_starts_each_strategy_with_an_independent_history(self):
        for scenario in generate_scenarios(3, seed=42):
            for strategy, rows in simulate_scenario(scenario, seed=42).items():
                previous = None
                for row in rows:
                    inputs = {field: row[field] for field in (
                        "base_price", "total_time", "remaining_time", "min_discount", "max_discount", "stock",
                    )}
                    if strategy == "adaptive":
                        inputs["demand_level"] = row["demand"]
                    elif strategy == "nonlinear":
                        inputs["gamma"] = NONLINEAR_GAMMA
                    expected = calculate_price(**inputs, strategy=strategy, last_published_price=previous)
                    self.assertEqual(row["price"], expected["current_price"])
                    self.assertEqual(row["discount"], expected["discount"])
                    if previous is not None:
                        self.assertLessEqual(row["price"], previous)
                    previous = row["price"]

    def test_s00001_keeps_the_price_after_demand_rises(self):
        scenario = generate_scenarios(1, seed=42)[0]
        rows = simulate_scenario(scenario, seed=42)["adaptive"]
        prices = {row["remaining_time"]: row["price"] for row in rows}
        self.assertEqual((prices[2], prices[1.75]), (15.66, 15.66))
