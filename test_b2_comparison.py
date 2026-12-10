"""Paired Week 2 B2 simulation checks for all five pricing strategies."""

import inspect
import unittest
from dataclasses import replace
from unittest.mock import patch

import pandas as pd

from b2_comparison import (
    DEFAULT_MODEL_JSON, PRICE_STRATEGIES, b2_results, simulate_shared_scenarios,
)
from portable_demand import load_portable_model
from pricing_engine import calculate_price
from sales_simulator import (
    B2_PRICING_STRATEGIES, generate_demand_profile, generate_purchase_draws,
    generate_scenarios, simulate_scenario, simulate_strategy,
)


class B2ComparisonTests(unittest.TestCase):
    """Check pairing, legality, inventory and seeded reproducibility."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_portable_model(DEFAULT_MODEL_JSON)
        cls.scenarios = generate_scenarios(4, seed=2027)
        cls.frame = simulate_shared_scenarios(cls.scenarios, cls.model, seed=2027)

    def test_one_generated_list_and_same_five_scenarios(self):
        with patch("b2_comparison.generate_scenarios", wraps=generate_scenarios) as generator:
            frame, scenarios, summary = b2_results(3, seed=2077)
        generator.assert_called_once_with(3, 2077)
        self.assertEqual(len(scenarios), 3 * 5)
        self.assertEqual(tuple(summary["strategy"]), B2_PRICING_STRATEGIES)
        expected_ids = set(frame["scenario_id"])
        for strategy in B2_PRICING_STRATEGIES:
            self.assertEqual(set(frame.loc[frame["strategy"].eq(strategy), "scenario_id"]), expected_ids)
        for field in ("category", "base_price", "total_time", "initial_stock", "min_discount",
                      "max_discount", "price_sensitivity"):
            self.assertTrue(frame.groupby("scenario_id")[field].nunique().eq(1).all())
        self.assertTrue(frame.groupby(["scenario_id", "timestamp"])["demand"].nunique().le(1).all())

    def test_all_five_share_one_price_signature_and_preserve_rule_results(self):
        self.assertEqual(tuple(PRICE_STRATEGIES), B2_PRICING_STRATEGIES)
        for strategy in PRICE_STRATEGIES.values():
            self.assertEqual(len(inspect.signature(strategy).parameters), 1)
        scenario = self.scenarios[0]
        original = simulate_scenario(scenario, seed=2027)
        paired = simulate_scenario(
            scenario, seed=2027, price_strategies=PRICE_STRATEGIES,
            portable_model=self.model,
        )
        for strategy in B2_PRICING_STRATEGIES[:-1]:
            self.assertEqual(paired[strategy], original[strategy])

    def test_all_prices_stay_legal_and_waste_equals_unsold_stock(self):
        for (scenario_id, strategy), rows in self.frame.groupby(["scenario_id", "strategy"]):
            rows = rows.sort_values("timestamp")
            self.assertTrue(rows["discount"].ge(rows["min_discount"]).all())
            self.assertTrue(rows["discount"].le(rows["max_discount"]).all())
            self.assertTrue(rows["price"].diff().iloc[1:].le(0).all())
            self.assertEqual(int(rows["units_sold"].sum() + rows["waste"].sum()),
                             int(rows["initial_stock"].iloc[0]), (scenario_id, strategy))
            self.assertTrue(rows["revenue"].eq(rows["price"] * rows["units_sold"]).all())
            self.assertEqual(int(rows["waste"].iloc[:-1].sum()), 0)

    def test_invalid_strategy_prices_are_rejected(self):
        scenario = replace(self.scenarios[0], initial_stock=1000)
        profile = generate_demand_profile(scenario, seed=2027)
        draws = generate_purchase_draws(scenario, profile, seed=2027)
        with self.assertRaisesRegex(ValueError, "merchant discount bounds"):
            simulate_strategy(scenario, "ml_based", profile, draws, portable_model=self.model,
                              price_strategy=lambda state: state.scenario.base_price)

        def increasing_price(state):
            rate = (state.scenario.max_discount if state.last_published_price is None
                    else state.scenario.min_discount)
            return calculate_price(
                base_price=state.scenario.base_price, total_time=state.scenario.total_time,
                remaining_time=state.remaining_time, stock=state.stock,
                min_discount=state.scenario.min_discount, max_discount=state.scenario.max_discount,
                strategy="fixed", fixed_discount_rate=rate,
            )["current_price"]

        with self.assertRaisesRegex(ValueError, "increased the last published price"):
            simulate_strategy(scenario, "ml_based", profile, draws, portable_model=self.model,
                              price_strategy=increasing_price)

    def test_fixed_seed_repeats_the_same_output(self):
        first_frame, first_scenarios, first_summary = b2_results(3, seed=2111)
        second_frame, second_scenarios, second_summary = b2_results(3, seed=2111)
        pd.testing.assert_frame_equal(first_frame, second_frame, check_exact=True)
        pd.testing.assert_frame_equal(first_scenarios, second_scenarios, check_exact=True)
        pd.testing.assert_frame_equal(first_summary, second_summary, check_exact=True)


if __name__ == "__main__":
    unittest.main()
