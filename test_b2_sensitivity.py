"""Check the B2 penalty analysis against the unchanged optimizer default."""

import unittest

import pandas as pd

from b2_comparison import DEFAULT_MODEL_JSON, b2_results
from b2_sensitivity import PENALTY_LEVELS, sweep_scenarios
from portable_demand import load_portable_model
from sales_simulator import generate_scenarios


class PenaltySensitivityTests(unittest.TestCase):
    """Verify shared scenarios, accounting, reproducibility and the 40% reference."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_portable_model(DEFAULT_MODEL_JSON)
        cls.scenarios = generate_scenarios(3, seed=2027)
        cls.table = sweep_scenarios(cls.scenarios, cls.model, seed=2027)

    def test_all_penalties_use_the_same_stock_and_fixed_reference(self):
        self.assertEqual(tuple(self.table["penalty_fraction"]), PENALTY_LEVELS)
        initial_stock = sum(scenario.initial_stock for scenario in self.scenarios)
        self.assertTrue((self.table["sold"] + self.table["wasted"]).eq(initial_stock).all())
        self.assertEqual(self.table["fixed_revenue"].nunique(), 1)
        self.assertEqual(self.table["fixed_wasted"].nunique(), 1)
        self.assertTrue(self.table["at_max_discount_count"].le(self.table["pricing_decisions"]).all())
        self.assertTrue(self.table["result_type"].eq("simulated").all())

    def test_forty_percent_reproduces_default_ml_result(self):
        _, _, strategy_summary = b2_results(3, seed=2027)
        ml = strategy_summary.set_index("strategy").loc["ml_based"]
        fixed = strategy_summary.set_index("strategy").loc["fixed"]
        forty = self.table.set_index("penalty_fraction").loc[0.40]
        self.assertEqual(forty["revenue"], round(ml["total_revenue_egp"], 2))
        self.assertEqual(forty["sold"], ml["total_units_sold"])
        self.assertEqual(forty["wasted"], ml["total_waste"])
        self.assertEqual(forty["fixed_revenue"], round(fixed["total_revenue_egp"], 2))
        self.assertEqual(forty["fixed_wasted"], fixed["total_waste"])

    def test_same_seed_repeats_the_table(self):
        repeated = sweep_scenarios(self.scenarios, self.model, seed=2027)
        pd.testing.assert_frame_equal(self.table, repeated, check_exact=True)


if __name__ == "__main__":
    unittest.main()
