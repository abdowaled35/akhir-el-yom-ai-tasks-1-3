"""Focused checks for noise-aware demand model selection."""

import unittest

import pandas as pd

from demand_model import (
    FEATURE_COLUMNS, FEATURE_COLUMNS_8, MODEL_SIMPLICITY_ORDER,
    predict_demand, run_model_selection, select_model_by_fold_mae, train_final_model,
)


class DemandSelectionTests(unittest.TestCase):
    """Use synthetic fold errors to exercise the selection rule."""

    def test_complex_model_is_not_selected_within_one_standard_error(self):
        fold_mae = {
            "DummyRegressor": [1.0] * 5,
            "LinearRegression": [0.99] * 5,
            "DecisionTreeRegressor": [0.99] * 5,
            "RandomForestRegressor": [0.91, 0.94, 0.97, 1.00, 1.03],
        }
        selected, stats, rule = select_model_by_fold_mae(fold_mae)
        self.assertEqual(rule["best_model"], "RandomForestRegressor")
        self.assertGreaterEqual(rule["relative_improvement_over_baseline"], 0.02)
        self.assertLessEqual(stats["LinearRegression"]["mean"], rule["one_se_limit"])
        self.assertEqual(selected, "LinearRegression")

    def test_small_improvement_keeps_baseline(self):
        fold_mae = {
            "DummyRegressor": [1.0] * 5,
            "LinearRegression": [0.99] * 5,
            "DecisionTreeRegressor": [0.985] * 5,
            "RandomForestRegressor": [0.99] * 5,
        }
        selected, _, rule = select_model_by_fold_mae(fold_mae)
        self.assertLess(rule["relative_improvement_over_baseline"], 0.02)
        self.assertEqual(selected, "DummyRegressor")

    def test_both_feature_setups_use_the_same_selection_rule(self):
        rows = 20
        X7 = pd.DataFrame({
            "price": [10.0 + i % 4 for i in range(rows)],
            "discount": [0.1 + 0.05 * (i % 3) for i in range(rows)],
            "category": ["bakery" if i % 2 else "meals" for i in range(rows)],
            "stock": [10] * rows,
            "remaining_time": [0.25 * (1 + i % 4) for i in range(rows)],
            "day": [i % 7 for i in range(rows)],
            "hour": [12 + i % 4 for i in range(rows)],
        })
        X8 = X7.copy()
        X8["demand_level"] = pd.Series([i % 3 for i in range(rows)], dtype="int64")
        y = pd.Series([i % 4 for i in range(rows)], name="units_sold", dtype="int64")
        groups = pd.Series([f"S{i // 2:03d}" for i in range(rows)], name="scenario_id", dtype="str")

        for X, expected_columns in ((X7, FEATURE_COLUMNS), (X8, FEATURE_COLUMNS_8)):
            with self.subTest(feature_count=len(expected_columns)):
                self.assertEqual(tuple(X.columns), expected_columns)
                selection = run_model_selection(X, y, groups)
                self.assertEqual(tuple(selection.results), MODEL_SIMPLICITY_ORDER)
                self.assertIn(selection.selected_model, MODEL_SIMPLICITY_ORDER)
                self.assertEqual(selection.selection_rule["name"], "two_percent_gate_then_one_standard_error")
                self.assertTrue(all(scores["std"] >= 0 for scores in selection.cv_mae_stats.values()))

        model7 = train_final_model(X7, y, model_name="DummyRegressor")
        model8 = train_final_model(X8, y, model_name="DummyRegressor")
        inputs = dict(price=10.0, discount=0.1, category="bakery", stock=10,
                      remaining_time=0.5, day=1, hour=12)
        self.assertTrue(predict_demand(model7, **inputs)["available"])
        self.assertTrue(predict_demand(model8, **inputs, demand_level="low")["available"])
        with self.assertRaisesRegex(ValueError, "demand_level is required"):
            predict_demand(model8, **inputs)
        with self.assertRaisesRegex(ValueError, "must be omitted"):
            predict_demand(model7, **inputs, demand_level="low")


if __name__ == "__main__":
    unittest.main()
