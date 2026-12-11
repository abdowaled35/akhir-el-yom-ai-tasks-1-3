"""HTTP checks for the Week 1 synthetic simulation endpoint."""

import math
import unittest

from fastapi.testclient import TestClient

from main import app


class SimulateApiTests(unittest.TestCase):
    """Check reproducibility, inventory accounting and request validation."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def setUp(self):
        self.payload = {
            "category": "bakery", "base_price": 100, "stock": 20,
            "total_time_hours": 10, "remaining_time_hours": 5,
            "day_of_week": 2, "hour": 12, "demand_level": "medium",
            "scenarios": 10, "seed": 42,
        }

    def test_happy_path_varies_conditions_and_finishes_each_listing(self):
        response = self.client.post("/pricing/simulate", json=self.payload)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["available"])
        self.assertIsNone(result["reason"])
        self.assertEqual(result["scenarios_run"], 10)
        self.assertEqual(len(result["scenario_preview"]), 10)
        self.assertEqual(result["scenario_preview"][0]["remaining_time_hours"], 5)
        self.assertEqual(result["scenario_preview"][0]["initial_demand_level"], "medium")
        self.assertIn("low", {item["initial_demand_level"] for item in result["scenario_preview"]})
        self.assertIn("high", {item["initial_demand_level"] for item in result["scenario_preview"]})
        self.assertGreater(len({item["remaining_time_hours"] for item in result["scenario_preview"]}), 1)
        self.assertEqual({item["price_sensitivity"] for item in result["scenario_preview"]},
                         {0.5, 1.0, 1.5})
        for item in result["scenario_preview"]:
            self.assertEqual(item["units_sold"] + item["wasted"], self.payload["stock"])
            self.assertGreaterEqual(item["units_sold"], 0)
            self.assertGreaterEqual(item["wasted"], 0)

    def test_same_seed_repeats_exact_output(self):
        first = self.client.post("/pricing/simulate", json=self.payload)
        second = self.client.post("/pricing/simulate", json=self.payload)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(first.json(), second.json())

    def test_invalid_inputs_return_422_with_field(self):
        cases = (
            ({"category": "unknown"}, "category"),
            ({"base_price": -1}, "base_price"),
            ({"base_price": "NaN"}, "base_price"),
            ({"total_time_hours": 0}, "total_time_hours"),
            ({"remaining_time_hours": -0.25}, "remaining_time_hours"),
            ({"remaining_time_hours": 11}, "remaining_time_hours"),
            ({"remaining_time_hours": 0.3}, "remaining_time_hours"),
            ({"stock": -1}, "stock"),
            ({"stock": True}, "stock"),
            ({"day_of_week": 7}, "day_of_week"),
            ({"hour": 24}, "hour"),
            ({"demand_level": "unknown"}, "demand_level"),
            ({"scenarios": 0}, "scenarios"),
            ({"scenarios": 501}, "scenarios"),
            ({"seed": True}, "seed"),
        )
        for change, field in cases:
            with self.subTest(change=change):
                response = self.client.post("/pricing/simulate", json={**self.payload, **change})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn(field, response.json()["detail"])

    def test_aggregate_matches_all_ten_scenario_values(self):
        response = self.client.post("/pricing/simulate", json=self.payload)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        preview = result["scenario_preview"]
        self.assertTrue(math.isclose(result["total_revenue"],
                                     sum(item["revenue"] for item in preview), abs_tol=1e-8))
        self.assertEqual(result["total_units_sold"], sum(item["units_sold"] for item in preview))
        self.assertEqual(result["total_wasted"], sum(item["wasted"] for item in preview))
        if result["total_units_sold"]:
            self.assertTrue(math.isclose(result["average_price"],
                                         result["total_revenue"] / result["total_units_sold"],
                                         abs_tol=1e-10))
            weighted = sum(item["average_realized_discount"] * item["units_sold"]
                           for item in preview if item["units_sold"])
            self.assertTrue(math.isclose(result["average_realized_discount"],
                                         weighted / result["total_units_sold"], abs_tol=1e-10))

    def test_unavailable_listing_skips_simulation(self):
        for change, expected_reason in (
            ({"remaining_time_hours": 0}, "expired"),
            ({"stock": 0}, "out_of_stock"),
            ({"remaining_time_hours": 0, "stock": 0}, "expired"),
        ):
            with self.subTest(change=change):
                response = self.client.post("/pricing/simulate", json={**self.payload, **change})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertFalse(result["available"])
                self.assertEqual(result["reason"], expected_reason)
                self.assertEqual(result["scenarios_run"], 0)
                self.assertEqual(result["scenario_preview"], [])

    def test_first_ten_are_only_a_preview_of_larger_run(self):
        response = self.client.post("/pricing/simulate", json={**self.payload, "scenarios": 11})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["scenarios_run"], 11)
        self.assertEqual(len(result["scenario_preview"]), 10)
        self.assertGreaterEqual(result["total_units_sold"],
                                sum(item["units_sold"] for item in result["scenario_preview"]))

    def test_original_duration_changes_adaptive_discount(self):
        listing = {**self.payload, "scenarios": 1}
        early = self.client.post("/pricing/simulate", json={**listing, "total_time_hours": 5})
        later = self.client.post("/pricing/simulate", json={**listing, "total_time_hours": 10})
        self.assertEqual(early.status_code, 200, early.text)
        self.assertEqual(later.status_code, 200, later.text)
        self.assertGreater(later.json()["average_realized_discount"],
                           early.json()["average_realized_discount"])

    def test_openapi_describes_simulation_request_and_response(self):
        document = self.client.get("/openapi.json")
        self.assertEqual(document.status_code, 200)
        self.assertIn("/pricing/simulate", document.json()["paths"])
        schemas = document.json()["components"]["schemas"]
        self.assertTrue(schemas["SimulateRequest"]["examples"])
        self.assertTrue(schemas["SimulateResponse"]["examples"])


if __name__ == "__main__":
    unittest.main()
