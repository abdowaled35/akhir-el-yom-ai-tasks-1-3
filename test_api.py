"""HTTP checks for the four Week 2 A5 FastAPI routes."""

import unittest

from fastapi.testclient import TestClient

from main import CATEGORY_TO_MODEL, app


class ApiTests(unittest.TestCase):
    """Exercise normal responses, unavailable listings and invalid requests."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def setUp(self):
        self.pricing = dict(
            base_price=100, total_time=10, remaining_time=5, stock=10,
            min_discount=0.2, max_discount=0.6, strategy="linear",
        )
        self.prediction = dict(
            price=60, discount=0.4, category="bakery", stock=10,
            remaining_time=5, day=2, hour=12, demand_level="medium",
        )
        self.optimization = dict(
            base_price=100, total_time=10, remaining_time=5, stock=10,
            min_discount=0.2, max_discount=0.6, category="bakery", day=2,
            hour=12, demand_level="medium", candidate_count=3,
        )

    def test_health_confirms_json_model_loaded(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertTrue(response.json()["model_loaded"])
        self.assertEqual(len(response.json()["model_dataset_sha256"]), 64)

    def test_calculate_price_and_cap(self):
        response = self.client.post("/pricing/calculate", json=self.pricing)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["current_price"], 60.0)
        self.assertAlmostEqual(response.json()["discount"], 0.4)
        self.assertFalse(response.json()["cap_applied"])
        capped = self.client.post("/pricing/calculate", json={
            **self.pricing, "strategy": "fixed", "fixed_discount_rate": 0.2,
            "last_published_price": 55,
        })
        self.assertEqual(capped.status_code, 200)
        self.assertEqual(capped.json()["current_price"], 55.0)
        self.assertAlmostEqual(capped.json()["discount"], 0.45)
        self.assertTrue(capped.json()["cap_applied"])
        self.assertEqual(capped.json()["reason"], "capped_by_last_published_price")

    def test_pricing_bound_conflict_returns_unavailable_422(self):
        for route, payload in (
            ("/pricing/calculate", {**self.pricing, "last_published_price": 35}),
            ("/pricing/optimize", {**self.optimization, "last_published_price": 35}),
        ):
            with self.subTest(route=route):
                response = self.client.post(route, json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["reason"], "pricing_bounds_not_applicable")
                self.assertFalse(response.json()["available"])
                self.assertIn("last_published_price", response.json()["detail"])

    def test_prediction_returns_raw_clipped_and_demand_level(self):
        response = self.client.post("/pricing/predict-demand", json=self.prediction)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["demand_level_used"], "medium")
        self.assertGreater(result["raw_prediction"], 0)
        self.assertAlmostEqual(result["predicted_units_sold"], result["raw_prediction"])
        self.assertEqual(result["prediction_interval_minutes"], 15)
        clipped = self.client.post("/pricing/predict-demand", json={
            **self.prediction, "stock": 1, "demand_level": "high",
        })
        self.assertEqual(clipped.status_code, 200)
        self.assertGreater(clipped.json()["raw_prediction"], clipped.json()["predicted_units_sold"])
        self.assertEqual(clipped.json()["predicted_units_sold"], 1.0)

    def test_optimize_returns_candidate_decision_and_cap(self):
        response = self.client.post("/pricing/optimize", json=self.optimization)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["strategy"], "ml_optimized")
        self.assertEqual(result["prediction_interval_minutes"], 15)
        self.assertEqual(len(result["candidates"]), 3)
        self.assertGreaterEqual(result["discount"], self.optimization["min_discount"])
        self.assertLessEqual(result["discount"], self.optimization["max_discount"])
        capped = self.client.post("/pricing/optimize", json={
            **self.optimization, "last_published_price": 55,
        })
        self.assertEqual(capped.status_code, 200)
        self.assertLessEqual(capped.json()["current_price"], 55)
        self.assertTrue(capped.json()["cap_applied"])
        self.assertTrue(all(item["current_price"] <= 55 for item in capped.json()["candidates"]))

    def test_unavailable_listing_returns_200_on_all_pricing_routes(self):
        cases = (
            ("expired", {"remaining_time": 0}),
            ("out_of_stock", {"stock": 0}),
            ("expired", {"remaining_time": 0, "stock": 0}),
        )
        for reason, changes in cases:
            for route, base in (
                ("/pricing/calculate", self.pricing),
                ("/pricing/predict-demand", self.prediction),
                ("/pricing/optimize", self.optimization),
            ):
                with self.subTest(route=route, reason=reason, changes=changes):
                    response = self.client.post(route, json={**base, **changes})
                    self.assertEqual(response.status_code, 200)
                    self.assertFalse(response.json()["available"])
                    self.assertEqual(response.json()["reason"], reason)
                    if route == "/pricing/predict-demand":
                        self.assertIsNone(response.json()["raw_prediction"])
                        self.assertEqual(response.json()["predicted_units_sold"], 0.0)
                    else:
                        self.assertIsNone(response.json()["current_price"])

    def test_unknown_category_and_missing_demand_level_are_422(self):
        accepted = ", ".join(sorted(CATEGORY_TO_MODEL))
        for route, base in (
            ("/pricing/predict-demand", self.prediction),
            ("/pricing/optimize", self.optimization),
        ):
            with self.subTest(route=route):
                unknown = self.client.post(route, json={**base, "category": "unknown"})
                self.assertEqual(unknown.status_code, 422)
                self.assertIn(accepted, unknown.json()["detail"])
                missing = dict(base)
                del missing["demand_level"]
                response = self.client.post(route, json=missing)
                self.assertEqual(response.status_code, 422)
                self.assertIn("demand_level", response.json()["detail"])

    def test_invalid_inputs_are_422_with_field_names(self):
        for route, base, change, field in (
            ("/pricing/calculate", self.pricing, {"remaining_time": -1}, "remaining_time"),
            ("/pricing/calculate", self.pricing, {"stock": True}, "stock"),
            ("/pricing/calculate", self.pricing, {"category": "bakery"}, "category"),
            ("/pricing/predict-demand", self.prediction, {"hour": 24}, "hour"),
            ("/pricing/optimize", self.optimization, {"candidate_count": 1}, "candidate_count"),
        ):
            with self.subTest(route=route, field=field):
                response = self.client.post(route, json={**base, **change})
                self.assertEqual(response.status_code, 422)
                self.assertIn(field, response.json()["detail"])

    def test_openapi_has_real_examples_for_each_request_and_response(self):
        document = self.client.get("/openapi.json")
        self.assertEqual(document.status_code, 200)
        self.assertTrue({
            "/health", "/pricing/calculate", "/pricing/predict-demand", "/pricing/optimize"
        }.issubset(document.json()["paths"]))
        schemas = document.json()["components"]["schemas"]
        for name in ("CalculateRequest", "CalculateResponse", "PredictRequest", "PredictResponse",
                     "OptimizeRequest", "OptimizeResponse", "CandidateResponse", "HealthResponse"):
            with self.subTest(schema=name):
                self.assertTrue(schemas[name].get("examples"))

    def test_localhost_cors_preflight(self):
        response = self.client.options("/pricing/calculate", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:3000")


if __name__ == "__main__":
    unittest.main()
