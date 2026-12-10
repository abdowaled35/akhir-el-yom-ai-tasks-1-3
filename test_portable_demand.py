"""Permanent parity checks for the published JSON and Joblib demand models."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import copy2

from demand_model import _save_model_bundle, build_model_pipeline, load_dataset, load_demand_model
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from portable_demand import build_portable_artifact, load_portable_model, predict_portable_demand
from train_demand import export_portable_model, verify_portable_parity


ROOT = Path(__file__).resolve().parent
PUBLISHED = (
    ("published_original_production", ROOT / "data/published/synthetic_sales.csv"),
    ("published_cairo_production", ROOT / "data/published/cairo_peaks/synthetic_sales.csv"),
)


class PortableDemandTests(unittest.TestCase):
    """Keep the deployed JSON aligned with its training artifact."""

    def test_published_json_matches_joblib_raw_and_clipped(self):
        for stem, dataset_path in PUBLISHED:
            with self.subTest(model=stem):
                model_path = ROOT / "models/retrained" / f"{stem}.joblib"
                metadata_path = model_path.with_name(f"{stem}_metadata.json")
                portable_path = model_path.with_name(f"{stem}_portable.json")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                artifact = load_portable_model(portable_path)
                self.assertEqual(artifact["dataset_sha256"], hashlib.sha256(dataset_path.read_bytes()).hexdigest())
                self.assertEqual(artifact["dataset_sha256"], metadata["dataset_sha256"])
                self.assertEqual(artifact["source_joblib_sha256"], hashlib.sha256(model_path.read_bytes()).hexdigest())
                self.assertEqual(artifact["evaluation_metrics"]["metric_prediction_type"], "clipped")
                pipeline = load_demand_model(model_path)
                checked = verify_portable_parity(artifact, pipeline, load_dataset(dataset_path))
                self.assertGreaterEqual(checked, 60)
                upper = predict_portable_demand(
                    artifact, price=18.95, discount=0.14, category="bakery", stock=1,
                    remaining_time=3.75, day=2, hour=9, demand_level="high"
                )
                self.assertGreater(upper["raw_prediction"], upper["predicted_units_sold"])
                self.assertEqual(upper["predicted_units_sold"], 1.0)
                lower = predict_portable_demand(
                    artifact, price=0, discount=0, category="dairy", stock=1,
                    remaining_time=0.25, day=6, hour=0, demand_level="low"
                )
                self.assertLess(lower["raw_prediction"], 0)
                self.assertEqual(lower["predicted_units_sold"], 0.0)

    def test_export_verifies_and_writes_current_model(self):
        stem, dataset_path = PUBLISHED[0]
        source = ROOT / "models/retrained" / f"{stem}.joblib"
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / source.name
            copy2(source, model_path)
            copy2(source.with_name(f"{stem}_metadata.json"),
                  model_path.with_name(f"{stem}_metadata.json"))
            portable_path = export_portable_model(model_path, dataset_path)
            artifact = load_portable_model(portable_path)
            self.assertEqual(artifact["source_joblib_sha256"], hashlib.sha256(model_path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                export_portable_model(model_path, dataset_path)

    def test_bad_feature_order_and_non_linear_selection_are_rejected(self):
        stem, _ = PUBLISHED[0]
        model_path = ROOT / "models/retrained" / f"{stem}.joblib"
        artifact = load_portable_model(model_path.with_name(f"{stem}_portable.json"))
        bad = dict(artifact, transformed_feature_names=list(reversed(artifact["transformed_feature_names"])))
        with self.assertRaisesRegex(ValueError, "feature order"):
            predict_portable_demand(bad, price=10, discount=0.2, category="bakery", stock=5,
                                    remaining_time=1, day=1, hour=12, demand_level="low")
        changed = dict(artifact, coefficients=list(artifact["coefficients"]))
        changed["coefficients"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "raw_prediction differs"):
            verify_portable_parity(changed, load_demand_model(model_path), load_dataset(PUBLISHED[0][1]))
        metadata = json.loads(model_path.with_name(f"{stem}_metadata.json").read_text(encoding="utf-8"))
        metadata["feature_setups"]["eight_features"]["selected_model"] = "RandomForestRegressor"
        with self.assertRaisesRegex(ValueError, "only a selected LinearRegression"):
            build_portable_artifact(load_demand_model(model_path), metadata)

    def test_json_inference_needs_only_standard_library(self):
        command = (
            "from portable_demand import load_portable_model, predict_portable_demand; "
            "model=load_portable_model('models/retrained/published_original_production_portable.json'); "
            "result=predict_portable_demand(model,price=10,discount=0.2,category='bakery',"
            "stock=5,remaining_time=1,day=1,hour=12,demand_level='low'); "
            "assert result['available'] and 0 <= result['predicted_units_sold'] <= 5"
        )
        result = subprocess.run([sys.executable, "-S", "-B", "-c", command],
                                cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_non_linear_production_is_rejected_before_bundle_writes(self):
        for estimator in (DecisionTreeRegressor(), RandomForestRegressor()):
            with self.subTest(estimator=type(estimator).__name__), tempfile.TemporaryDirectory() as directory:
                model_path = Path(directory) / "production.joblib"
                reference_path = model_path.with_name("production_reference_7.joblib")
                metadata_path = model_path.with_name("production_metadata.json")
                old_json = model_path.with_name("production_portable.json")
                model_path.write_bytes(b"previous production model")
                reference_path.write_bytes(b"previous reference model")
                metadata_path.write_text("previous metadata", encoding="utf-8")
                old_json.write_text("previous model", encoding="utf-8")
                pipeline = build_model_pipeline(estimator, include_demand_level=True)
                metadata = {"feature_setups": {"eight_features": {"selected_model": type(estimator).__name__}}}
                with self.assertRaisesRegex(ValueError, "no artifacts were written"):
                    _save_model_bundle(pipeline, pipeline, model_path, metadata, overwrite=True)
                self.assertEqual({path.name for path in Path(directory).iterdir()},
                                 {model_path.name, reference_path.name, metadata_path.name, old_json.name})
                self.assertEqual(model_path.read_bytes(), b"previous production model")
                self.assertEqual(reference_path.read_bytes(), b"previous reference model")
                self.assertEqual(metadata_path.read_text(encoding="utf-8"), "previous metadata")
                self.assertEqual(old_json.read_text(encoding="utf-8"), "previous model")

    def test_portable_loader_rejects_stale_adjacent_joblib(self):
        stem, _ = PUBLISHED[0]
        source = ROOT / "models/retrained" / f"{stem}_portable.json"
        with tempfile.TemporaryDirectory() as directory:
            portable_path = Path(directory) / source.name
            copy2(source, portable_path)
            self.assertEqual(load_portable_model(portable_path)["model_type"], "LinearRegression")
            portable_path.with_name(f"{stem}.joblib").write_bytes(b"new and different model")
            with self.assertRaisesRegex(ValueError, "JSON is stale"):
                load_portable_model(portable_path)


if __name__ == "__main__":
    unittest.main()
