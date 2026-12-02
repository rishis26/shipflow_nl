"""Unit tests for scripts/evaluate_shipflow.py prediction-file load/save workflows."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_shipflow  # noqa: E402
from catalogue_loader import DEFAULT_V3_CATALOGUE_PATH, load_v3_catalogue  # noqa: E402


class TestEvaluateShipflowPredictionsWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_v3_catalogue(DEFAULT_V3_CATALOGUE_PATH)
        cls.test_file = PROJECT_ROOT / "data/processed/shipflow_v3_1/test.jsonl"
        cls.manifest_file = PROJECT_ROOT / "data/processed/shipflow_v3_1/manifest.json"
        cls.records, _ = evaluate_shipflow.load_test_records(cls.test_file, cls.manifest_file)
        cls.sample_gold_3 = [rec["messages"][-1]["content"] for rec in cls.records[:3]]

    def _make_args(
        self,
        predictions_file: Path | None,
        limit: int | None = 3,
        out_report: Path | None = None,
    ) -> Namespace:
        return Namespace(
            test_file=self.test_file,
            manifest_file=self.manifest_file,
            catalogue=DEFAULT_V3_CATALOGUE_PATH,
            model=evaluate_shipflow.DEFAULT_MODEL_ID,
            adapter_path=Path("models/adapters/shipflow_diagnostic"),
            max_tokens=128,
            limit=limit,
            predictions_file=predictions_file,
            out_report=out_report,
            self_test=False,
        )

    def test_missing_predictions_file_generates_saves_and_evaluates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "nested" / "sub" / "preds.json"
            self.assertFalse(pred_path.exists())
            args = self._make_args(predictions_file=pred_path, limit=3)

            with mock.patch.object(
                evaluate_shipflow,
                "generate_with_mlx",
                return_value=list(self.sample_gold_3),
            ) as gen_mock:
                result = evaluate_shipflow.run_evaluation(args, self.bundle)

            gen_mock.assert_called_once()
            self.assertTrue(pred_path.exists())
            saved = json.loads(pred_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["count"], 3)
            self.assertEqual(saved["predictions"], self.sample_gold_3)
            self.assertEqual(result["evaluated_records"], 3)
            self.assertEqual(result["failures_summary"], {})

    def test_existing_json_predictions_file_reused_without_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "existing_preds.json"
            evaluate_shipflow.save_predictions_file(
                pred_path,
                self.sample_gold_3,
                model_id=evaluate_shipflow.DEFAULT_MODEL_ID,
                adapter_path=Path("models/adapters/shipflow_diagnostic"),
                max_tokens=128,
            )
            args = self._make_args(predictions_file=pred_path, limit=3)

            with mock.patch.object(evaluate_shipflow, "generate_with_mlx") as gen_mock:
                result = evaluate_shipflow.run_evaluation(args, self.bundle)

            gen_mock.assert_not_called()
            self.assertEqual(result["evaluated_records"], 3)
            self.assertEqual(result["failures_summary"], {})

    def test_existing_jsonl_predictions_file_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "existing_preds.jsonl"
            evaluate_shipflow.save_predictions_file(
                pred_path,
                self.sample_gold_3,
                model_id=evaluate_shipflow.DEFAULT_MODEL_ID,
                adapter_path=None,
                max_tokens=128,
            )
            args = self._make_args(predictions_file=pred_path, limit=3)

            with mock.patch.object(evaluate_shipflow, "generate_with_mlx") as gen_mock:
                result = evaluate_shipflow.run_evaluation(args, self.bundle)

            gen_mock.assert_not_called()
            self.assertEqual(result["evaluated_records"], 3)
            self.assertEqual(result["failures_summary"], {})

    def test_existing_predictions_count_mismatch_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "bad_count.json"
            pred_path.write_text(json.dumps({"predictions": self.sample_gold_3[:2]}), encoding="utf-8")
            args = self._make_args(predictions_file=pred_path, limit=3)

            with mock.patch.object(evaluate_shipflow, "generate_with_mlx") as gen_mock:
                with self.assertRaises(ValueError) as ctx:
                    evaluate_shipflow.run_evaluation(args, self.bundle)

            gen_mock.assert_not_called()
            self.assertIn("Prediction count mismatch", str(ctx.exception))

    def test_malformed_predictions_json_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "malformed.json"
            pred_path.write_text("{bad json", encoding="utf-8")
            args = self._make_args(predictions_file=pred_path, limit=3)

            with self.assertRaises(ValueError) as ctx:
                evaluate_shipflow.run_evaluation(args, self.bundle)
            self.assertIn("Invalid JSON in predictions file", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
