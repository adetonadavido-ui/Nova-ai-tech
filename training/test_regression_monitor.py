import json
import tempfile
import unittest
from pathlib import Path

from regression_monitor import analyse, load_evaluations


class RegressionMonitorTests(unittest.TestCase):
    def event(self, step, val, train=1.0):
        return {
            "schema": "nova-run-event-v1", "stage": "scratch_pretraining",
            "event": "evaluation", "step": step, "validation_loss": val,
            "train_loss": train, "validation_bits_per_byte": 1.2,
        }

    def test_detects_latest_and_sustained_regression(self):
        rows = [
            self.event(10, 1.0), self.event(20, 1.01),
            self.event(30, 1.02), self.event(40, 1.3),
            self.event(50, 1.4), self.event(60, 1.5),
        ]
        report = analyse(rows, window=2, regression_threshold=0.05)
        codes = {item["code"] for item in report["warnings"]}
        self.assertEqual(report["status"], "warning")
        self.assertIn("latest_validation_regression", codes)
        self.assertIn("sustained_validation_regression", codes)
        self.assertFalse(report["policy"]["automatic_training_stop"])

    def test_no_regression_for_improving_loss(self):
        report = analyse([self.event(10, 2.0), self.event(20, 1.8), self.event(30, 1.5)])
        self.assertEqual(report["status"], "no_regression_detected")
        self.assertEqual(report["best_step"], 30)

    def test_flags_possible_train_validation_gap(self):
        report = analyse([self.event(10, 2.0, 1.0)])
        self.assertIn("possible_train_validation_gap", {w["code"] for w in report["warnings"]})

    def test_rejects_empty_evaluation_history(self):
        with self.assertRaisesRegex(ValueError, "No valid"):
            analyse([])

    def test_rejects_nonfinite_validation_loss(self):
        with self.assertRaisesRegex(ValueError, "invalid validation_loss"):
            analyse([self.event(1, float("nan"))])

    def test_loads_only_scratch_evaluation_events(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            rows = [
                self.event(10, 1.5),
                {"schema": "nova-run-event-v1", "stage": "orchestrator", "event": "stage_completed"},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows))
            result = load_evaluations(path)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["step"], 10)

    def test_rejects_corrupt_event_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            path.write_text("{broken")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                load_evaluations(path)


if __name__ == "__main__":
    unittest.main()
