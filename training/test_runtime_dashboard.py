import tempfile
import unittest
from pathlib import Path
from runtime_dashboard import build, render

class RuntimeDashboardTests(unittest.TestCase):
    def test_empty_run_is_reported_without_claiming_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = build(Path(tmp))
            self.assertEqual(report["status"], "no_telemetry_found")
            self.assertEqual(report["event_count"], 0)
            self.assertIn("not a production", render(report))

    def test_dashboard_includes_recorded_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "events.jsonl").write_text(
                '{"event":"evaluation","stage":"pretraining","step":2,"validation_loss":1.2}\n',
                encoding="utf-8")
            report = build(root)
            self.assertEqual(len(report["evaluation_history"]), 1)
            self.assertIn("1.2", render(report))

if __name__ == "__main__":
    unittest.main()
