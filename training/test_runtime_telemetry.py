import json
import tempfile
import unittest
from pathlib import Path
from runtime_telemetry import emit_event, verify_artifacts

class RuntimeTelemetryTests(unittest.TestCase):
    def test_events_are_append_only_jsonl_with_resource_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emit_event(root, "pretraining", "step", step=1, train_loss=2.0)
            emit_event(root, "pretraining", "checkpoint_saved", checkpoint="best.pt")
            rows = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["step"], 1)
            self.assertIn("resources", rows[0])

    def test_artifact_hashes_detect_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "best.pt").write_bytes(b"checkpoint")
            result = verify_artifacts(root)
            self.assertTrue(result["best.pt"]["exists"])
            self.assertEqual(len(result["best.pt"]["sha256"]), 64)
            self.assertFalse(result["last.pt"]["exists"])

if __name__ == "__main__":
    unittest.main()
