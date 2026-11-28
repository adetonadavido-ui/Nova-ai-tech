import json
import tempfile
import unittest
from pathlib import Path

from experiment_manager import (
    compare_experiments, create_experiment, load_events, recover_stale,
    update_experiment,
)


class ExperimentManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = self.root / "experiments.jsonl"
        self.config = {"tokenizer": "bpe", "seed": 42, "validation_fraction": 0.1,
                       "model": {"width": 32, "layers": 1}}

    def tearDown(self):
        self.temp.cleanup()

    def create(self, name="run-a", config=None):
        return create_experiment(self.root / name, self.registry,
                                 config or self.config, {})

    def test_create_records_unique_id_and_fingerprint(self):
        record = self.create()
        self.assertEqual(record["status"], "running")
        self.assertEqual(len(record["run_id"]), 32)
        self.assertEqual(len(record["config_sha256"]), 64)
        self.assertEqual(load_events(self.registry)[0]["event"], "created")

    def test_duplicate_metadata_refused(self):
        self.create()
        with self.assertRaises(FileExistsError):
            self.create()

    def test_lifecycle_terminal_state(self):
        record = self.create()
        finished = update_experiment(Path(record["run_dir"]), "completed", stage="all_stages")
        self.assertEqual(finished["status"], "completed")
        with self.assertRaisesRegex(ValueError, "Terminal"):
            update_experiment(Path(record["run_dir"]), "failed")

    def test_failure_metadata(self):
        record = self.create()
        failed = update_experiment(Path(record["run_dir"]), "failed",
                                   failure={"stage": "pretraining", "return_code": 1})
        self.assertEqual(failed["failure"]["stage"], "pretraining")

    def test_compatibility_groups_identical_configs(self):
        first = self.create("run-a")
        second = self.create("run-b")
        other = dict(self.config, tokenizer="word")
        self.create("run-c", other)
        result = compare_experiments(self.registry)
        self.assertEqual(result["total_experiments"], 3)
        counts = sorted(group["experiment_count"] for group in result["compatibility_groups"])
        self.assertEqual(counts, [1, 2])
        self.assertNotEqual(first["run_id"], second["run_id"])

    def test_recovery_marks_old_running_record_interrupted(self):
        record = self.create()
        update_experiment(Path(record["run_dir"]), "running", stage="preflight")
        update_experiment(Path(record["run_dir"]), "running", stage="corpus_audit")
        result = recover_stale(self.registry, older_than_seconds=10,
                               now=record["created_at_unix"] + 20)
        self.assertEqual(result["count"], 1)
        saved = json.loads((Path(record["run_dir"]) / "experiment.json").read_text())
        self.assertEqual(saved["status"], "interrupted")
        self.assertFalse(result["automatic_resume"])

    def test_recent_run_is_not_recovered(self):
        record = self.create()
        result = recover_stale(self.registry, older_than_seconds=3600,
                               now=record["created_at_unix"] + 10)
        self.assertEqual(result["count"], 0)

    def test_invalid_recovery_age_rejected(self):
        with self.assertRaises(ValueError):
            recover_stale(self.registry, older_than_seconds=0)

    def test_event_log_rejects_bad_schema(self):
        self.registry.write_text(json.dumps({"schema": "wrong"}) + "\n")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            load_events(self.registry)


if __name__ == "__main__":
    unittest.main()
