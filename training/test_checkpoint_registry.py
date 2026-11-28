import tempfile
import unittest
from pathlib import Path
from checkpoint_artifact_registry import register_checkpoint, load_registry, verify_record, recover_latest, verify_all

class CheckpointRegistryTests(unittest.TestCase):
    def test_register_verify_and_recover_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run-a"
            run.mkdir()
            checkpoint = run / "best.pt"
            checkpoint.write_bytes(b"nova-checkpoint-v1")
            registry = root / "registry.jsonl"
            record = register_checkpoint(checkpoint, registry, run)
            self.assertTrue(verify_record(record)["verified"])
            recovered = recover_latest(registry, root / "recovery" / "restored.pt")
            self.assertEqual(recovered["status"], "recovered_verified_copy")
            self.assertEqual((root / "recovery" / "restored.pt").read_bytes(), checkpoint.read_bytes())

    def test_tampered_checkpoint_is_not_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "last.pt"
            checkpoint.write_bytes(b"original")
            registry = root / "registry.jsonl"
            record = register_checkpoint(checkpoint, registry)
            checkpoint.write_bytes(b"tampered")
            self.assertFalse(verify_record(record)["verified"])
            with self.assertRaises(ValueError):
                recover_latest(registry, root / "restored.pt")

    def test_verify_all_reports_tampered_artifacts_as_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"original")
            registry = root / "registry.jsonl"
            register_checkpoint(checkpoint, registry)
            checkpoint.write_bytes(b"tampered")
            result = verify_all(registry)
            self.assertEqual(result["status"], "integrity_failure")
            self.assertEqual(result["failed_count"], 1)

    def test_duplicate_registration_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"same")
            registry = root / "registry.jsonl"
            first = register_checkpoint(checkpoint, registry)
            second = register_checkpoint(checkpoint, registry)
            self.assertEqual(first["sha256"], second["sha256"])
            self.assertEqual(len(load_registry(registry)), 1)

    def test_recovery_never_overwrites_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"ok")
            registry = root / "registry.jsonl"
            register_checkpoint(checkpoint, registry)
            destination = root / "existing.pt"
            destination.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                recover_latest(registry, destination)
            self.assertEqual(destination.read_bytes(), b"keep")

if __name__ == "__main__":
    unittest.main()
