import json
import tempfile
import unittest
from pathlib import Path
from package_for_serving import prepare, sha256

class ServingPackageTests(unittest.TestCase):
    def make_run(self, root):
        run = root / "run"
        run.mkdir()
        (run / "best.pt").write_bytes(b"trusted test weights")
        tokenizer = {"format": "nova-word-v1", "vocab": {
            "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|unk|>": 3,
            "<|system|>": 4, "<|user|>": 5, "<|assistant|>": 6}}
        (run / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
        manifest = {"stage": "scratch_pretraining", "version": "test",
                    "training_status": "scratch_pretraining_completed",
                    "tokenizer": {"format": "nova-word-v1"}}
        (run / "training_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        evaluation = {"checkpoint_sha256": sha256(run / "best.pt"),
                      "tokenizer_sha256": sha256(run / "tokenizer.json"),
                      "tokenizer_format": "nova-word-v1", "examples": 12,
                      "test_sha256": "a" * 64}
        eval_path = root / "evaluation.json"
        eval_path.write_text(json.dumps(evaluation), encoding="utf-8")
        gate = {"status": "pass", "scope": "research_demo_only",
                "production_approval": False,
                "checkpoint_sha256": sha256(run / "best.pt"),
                "evaluation_sha256": sha256(eval_path)}
        gate_path = root / "release-gate.json"
        gate_path.write_text(json.dumps(gate), encoding="utf-8")
        return run, eval_path, gate_path

    def test_prepares_only_hash_matched_research_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, evaluation, gate = self.make_run(root)
            destination = root / "package"
            result = prepare(run, evaluation, gate, destination)
            self.assertEqual(result["status"], "package_prepared")
            self.assertEqual(sha256(destination / "best.pt"), sha256(run / "best.pt"))
            metadata = json.loads((destination / "serving-package.json").read_text())
            self.assertFalse(metadata["production_approval"])
            self.assertFalse(metadata["activation_performed"])

    def test_blocks_mismatched_release_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, evaluation, gate = self.make_run(root)
            data = json.loads(gate.read_text())
            data["checkpoint_sha256"] = "0" * 64
            gate.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "different checkpoint"):
                prepare(run, evaluation, gate, root / "blocked")

    def test_blocks_missing_human_release_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, evaluation, gate = self.make_run(root)
            data = json.loads(gate.read_text())
            data["status"] = "blocked"
            gate.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "has not passed"):
                prepare(run, evaluation, gate, root / "blocked")

    def test_refuses_to_overwrite_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, evaluation, gate = self.make_run(root)
            destination = root / "existing"
            destination.mkdir()
            with self.assertRaises(FileExistsError):
                prepare(run, evaluation, gate, destination)

if __name__ == "__main__":
    unittest.main()
