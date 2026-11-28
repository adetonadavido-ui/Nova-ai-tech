import json
import tempfile
import unittest
from pathlib import Path

from evaluate_retrieval import run


class RetrievalEvaluationCLITests(unittest.TestCase):
    def test_writes_hashed_evaluation_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "benchmark.json"
            target = root / "out" / "report.json"
            source.write_text(json.dumps({
                "expected": {"q1": ["chunk-a"]},
                "retrieved": {"q1": ["chunk-a", "chunk-b"]},
            }), encoding="utf-8")
            result = run(source, target, 2)
            saved = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(saved["benchmark_sha256"], result["benchmark_sha256"])
            self.assertEqual(saved["macro_recall_at_k"], 1.0)

    def test_rejects_missing_mappings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "bad.json"
            source.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected and retrieved"):
                run(source, root / "report.json")


if __name__ == "__main__":
    unittest.main()
