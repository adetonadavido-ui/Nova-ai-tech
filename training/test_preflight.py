import json
import tempfile
import unittest
from pathlib import Path
from preflight import inspect

class PreflightTests(unittest.TestCase):
    def test_valid_minimum_corpus_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            for name in ("a.md", "b.md"):
                (corpus / name).write_text("NOVA research document", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"documents": [
                {"path": "a.md"}, {"path": "b.md"}]}), encoding="utf-8")
            result = inspect(corpus, manifest, root / "runs" / "report.json", False)
            self.assertEqual(result["status"], "pass")

    def test_missing_manifest_document_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"documents": [
                {"path": "missing.md"}, {"path": "../outside.txt"}]}), encoding="utf-8")
            result = inspect(corpus, manifest, root / "report.json", False)
            self.assertEqual(result["status"], "blocked")

if __name__ == "__main__":
    unittest.main()
