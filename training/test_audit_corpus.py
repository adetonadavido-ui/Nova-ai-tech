"""Unit tests for NOVA corpus audit helpers."""
import json
import tempfile
import unittest
from pathlib import Path

from audit_corpus import load_documents, split_records, coverage
from nova_tokenizer import NOVATokenizer


class CorpusAuditTests(unittest.TestCase):
    def test_manifest_checks_consent_paths_and_unique_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "one.md").write_text("Original corpus document alpha.", encoding="utf-8")
            (root / "two.md").write_text("A second independent corpus document.", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "document_count": 2,
                "documents": [
                    {"path": "one.md", "source": "Original", "license": "Project-created", "consent": True},
                    {"path": "two.md", "source": "Original", "license": "Project-created", "consent": True}
                ]
            }), encoding="utf-8")
            records, _ = load_documents(manifest, root)
            self.assertEqual(len(records), 2)
            self.assertEqual(len(records[0]["sha256"]), 64)

    def test_document_split_is_repeatable_and_disjoint(self):
        records = [{"path": f"{i}.md", "text": f"Document {i}"} for i in range(10)]
        train_a, validation_a = split_records(records, 0.2, 42)
        train_b, validation_b = split_records(records, 0.2, 42)
        self.assertEqual([x["path"] for x in train_a], [x["path"] for x in train_b])
        self.assertEqual([x["path"] for x in validation_a], [x["path"] for x in validation_b])
        self.assertFalse({x["path"] for x in train_a} & {x["path"] for x in validation_a})

    def test_unknown_token_coverage_is_measured(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.md"
            path.write_text("known known known", encoding="utf-8")
            tokenizer = NOVATokenizer.train([path])
            rows = [{"path": "validation.md", "text": "known unseenword"}]
            result = coverage(tokenizer, rows)
            self.assertEqual(result["token_count"], 2)
            self.assertEqual(result["unknown_tokens"], 1)
            self.assertEqual(result["unknown_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
