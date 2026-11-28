"""Unit tests for NOVA corpus audit helpers."""
import json
import tempfile
import unittest
from pathlib import Path

from audit_corpus import (load_documents, split_records, coverage,\n                          near_duplicate_documents, review_status_summary,\n                          document_quality_profile)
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


    def test_near_duplicate_detector_finds_high_overlap(self):
        records = [
            {"path": "a.md", "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"},
            {"path": "b.md", "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda extra"},
            {"path": "c.md", "text": "completely unrelated orange bicycle mountain river cloud"},
        ]
        pairs = near_duplicate_documents(records, threshold=0.65, shingle_size=3)
        self.assertEqual(len(pairs), 1)
        self.assertEqual({pairs[0]["path_a"], pairs[0]["path_b"]}, {"a.md", "b.md"})
        self.assertGreaterEqual(pairs[0]["jaccard_similarity"], 0.65)

    def test_near_duplicate_threshold_is_validated(self):
        with self.assertRaisesRegex(ValueError, "between 0.5 and 1.0"):
            near_duplicate_documents([], threshold=0.4)

    def test_review_status_summary_does_not_claim_independent_review(self):
        records = [{"path": "a.md"}, {"path": "b.md"}]
        manifest = {"documents": [
            {"human_reviewed": True, "review_status": "reviewed"},
            {"human_reviewed": False, "review_status": "pending"},
        ]}
        result = review_status_summary(records, manifest)
        self.assertEqual(result["documents_marked_human_reviewed"], 1)
        self.assertEqual(result["documents_not_marked_human_reviewed"], 1)
        self.assertFalse(result["all_documents_human_reviewed"])
        self.assertIn("not independent proof", result["note"])


    def test_document_quality_profile_reports_structural_signals(self):
        rows = [
            {"path": "short.md", "text": "Only one short sentence."},
            {"path": "structured.md", "text": "# Topic\\n\\nA useful sentence. Another sentence?\\n\\n- First item\\n- Second item"},
        ]
        result = document_quality_profile(rows)
        self.assertEqual(len(result["documents"]), 2)
        self.assertIn("short_document", result["documents"][0]["triage_flags"])
        self.assertGreater(result["documents"][1]["markdown_headings"], 0)
        self.assertEqual(result["documents"][1]["list_lines"], 2)
        self.assertIn("not a quality score", " ".join(result["limitations"]))


if __name__ == "__main__":
    unittest.main()
