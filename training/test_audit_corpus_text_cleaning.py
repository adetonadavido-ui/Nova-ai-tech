import json
import tempfile
import unittest
from pathlib import Path

from audit_corpus_text_cleaning import run_audit
from corpus_review_gate import REQUIRED_CORPUS_REVIEW_CHECKS


class CorpusTextAuditTests(unittest.TestCase):
    def test_audits_all_manifest_docs_and_flags_admin_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = []
            for index in range(100):
                name = f"doc-{index:03d}.md"
                (root / name).write_text(
                    f"**Dataset ID:** item-{index}\n\n# Lesson {index}\nUseful content for learners.\n",
                    encoding="utf-8",
                )
                docs.append({
                    "path": name,
                    "source": "Original project material",
                    "license": "Project-created",
                    "consent": True,
                    "review_status": "independently_human_reviewed",
                    "human_reviewed": True,
                    "reviewer": "David",
                    "reviewed_at": "2026-11-29T09:19:56.570Z",
                    "review_notes": "Project owner attested that the six review criteria were checked.",
                    "review_checks": {key: True for key in REQUIRED_CORPUS_REVIEW_CHECKS},
                })
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"document_count": 100, "documents": docs}), encoding="utf-8")
            report = run_audit(manifest, root)
            self.assertEqual(report["document_count"], 100)
            self.assertEqual(report["documents_with_metadata_lines"], 100)
            self.assertEqual(report["removed_metadata_line_count"], 100)


if __name__ == "__main__":
    unittest.main()
