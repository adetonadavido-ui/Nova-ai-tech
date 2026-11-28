import json
import tempfile
import unittest
from pathlib import Path

from register_corpus_documents import load_and_validate


class CorpusRegistrationTests(unittest.TestCase):
    def test_registers_only_reviewed_documents_with_explicit_rights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            imported = corpus / "imported"
            imported.mkdir(parents=True)
            manifest_path = corpus / "corpus_manifest.json"
            manifest_path.write_text(json.dumps({"documents": [], "document_count": 0}), encoding="utf-8")
            doc = imported / "lesson.md"
            doc.write_text(" ".join(["Original educational content."] * 40), encoding="utf-8")
            meta = {
                "source": "Original NOVA educational material",
                "license": "Original project-created material",
                "license_url": "https://example.org/licence",
                "rights_basis": "Authored for this project",
                "domain": "science",
                "review_status": "approved",
                "consent": True,
            }
            doc.with_name(doc.name + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")
            updated, added = load_and_validate(imported, manifest_path)
            self.assertEqual(len(added), 1)
            self.assertEqual(updated["document_count"], 1)
            self.assertEqual(added[0]["path"], "imported/lesson.md")

    def test_rejects_missing_rights_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            imported = corpus / "imported"
            imported.mkdir(parents=True)
            manifest_path = corpus / "corpus_manifest.json"
            manifest_path.write_text(json.dumps({"documents": [], "document_count": 0}), encoding="utf-8")
            (imported / "lesson.md").write_text(" ".join(["Some text."] * 50), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing rights/review metadata"):
                load_and_validate(imported, manifest_path)

    def test_rejects_unreviewed_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            imported = corpus / "imported"
            imported.mkdir(parents=True)
            manifest_path = corpus / "corpus_manifest.json"
            manifest_path.write_text(json.dumps({"documents": [], "document_count": 0}), encoding="utf-8")
            doc = imported / "lesson.md"
            doc.write_text(" ".join(["Some educational text."] * 50), encoding="utf-8")
            meta = {"source": "source", "license": "CC BY 4.0", "license_url": "https://example.org/licence",
                    "rights_basis": "permission", "domain": "math", "review_status": "pending", "consent": True}
            doc.with_name(doc.name + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "approved human review"):
                load_and_validate(imported, manifest_path)


if __name__ == "__main__":
    unittest.main()
