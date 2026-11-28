import json
import unittest
from pathlib import Path

from audit_corpus import load_documents


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "training" / "corpus"
MANIFEST = CORPUS / "corpus_manifest.json"


class CorpusManifestIntegrityTests(unittest.TestCase):
    def test_manifest_count_paths_and_provenance_match_current_corpus(self):
        records, manifest = load_documents(MANIFEST, CORPUS)
        self.assertEqual(manifest["document_count"], len(records))
        self.assertGreaterEqual(len(records), 21)
        paths = {record["path"] for record in records}
        self.assertEqual(len(paths), len(records))
        self.assertTrue(all(record["sha256"] for record in records))

    def test_structured_dialogue_documents_are_registered(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected = {
            "texts/dialogue-computing-v1.md",
            "texts/dialogue-mathematics-v1.md",
            "texts/dialogue-science-v1.md",
            "texts/dialogue-reasoning-v1.md",
        }
        registered = {item["path"] for item in manifest["documents"]}
        self.assertTrue(expected.issubset(registered))
        for relative in expected:
            text = (CORPUS / relative).read_text(encoding="utf-8")
            self.assertIn("<|user|>", text)
            self.assertIn("<|assistant|>", text)


if __name__ == "__main__":
    unittest.main()
