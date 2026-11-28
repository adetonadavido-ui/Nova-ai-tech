import json
import tempfile
import unittest
from pathlib import Path

from compare_tokenizers import load_corpus, run_benchmark, split_documents


class TokenizerBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        self.documents = []
        samples = [
            "Mathematics studies numbers, patterns, equations, and logical reasoning.\n",
            "Physics investigates energy, motion, forces, and measurable natural systems.\n",
            "Computing uses algorithms, data structures, software, and reliable systems.\n",
            "Biology examines living organisms, cells, ecosystems, and evolution.\n",
        ]
        for index, sample in enumerate(samples):
            path = self.corpus / f"doc-{index}.md"
            path.write_text(sample * 8, encoding="utf-8")
            self.documents.append({
                "path": path.name, "source": "original test fixture",
                "license": "project-authored test data", "consent": True,
            })
        self.manifest = self.corpus / "corpus_manifest.json"
        self.manifest.write_text(json.dumps({
            "document_count": len(self.documents), "documents": self.documents,
        }), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_corpus_checks_provenance_and_hashes(self):
        files, _ = load_corpus(self.manifest, self.corpus)
        self.assertEqual(len(files), 4)
        self.assertEqual(len(split_documents(files, 0.25, 7)[1]), 1)

    def test_rejects_missing_consent(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["documents"][0]["consent"] = False
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "consent=true"):
            load_corpus(self.manifest, self.corpus)

    def test_rejects_unsafe_path(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["documents"][0]["path"] = "../outside.md"
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            load_corpus(self.manifest, self.corpus)

    def test_rejects_duplicate_content(self):
        duplicate = self.corpus / "duplicate.md"
        duplicate.write_text((self.corpus / "doc-0.md").read_text())
        manifest = json.loads(self.manifest.read_text())
        manifest["documents"].append({
            "path": duplicate.name, "source": "fixture",
            "license": "project-authored", "consent": True,
        })
        manifest["document_count"] += 1
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Duplicate document content"):
            load_corpus(self.manifest, self.corpus)

    def test_benchmark_reports_matched_splits_and_metrics(self):
        report = run_benchmark(self.manifest, self.corpus, 300, 0.25, 42, 2)
        self.assertEqual(report["schema"], "nova-tokenizer-benchmark-v2")
        self.assertEqual(report["split"]["train_documents"], 3)
        self.assertEqual(report["split"]["validation_documents"], 1)
        files, _ = load_corpus(self.manifest, self.corpus)
        train_again, validation_again = split_documents(files, 0.25, 42)
        self.assertEqual(len(train_again), 3)
        self.assertEqual(len(validation_again), 1)
        for key in ("word_tokenizer", "byte_bpe_tokenizer"):
            self.assertGreater(report[key]["train"]["token_count_per_pass"], 0)
            self.assertGreater(report[key]["validation"]["tokens_per_second_median"], 0)
            self.assertEqual(len(report[key]["validation"]["timing_samples"]), 2)
            self.assertGreaterEqual(report[key]["validation"]["vocabulary_utilisation_estimate"], 0)
            self.assertLessEqual(report[key]["validation"]["vocabulary_utilisation_estimate"], 1)
        self.assertEqual(report["byte_bpe_tokenizer"]["validation"]["unknown_rate"], 0.0)

    def test_rejects_invalid_repeat_count(self):
        with self.assertRaisesRegex(ValueError, "repeats"):
            run_benchmark(self.manifest, self.corpus, 300, 0.25, 42, 0)

    def test_rejects_small_vocab_budget(self):
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            run_benchmark(self.manifest, self.corpus, 100, 0.25, 42, 1)


if __name__ == "__main__":
    unittest.main()
