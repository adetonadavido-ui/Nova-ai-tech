import unittest

from corpus_text_cleaner import clean_corpus_text, audit_corpus_text


class CorpusTextCleanerTests(unittest.TestCase):
    def test_removes_only_explicit_admin_lines(self):
        source = (
            "**Domain:** Computer science\n"
            "**Dataset ID:** dialogue-computing-03-v1\n"
            "**Review status:** Pending independent human review\n"
            "\n## Core explanation\n"
            "A function is a reusable block of code.\n"
        )
        result = clean_corpus_text(source)
        self.assertNotIn("Dataset ID", result.text)
        self.assertNotIn("Pending independent human review", result.text)
        self.assertIn("## Core explanation", result.text)
        self.assertIn("A function is a reusable block of code.", result.text)
        self.assertEqual(len(result.removed_lines), 3)

    def test_preserves_prose_that_mentions_domain_or_review(self):
        source = "The domain of a function is its permitted input.\nA review of the evidence is useful."
        self.assertEqual(clean_corpus_text(source).text, source)

    def test_removes_yaml_frontmatter_only_at_document_start(self):
        source = "---\ntitle: Example\ndataset_id: x\n---\n\n# Lesson\nBody."
        result = clean_corpus_text(source)
        self.assertIn("# Lesson", result.text)
        self.assertNotIn("title: Example", result.text)

    def test_malformed_frontmatter_is_preserved(self):
        source = "---\ntitle: Example\n\n# Body"
        result = clean_corpus_text(source)
        self.assertEqual(result.text, source)
        self.assertEqual(result.removed_lines, ())

    def test_audit_reports_removed_metadata(self):
        report = audit_corpus_text("**Dataset ID:** x\n\nUseful content here.")
        self.assertEqual(report["removed_line_count"], 1)
        self.assertTrue(report["has_training_content"])


if __name__ == "__main__":
    unittest.main()
