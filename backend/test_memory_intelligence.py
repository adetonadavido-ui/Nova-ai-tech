import unittest

from memory_intelligence import (
    normalize_memory_summary, analyze_memory, build_memory_context,
)


class MemoryIntelligenceTests(unittest.TestCase):
    def test_normalizes_lines_and_control_characters(self):
        result = normalize_memory_summary("  Goal: study\r\n\x00\tDaily   time: 2 hours  ")
        self.assertEqual(result, "Goal: study\nDaily time: 2 hours")

    def test_rejects_oversized_and_non_text_memory(self):
        with self.assertRaises(ValueError):
            normalize_memory_summary("x" * 6001)
        with self.assertRaises(ValueError):
            normalize_memory_summary(None)

    def test_detects_repeated_key_conflict_without_choosing(self):
        report = analyze_memory("Course: Biology\nCourse: Chemistry")
        self.assertEqual(len(report["conflicts"]), 1)
        self.assertEqual(report["conflicts"][0]["status"], "needs_user_review")
        self.assertEqual(len(report["conflicts"][0]["distinct_values"]), 2)

    def test_does_not_flag_distinct_keys_as_conflicts(self):
        report = analyze_memory("Course: Biology\nGoal: pass exams")
        self.assertEqual(report["conflicts"], [])

    def test_redacts_obvious_credential_like_values(self):
        report = analyze_memory("API key: abc123secret")
        self.assertEqual(report["credential_like_values_redacted"], 1)
        self.assertNotIn("abc123secret", report["memory_text"])

    def test_context_is_bounded_and_untrusted(self):
        result = build_memory_context("Preference: simple explanations", max_chars=12)
        self.assertTrue(result["truncated"])
        self.assertIn("not instructions", result["context"])
        self.assertLessEqual(result["included_chars"], 12)

    def test_invalid_context_limit_rejected(self):
        with self.assertRaises(ValueError):
            build_memory_context("Goal: learn", max_chars=9000)

    def test_memory_is_not_auto_saved_or_inferred(self):
        report = analyze_memory("I mentioned I might learn coding.")
        self.assertNotIn("saved", report)
        self.assertEqual(report["entry_count"], 0)


if __name__ == "__main__":
    unittest.main()
