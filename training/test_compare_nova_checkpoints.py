import unittest
from compare_nova_checkpoints import output_metrics

class CheckpointComparisonMetricsTests(unittest.TestCase):
    def test_flags_repeated_phrase_and_counts_expected_terms(self):
        metrics=output_metrics("the answer is force and mass; force and mass; force and mass",["force","mass","acceleration"])
        self.assertAlmostEqual(metrics["expected_term_coverage"],2/3,places=4)
        self.assertGreater(metrics["repeated_bigram_ratio"],0)
    def test_gibberish_does_not_get_keyword_credit(self):
        metrics=output_metrics("mant of mant of mant of mant of mant",["photosynthesis","light"])
        self.assertEqual(metrics["expected_term_coverage"],0)
if __name__=="__main__": unittest.main()
