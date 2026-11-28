import unittest
from scientific_verification import (safe_evaluate, verify_arithmetic_claim, convert_unit, verify_chemical_equation, build_scientific_verification, verify_ratio, verify_percentage)


class ScientificVerificationTests(unittest.TestCase):
    def test_safe_arithmetic(self):
        self.assertEqual(str(safe_evaluate("(12 * 5) / 3")), "20")

    def test_rejects_code_names_and_extreme_exponents(self):
        for expression in ("__import__('os').system('x')", "x + 1", "2 ** 99"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    safe_evaluate(expression)

    def test_division_by_zero(self):
        with self.assertRaises(ValueError):
            safe_evaluate("4 / 0")

    def test_claim_match_and_mismatch(self):
        self.assertEqual(verify_arithmetic_claim("12 * 5", "60")["status"], "verified")
        result = verify_arithmetic_claim("2 + 3", "6")
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["computed_result"], "5")

    def test_unit_conversion_and_dimension_guard(self):
        self.assertEqual(convert_unit("2", "km", "m")["value"], "2000")
        self.assertEqual(convert_unit("1", "kg", "m")["status"], "dimension_mismatch")
        self.assertEqual(convert_unit("1", "parsec", "m")["status"], "unsupported_unit")

    def test_balanced_and_unbalanced_equations(self):
        self.assertEqual(verify_chemical_equation("2H2 + O2 -> 2H2O")["status"], "balanced")
        self.assertEqual(verify_chemical_equation("H2 + O2 -> H2O")["status"], "unbalanced")

    def test_nested_formula(self):
        self.assertEqual(verify_chemical_equation("Ca(OH)2 + 2HCl -> CaCl2 + 2H2O")["status"], "balanced")

    def test_unsupported_formula_is_not_guessed(self):
        self.assertEqual(verify_chemical_equation("CuSO4.5H2O -> CuSO4 + H2O")["status"], "not_verifiable")


    def test_ratio_and_percentage_checks(self):
        self.assertEqual(verify_ratio("2", "3", "4", "6")["status"], "verified")
        self.assertEqual(verify_ratio("2", "3", "4", "5")["status"], "mismatch")
        self.assertEqual(verify_percentage("25", "200", "12.5")["status"], "verified")
        self.assertEqual(verify_percentage("1", "0", "10")["status"], "not_verifiable")

    def test_answer_scanner_checks_explicit_equalities(self):
        report = build_scientific_verification("calculate 2+3", "2 + 3 = 6\nThe answer is 5.")
        self.assertEqual(report["summary"]["arithmetic_mismatches"], 1)
        self.assertEqual(report["arithmetic_claims"][0]["status"], "mismatch")


if __name__ == "__main__":
    unittest.main()
