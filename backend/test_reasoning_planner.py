import unittest

from reasoning_planner import build_reasoning_plan, audit_visible_result


class ReasoningPlannerTests(unittest.TestCase):
    def test_focused_request_gets_bounded_plan(self):
        plan = build_reasoning_plan("Explain gravity simply.")
        self.assertEqual(plan["schema"], "nova-reasoning-plan-v1.7")
        self.assertLessEqual(len(plan["steps"]), 8)
        self.assertIn("explanation", plan["task_types"])

    def test_complex_request_detects_multiple_task_types(self):
        plan = build_reasoning_plan("Research and compare current battery technologies, then calculate their costs.")
        self.assertEqual(plan["complexity"], "multi_step")
        self.assertIn("research", plan["task_types"])
        self.assertIn("comparison", plan["task_types"])
        self.assertIn("calculation", plan["task_types"])

    def test_plan_does_not_claim_execution(self):
        plan = build_reasoning_plan("Build and explain a calculator.")
        self.assertFalse(plan["execution_snapshot"]["step_completion_claimed"])
        self.assertTrue(all(step["status"] == "planned" for step in plan["steps"]))

    def test_empty_answer_fails_visible_check(self):
        plan = build_reasoning_plan("Explain photosynthesis")
        audit = audit_visible_result("Explain photosynthesis", "", plan)
        self.assertEqual(audit["failed_check_count"], 1)

    def test_calculation_visibility_is_only_structural(self):
        plan = build_reasoning_plan("Calculate 12 times 5")
        audit = audit_visible_result("Calculate 12 times 5", "The result is 60.", plan)
        check = next(row for row in audit["checks"] if row["check"] == "calculation_result_visibility")
        self.assertEqual(check["status"], "passed")
        self.assertTrue(any("not proof" in item for item in audit["limitations"]))

    def test_no_chain_of_thought_field(self):
        plan = build_reasoning_plan("Explain a concept")
        self.assertNotIn("chain_of_thought", plan)
        self.assertIn("user_visible_summary", plan)


if __name__ == "__main__":
    unittest.main()
