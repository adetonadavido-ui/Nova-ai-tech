import unittest

from research_cycle_planner import build_research_cycle


class ResearchCyclePlannerTests(unittest.TestCase):
    def learning_plan(self):
        return {
            "schema": "nova-learning-intelligence-plan-v1",
            "source_checkpoint_sha256": "a" * 64,
            "source_test_sha256": "b" * 64,
            "skill_plan": [
                {"skill": "algebra", "category": "mathematics",
                 "coverage_gaps": ["intermediate", "advanced"], "priority": "review_first"},
                {"skill": "physics", "category": "physics",
                 "coverage_gaps": ["introductory"], "priority": "coverage_gap"},
                {"skill": "biology", "category": "biology",
                 "coverage_gaps": [], "priority": "monitor"},
            ],
        }

    def test_creates_gated_proposals_for_gaps_and_flagged_skills(self):
        result = build_research_cycle(self.learning_plan())
        self.assertEqual(result["proposal_count"], 3)
        self.assertEqual(result["suggested_example_count"], 9)
        self.assertEqual(result["proposals"][0]["skill"], "algebra")
        self.assertTrue(all(row["approval"] is None for row in result["proposals"]))
        self.assertFalse(result["execution"]["training_started"])

    def test_monitor_only_skill_does_not_create_proposal(self):
        plan = self.learning_plan()
        plan["skill_plan"] = [plan["skill_plan"][2]]
        self.assertEqual(build_research_cycle(plan)["proposal_count"], 0)

    def test_repeatable_cycle_id(self):
        plan = self.learning_plan()
        self.assertEqual(build_research_cycle(plan)["cycle_id"],
                         build_research_cycle(plan)["cycle_id"])

    def test_rejects_bad_hash(self):
        plan = self.learning_plan()
        plan["source_checkpoint_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            build_research_cycle(plan)

    def test_rejects_invalid_gap_and_priority(self):
        plan = self.learning_plan()
        plan["skill_plan"][0]["coverage_gaps"] = ["expert"]
        with self.assertRaisesRegex(ValueError, "coverage gaps"):
            build_research_cycle(plan)

    def test_bounds_example_count(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 20"):
            build_research_cycle(self.learning_plan(), 100)

    def test_human_gates_remain_required(self):
        result = build_research_cycle(self.learning_plan())
        self.assertTrue(all(gate["status"] == "required" for gate in result["gates"]))
        self.assertFalse(result["execution"]["data_approved"])


if __name__ == "__main__":
    unittest.main()
