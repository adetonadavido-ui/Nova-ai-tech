import argparse
import unittest
from pathlib import Path
from training_orchestrator import build_plan

class OrchestratorPlanTests(unittest.TestCase):
    def args(self, **overrides):
        values = dict(
            output_dir=Path("tmp-run"), corpus=Path("training/corpus"),
            manifest=Path("training/corpus/corpus_manifest.json"),
            vocab_size=12000, bpe_vocab_size=2000, tokenizer="bpe",
            seed=42, validation_fraction=0.1, pretrain=False,
            pretrain_steps=40, base_checkpoint=None, train=None,
            validation=None, test=None, review=None, sft_steps=100,
            device="cpu", eval_device="cpu")
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_audit_and_comparison_are_always_first(self):
        plan = build_plan(self.args())
        self.assertEqual([x[0] for x in plan],
                         ["environment_preflight", "corpus_audit", "corpus_text_cleaning_audit", "dialogue_corpus_audit", "tokenizer_comparison", "checkpoint_registry_verify", "model_lineage_index", "model_version_comparison", "run_dashboard"])

    def test_full_pipeline_order(self):
        plan = build_plan(self.args(
            pretrain=True, train=Path("train.jsonl"),
            validation=Path("validation.jsonl"), test=Path("test.jsonl")))
        self.assertEqual([x[0] for x in plan], [
            "environment_preflight", "corpus_audit", "corpus_text_cleaning_audit", "dialogue_corpus_audit", "tokenizer_comparison", "scratch_pretraining",
            "scratch_checkpoint_compatibility", "training_regression_monitor", "sft_dataset_validation", "instruction_finetuning",
            "final_checkpoint_compatibility", "independent_heldout_evaluation",
            "evaluation_category_scorecard", "model_quality_intelligence", "evaluation_error_analysis", "learning_intelligence_plan", "research_cycle_proposal", "scratch_checkpoint_register",
            "final_checkpoint_register", "checkpoint_registry_verify",
            "model_lineage_index", "model_version_comparison", "run_dashboard"])

    def test_standalone_test_evaluation_is_included(self):
        plan = build_plan(self.args(base_checkpoint=Path("best.pt"), test=Path("test.jsonl")))
        names = [name for name, _ in plan]
        self.assertEqual(names[5], "base_checkpoint_compatibility")
        self.assertEqual(names[6], "independent_heldout_evaluation")
        self.assertEqual(names[7], "evaluation_category_scorecard")
        self.assertEqual(names[8], "model_quality_intelligence")
        self.assertEqual(names[9], "evaluation_error_analysis")
        self.assertEqual(names[10], "learning_intelligence_plan")
        self.assertEqual(names[11], "research_cycle_proposal")
        self.assertEqual(names[12], "base_checkpoint_register")
        self.assertEqual(names[13], "checkpoint_registry_verify")
        self.assertEqual(plan[-3][0], "model_lineage_index")
        self.assertEqual(plan[-2][0], "model_version_comparison")
        self.assertEqual(plan[-1][0], "run_dashboard")


    def test_category_scorecard_follows_heldout_evaluation(self):
        plan = build_plan(self.args(base_checkpoint=Path("best.pt"), test=Path("test.jsonl")))
        names = [name for name, _ in plan]
        self.assertLess(names.index("base_checkpoint_compatibility"),
                        names.index("independent_heldout_evaluation"))
        self.assertLess(names.index("independent_heldout_evaluation"),
                        names.index("evaluation_category_scorecard"))
        self.assertLess(names.index("evaluation_category_scorecard"),
                        names.index("model_quality_intelligence"))
        self.assertLess(names.index("model_quality_intelligence"),
                        names.index("evaluation_error_analysis"))
        self.assertLess(names.index("evaluation_error_analysis"),
                        names.index("learning_intelligence_plan"))
        self.assertLess(names.index("learning_intelligence_plan"),
                        names.index("research_cycle_proposal"))
        self.assertLess(names.index("research_cycle_proposal"),
                        names.index("base_checkpoint_register"))
        quality = dict(plan)["model_quality_intelligence"]
        self.assertTrue(any(part.endswith("model_quality_intelligence.py") for part in quality))
        self.assertTrue(any(part.endswith("model-quality-intelligence.json") for part in quality))
        scorecard = dict(plan)["evaluation_category_scorecard"]
        self.assertTrue(any(part.endswith("evaluation_suite.py") for part in scorecard))
        self.assertTrue(any(part.endswith("evaluation-scorecard.json") for part in scorecard))
        learning = dict(plan)["learning_intelligence_plan"]
        self.assertTrue(any(part.endswith("learning_intelligence.py") for part in learning))
        self.assertTrue(any(part.endswith("skill_taxonomy.json") for part in learning))
        proposal = dict(plan)["research_cycle_proposal"]
        self.assertTrue(any(part.endswith("research_cycle_planner.py") for part in proposal))
        self.assertTrue(any(part.endswith("research-cycle-proposal.json") for part in proposal))

    def test_existing_checkpoint_evaluation_requires_torch_preflight(self):
        plan = build_plan(self.args(
            base_checkpoint=Path("best.pt"), test=Path("test.jsonl")))
        preflight = dict(plan)["environment_preflight"]
        self.assertIn("--needs-torch", preflight)

    def test_pretraining_registers_checkpoint_before_registry_verification(self):
        plan = build_plan(self.args(pretrain=True))
        names = [name for name, _ in plan]
        self.assertIn("scratch_checkpoint_compatibility", names)
        self.assertIn("training_regression_monitor", names)
        self.assertLess(names.index("scratch_checkpoint_compatibility"),
                        names.index("training_regression_monitor"))
        self.assertLess(names.index("training_regression_monitor"),
                        names.index("scratch_checkpoint_register"))
        monitor = dict(plan)["training_regression_monitor"]
        self.assertTrue(any(part.endswith("regression_monitor.py") for part in monitor))
        self.assertTrue(any(part.endswith("training-regression-report.json") for part in monitor))
        self.assertLess(names.index("scratch_checkpoint_register"),
                        names.index("checkpoint_registry_verify"))
        validate = dict(plan)["scratch_checkpoint_compatibility"]
        self.assertTrue(any(part.endswith("validate_checkpoint.py") for part in validate))
        register = dict(plan)["scratch_checkpoint_register"]
        self.assertIn("register", register)
        self.assertTrue(any(part.endswith("best.pt") for part in register))

    def test_sft_pipeline_registers_both_base_and_final_checkpoints(self):
        plan = build_plan(self.args(
            pretrain=True, train=Path("train.jsonl"),
            validation=Path("validation.jsonl"), test=Path("test.jsonl")))
        names = [name for name, _ in plan]
        self.assertIn("scratch_checkpoint_register", names)
        self.assertIn("final_checkpoint_register", names)
        self.assertLess(names.index("final_checkpoint_register"),
                        names.index("checkpoint_registry_verify"))

    def test_external_base_checkpoint_is_registered_when_used_directly(self):
        plan = build_plan(self.args(base_checkpoint=Path("existing/best.pt")))
        names = [name for name, _ in plan]
        self.assertIn("base_checkpoint_register", names)
        self.assertLess(names.index("base_checkpoint_register"),
                        names.index("checkpoint_registry_verify"))

    def test_sft_pipeline_validates_final_checkpoint_before_registration(self):
        plan = build_plan(self.args(
            pretrain=True, train=Path("train.jsonl"),
            validation=Path("validation.jsonl"), test=Path("test.jsonl")))
        names = [name for name, _ in plan]
        self.assertLess(names.index("scratch_checkpoint_compatibility"),
                        names.index("sft_dataset_validation"))
        self.assertLess(names.index("final_checkpoint_compatibility"),
                        names.index("independent_heldout_evaluation"))
        self.assertLess(names.index("final_checkpoint_compatibility"),
                        names.index("final_checkpoint_register"))
        self.assertLess(names.index("final_checkpoint_register"),
                        names.index("checkpoint_registry_verify"))

    def test_existing_base_checkpoint_is_validated_before_registration(self):
        plan = build_plan(self.args(base_checkpoint=Path("existing/best.pt")))
        names = [name for name, _ in plan]
        self.assertLess(names.index("base_checkpoint_compatibility"),
                        names.index("base_checkpoint_register"))

    def test_partial_sft_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            build_plan(self.args(train=Path("train.jsonl")))


    def test_test_only_input_is_evaluation_not_partial_sft(self):
        plan = build_plan(self.args(
            base_checkpoint=Path("best.pt"), test=Path("test.jsonl")))
        names = [name for name, _ in plan]
        self.assertIn("independent_heldout_evaluation", names)
        self.assertNotIn("sft_dataset_validation", names)
        self.assertNotIn("instruction_finetuning", names)

    def test_validation_without_train_is_rejected_as_partial_sft(self):
        with self.assertRaisesRegex(ValueError, "SFT requires all three files"):
            build_plan(self.args(validation=Path("validation.jsonl"), test=Path("test.jsonl")))

    def test_sft_requires_a_checkpoint(self):
        with self.assertRaises(ValueError):
            build_plan(self.args(train=Path("train.jsonl"),
                validation=Path("validation.jsonl"), test=Path("test.jsonl")))

    def test_human_review_adds_release_gate_and_serving_package(self):
        plan = build_plan(self.args(pretrain=True, test=Path("test.jsonl"), review=Path("review.json")))
        names = [name for name, _ in plan]
        self.assertLess(names.index("research_demo_release_gate"), names.index("serving_package_prepare"))
        package_cmd = dict(plan)["serving_package_prepare"]
        self.assertIn("--release-gate", package_cmd)
        self.assertIn("serving-package", package_cmd[-1])

    def test_review_requires_evaluation(self):
        with self.assertRaises(ValueError):
            build_plan(self.args(review=Path("review.json")))

if __name__ == "__main__":
    unittest.main()
