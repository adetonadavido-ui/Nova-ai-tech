import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from orchestrate_nova import build_plan, run_plan

class OrchestratorTests(unittest.TestCase):
    def options(self, **overrides):
        values = dict(
            run_dir="training/runs/orchestrator-test",
            corpus="training/corpus",
            manifest="training/corpus/corpus_manifest.json",
            tokenizer="bpe", vocab_size=2000, device="cpu",
            context=64, width=32, layers=1, heads=2, batch_size=2,
            steps=40, eval_interval=10, sft_steps=100, seed=42,
            validation_fraction=0.10, with_sft=True,
            sft_train="data/sft/train.jsonl",
            sft_validation="data/sft/validation.jsonl",
            sft_test="data/sft/test.jsonl",
            with_evaluation=True, review=None,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_full_plan_orders_all_required_stages(self):
        plan = build_plan(self.options())
        names = [stage["name"] for stage in plan]
        self.assertEqual(names, [
            "corpus_audit", "tokenizer_comparison", "scratch_pretraining",
            "sft_dataset_validation", "instruction_finetuning",
            "independent_heldout_evaluation"
        ])

    def test_review_gate_is_last_and_optional(self):
        plan = build_plan(self.options(review="training/review.json"))
        self.assertEqual(plan[-1]["name"], "research_release_gate")

    def test_plan_only_does_not_execute_commands(self):
        plan = [{"name": "example", "required": True, "argv": ["not-a-real-command"]}]
        with tempfile.TemporaryDirectory() as directory:
            result = run_plan(plan, execute=False, run_dir=Path(directory))
            self.assertEqual(result["status"], "plan_ready")
            self.assertEqual(result["stages"][0]["status"], "planned")
            self.assertFalse((Path(directory) / "controller.log").exists())

if __name__ == "__main__":
    unittest.main()
