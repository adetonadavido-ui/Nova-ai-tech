"""Create a gated NOVA research-cycle proposal from learning intelligence.

This creates experiment briefs, not training examples. It never approves data,
launches compute, changes checkpoints, or starts training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest_json(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_research_cycle(learning_plan: dict, examples_per_gap: int = 3) -> dict:
    if not isinstance(learning_plan, dict) or learning_plan.get("schema") != "nova-learning-intelligence-plan-v1":
        raise ValueError("Unsupported learning-intelligence plan")
    if not isinstance(examples_per_gap, int) or isinstance(examples_per_gap, bool) or not 1 <= examples_per_gap <= 20:
        raise ValueError("examples_per_gap must be between 1 and 20")
    checkpoint = learning_plan.get("source_checkpoint_sha256")
    test = learning_plan.get("source_test_sha256")
    for name, value in (("checkpoint", checkpoint), ("test", test)):
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Invalid source {name} SHA-256")
    skills = learning_plan.get("skill_plan")
    if not isinstance(skills, list):
        raise ValueError("skill_plan must be a list")
    seen = set()
    proposals = []
    for row in skills:
        if not isinstance(row, dict):
            raise ValueError("Each skill plan row must be an object")
        skill = row.get("skill")
        category = row.get("category")
        gaps = row.get("coverage_gaps")
        priority = row.get("priority")
        if not isinstance(skill, str) or not skill.strip() or skill in seen:
            raise ValueError("Skill names must be unique non-empty strings")
        seen.add(skill)
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Missing category for {skill}")
        if not isinstance(gaps, list) or any(level not in {"introductory", "intermediate", "advanced"} for level in gaps):
            raise ValueError(f"Invalid coverage gaps for {skill}")
        if priority not in {"review_first", "coverage_gap", "monitor"}:
            raise ValueError(f"Invalid priority for {skill}")
        levels = gaps or (["intermediate"] if priority == "review_first" else [])
        for level in levels:
            proposal_id = hashlib.sha256(f"{checkpoint}:{test}:{skill}:{level}".encode()).hexdigest()[:16]
            proposals.append({
                "proposal_id": proposal_id,
                "skill": skill,
                "category": category,
                "difficulty": level,
                "priority": priority,
                "suggested_new_examples": examples_per_gap,
                "authoring_brief": (
                    f"Create {examples_per_gap} original {level}-level examples for {skill} "
                    f"({category}); include worked reasoning, verified reference answers, "
                    "source/licence/consent declarations, and a human-review record."
                ),
                "heldout_protection": "Do not copy or paraphrase held-out prompts, references, or model outputs.",
                "status": "proposed_pending_human_approval",
                "approval": None,
            })
    proposals.sort(key=lambda p: (
        0 if p["priority"] == "review_first" else 1 if p["priority"] == "coverage_gap" else 2,
        p["skill"], p["difficulty"]))
    cycle = {
        "schema": "nova-research-cycle-proposal-v1",
        "cycle_id": digest_json({"checkpoint": checkpoint, "test": test, "learning_plan": digest_json(learning_plan)})[:20],
        "source_checkpoint_sha256": checkpoint,
        "source_test_sha256": test,
        "source_learning_plan_sha256": digest_json(learning_plan),
        "proposal_count": len(proposals),
        "suggested_example_count": sum(item["suggested_new_examples"] for item in proposals),
        "proposals": proposals,
        "gates": [
            {"name": "subject_matter_review", "status": "required", "phase": "before_training"},
            {"name": "rights_and_consent_review", "status": "required", "phase": "before_training"},
            {"name": "dataset_split_and_leakage_validation", "status": "required", "phase": "before_training"},
            {"name": "approved_dataset_manifest", "status": "required", "phase": "before_training"},
            {"name": "budget_and_compute_confirmation", "status": "required", "phase": "before_training"},
            {"name": "independent_heldout_evaluation", "status": "required", "phase": "after_training"},
        ],
        "execution": {
            "training_started": False,
            "compute_provisioned": False,
            "checkpoint_modified": False,
            "data_approved": False,
            "human_approval_required": True,
        },
        "limitations": [
            "This is a proposal generator, not an autonomous data author or trainer.",
            "Suggested example counts are planning defaults, not evidence-based optimal dataset sizes.",
            "Evaluation issue signals must be confirmed by a qualified human reviewer.",
            "No proposal may be treated as approved training data.",
        ],
    }
    return cycle


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a human-gated NOVA research-cycle proposal.")
    parser.add_argument("--learning-plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--examples-per-gap", type=int, default=3)
    args = parser.parse_args()
    try:
        plan = json.loads(args.learning_plan.read_text(encoding="utf-8"))
        result = build_research_cycle(plan, args.examples_per_gap)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "research_cycle_proposed",
        "cycle_id": result["cycle_id"],
        "proposals": result["proposal_count"],
        "suggested_examples": result["suggested_example_count"],
        "training_started": False,
        "human_approval_required": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
