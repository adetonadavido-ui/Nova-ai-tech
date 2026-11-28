"""Create a difficulty-aware NOVA curriculum review plan from error analysis.

Outputs a plan for humans. It never creates, approves, or moves training records.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

LEVELS = ("introductory", "intermediate", "advanced")
ALLOWED = set(LEVELS) | {"unclassified"}


def build_curriculum(analysis: dict, min_skill_examples: int = 2) -> dict:
    if not isinstance(analysis, dict) or analysis.get("schema") != "nova-error-analysis-and-curriculum-v1":
        raise ValueError("Unsupported error-analysis schema.")
    queue = analysis.get("human_review_queue")
    if not isinstance(queue, list):
        raise ValueError("human_review_queue must be a list.")
    skill_counts = defaultdict(Counter)
    category_counts = defaultdict(Counter)
    seen = set()
    reviewed_candidates = []
    for row in queue:
        if not isinstance(row, dict):
            raise ValueError("Every review-queue row must be an object.")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip() or item_id in seen:
            raise ValueError("Review-queue IDs must be unique non-empty strings.")
        seen.add(item_id)
        difficulty = row.get("difficulty", "unclassified")
        if difficulty not in ALLOWED:
            raise ValueError(f"Invalid difficulty for {item_id}.")
        category = row.get("category")
        tags = row.get("skill_tags")
        issues = row.get("issues")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Missing category for {item_id}.")
        if not isinstance(tags, list) or not tags or any(not isinstance(t, str) or not t.strip() for t in tags):
            raise ValueError(f"Invalid skill_tags for {item_id}.")
        if not isinstance(issues, list) or not issues or any(not isinstance(v, str) for v in issues):
            raise ValueError(f"Invalid issues for {item_id}.")
        category_counts[category.lower()][difficulty] += 1
        for tag in tags:
            skill_counts[tag.lower()][difficulty] += 1
        reviewed_candidates.append({
            "id": item_id,
            "category": category.lower(),
            "skill_tags": [tag.lower() for tag in tags],
            "difficulty": difficulty,
            "issue_types": sorted(set(issues)),
            "status": "pending_human_review",
        })
    priorities = []
    for skill, counts in skill_counts.items():
        total = sum(counts.values())
        if total < min_skill_examples:
            continue
        priorities.append({
            "skill": skill,
            "flagged_examples": total,
            "difficulty_distribution": {level: counts[level] for level in (*LEVELS, "unclassified")},
            "recommended_focus": next((level for level in LEVELS if counts[level]), "unclassified"),
            "reason": "Prioritized by flagged evaluation cases; reviewer confirmation is required.",
        })
    priorities.sort(key=lambda item: (-item["flagged_examples"], item["skill"]))
    progression = []
    for level in LEVELS:
        examples = sum(counts[level] for counts in skill_counts.values())
        progression.append({
            "difficulty": level,
            "flagged_skill_assignments": examples,
            "action": (
                "Review foundational explanations and prerequisite coverage."
                if level == "introductory" else
                "Review multi-step transfer problems and intermediate worked examples."
                if level == "intermediate" else
                "Review compound problems, edge cases, and explanation robustness."
            ),
        })
    return {
        "schema": "nova-difficulty-aware-curriculum-v1",
        "source_checkpoint_sha256": analysis.get("checkpoint_sha256"),
        "source_test_sha256": analysis.get("test_sha256"),
        "review_queue_items": len(reviewed_candidates),
        "skill_priorities": priorities,
        "difficulty_progression": progression,
        "category_difficulty_counts": {
            category: {level: counts[level] for level in (*LEVELS, "unclassified")}
            for category, counts in sorted(category_counts.items())
        },
        "review_items": reviewed_candidates,
        "training_data_policy": [
            "This is a review plan, not training data.",
            "Verify the question, reference answer, and evaluation rubric before calling an output a model failure.",
            "Author new original examples separately with source, licence, consent, reviewer, difficulty, and skill tags.",
            "Do not copy held-out test prompts, references, or generated answers into training.",
            "Keep train, validation, and test splits isolated and run the dataset validator before fine-tuning.",
            "Phrase matching and exact-match flags are weak signals; human subject-matter review decides whether a failure is genuine.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a difficulty-aware NOVA curriculum review plan.")
    parser.add_argument("--error-analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-skill-examples", type=int, default=2)
    args = parser.parse_args()
    if args.min_skill_examples < 1:
        parser.error("--min-skill-examples must be at least 1")
    try:
        plan = build_curriculum(json.loads(args.error_analysis.read_text(encoding="utf-8")),
                                args.min_skill_examples)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "curriculum_plan_created",
        "review_queue_items": plan["review_queue_items"],
        "prioritized_skills": len(plan["skill_priorities"]),
        "training_data_created": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
