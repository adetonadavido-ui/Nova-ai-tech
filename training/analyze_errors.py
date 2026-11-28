"""Turn NOVA evaluation failures into a human-review queue and curriculum plan.

This tool never edits datasets or creates training examples. Reviewers must
diagnose errors and author separate, provenance-tracked examples themselves.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def analyze_report(report: dict) -> dict:
    if not isinstance(report, dict) or not isinstance(report.get("predictions"), list):
        raise ValueError("Evaluation report must contain a predictions list.")
    checkpoint_hash = report.get("checkpoint_sha256")
    test_hash = report.get("test_sha256")
    for name, value in (("checkpoint_sha256", checkpoint_hash), ("test_sha256", test_hash)):
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Evaluation report has invalid {name}.")
    seen = set()
    queue = []
    category_stats = defaultdict(lambda: Counter())
    skill_stats = defaultdict(Counter)
    for row in report["predictions"]:
        if not isinstance(row, dict):
            raise ValueError("Every prediction must be an object.")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip() or item_id in seen:
            raise ValueError("Prediction IDs must be unique non-empty strings.")
        seen.add(item_id)
        category = row.get("category")
        prediction = row.get("prediction")
        reference = row.get("reference_answer", "")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Missing category for {item_id}.")
        if not isinstance(prediction, str) or not isinstance(reference, str):
            raise ValueError(f"Prediction/reference must be strings for {item_id}.")
        expected = row.get("expected_contains", [])
        found = row.get("expected_contains_found", [])
        if not isinstance(expected, list) or any(not isinstance(v, str) for v in expected):
            raise ValueError(f"Invalid expected_contains for {item_id}.")
        if not isinstance(found, list) or any(not isinstance(v, str) for v in found):
            raise ValueError(f"Invalid expected_contains_found for {item_id}.")
        rubric = row.get("reasoning_rubric")
        if rubric is not None and not isinstance(rubric, dict):
            raise ValueError(f"Invalid reasoning_rubric for {item_id}.")
        normalized = prediction.casefold()
        issues = []
        if not prediction.strip():
            issues.append("empty_response")
        if not bool(row.get("exact_match")):
            issues.append("reference_mismatch")
        missing_terms = [term for term in expected if term.casefold() not in normalized]
        if missing_terms:
            issues.append("missing_expected_terms")
        missing_steps = []
        missing_final = []
        if rubric:
            steps = rubric.get("required_steps", [])
            finals = rubric.get("final_answer_contains", [])
            if not isinstance(steps, list) or any(not isinstance(v, str) for v in steps):
                raise ValueError(f"Invalid required_steps for {item_id}.")
            if not isinstance(finals, list) or any(not isinstance(v, str) for v in finals):
                raise ValueError(f"Invalid final_answer_contains for {item_id}.")
            missing_steps = [v for v in steps if v.casefold() not in normalized]
            missing_final = [v for v in finals if v.casefold() not in normalized]
            if missing_steps:
                issues.append("missing_reasoning_steps")
            if missing_final:
                issues.append("missing_final_answer")
        difficulty = row.get("difficulty", "unclassified")
        if difficulty not in {"introductory", "intermediate", "advanced", "unclassified"}:
            raise ValueError(f"Invalid difficulty for {item_id}.")
        cat = category.strip().lower()
        category_stats[cat]["examples"] += 1
        category_stats[cat]["nonempty"] += int(bool(prediction.strip()))
        category_stats[cat]["flagged"] += int(bool(issues))
        category_stats[cat]["issue_count"] += len(issues)
        tags = row.get("skill_tags", [])
        if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag.strip() for tag in tags):
            raise ValueError(f"skill_tags must be a list of non-empty strings for {item_id}.")
        if not tags:
            tags = [cat]
        for tag in tags:
            skill_stats[tag.strip().lower()]["examples"] += 1
            skill_stats[tag.strip().lower()]["flagged"] += int(bool(issues))
            skill_stats[tag.strip().lower()]["issue_count"] += len(issues)
        if issues:
            queue.append({
                "id": item_id,
                "category": cat,
                "skill_tags": tags,
                "difficulty": difficulty,
                "issues": issues,
                "missing_expected_terms": missing_terms,
                "missing_reasoning_steps": missing_steps,
                "missing_final_answer_phrases": missing_final,
                "prediction": prediction,
                "reference_answer": reference,
                "human_review_status": "pending",
                "reviewer_notes": "",
                "recommended_action": "Inspect the prompt and response; verify the reference; author a separate reviewed training example only if the failure is genuine.",
            })
    if not seen:
        raise ValueError("Evaluation report has no predictions.")
    priority = sorted(
        ({"skill": skill, **dict(counts)} for skill, counts in skill_stats.items()),
        key=lambda item: (-item["issue_count"], -item["flagged"], item["skill"]),
    )
    return {
        "schema": "nova-error-analysis-and-curriculum-v1",
        "checkpoint_sha256": checkpoint_hash,
        "test_sha256": test_hash,
        "total_examples": len(seen),
        "flagged_examples": len(queue),
        "human_review_queue": queue,
        "category_summary": {
            category: {
                **dict(counts),
                "flagged_rate": counts["flagged"] / counts["examples"],
                "nonempty_rate": counts["nonempty"] / counts["examples"],
            }
            for category, counts in sorted(category_stats.items())
        },
        "curriculum_priorities": priority,
        "curriculum_guidance": [
            "Prioritise skills with the highest number of independently reviewed failures, not phrase-matching alone.",
            "Check whether the reference answer and rubric are correct before treating a prediction as a model failure.",
            "Create new original training examples in a separate train split; never copy held-out test prompts or answers into training.",
            "Keep reviewer, source, licence, consent, difficulty, and skill tags with every newly authored example.",
            "This report is a triage aid, not an automatic training-data generator or proof of model capability.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze NOVA evaluation errors and prioritize curriculum review.")
    parser.add_argument("--evaluation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = analyze_report(json.loads(args.evaluation_report.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "analysis_created",
        "total_examples": result["total_examples"],
        "flagged_examples": result["flagged_examples"],
        "curriculum_priorities": result["curriculum_priorities"],
        "automatic_training_data_generation": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
