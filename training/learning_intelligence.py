"""Combine reviewed evaluation signals and dataset coverage into a NOVA learning plan.

This is a planning aid. It never creates/approves training data or claims model
mastery from sparse keyword metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

LEVELS = ("introductory", "intermediate", "advanced")


def load_json(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def validate_hash(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"Invalid {label} SHA-256")
    return value


def build_learning_plan(error_analysis: dict, dataset_manifest: dict | None = None,
                        taxonomy: dict | None = None, minimum_examples_per_level: int = 1) -> dict:
    if minimum_examples_per_level < 0:
        raise ValueError("minimum_examples_per_level cannot be negative")
    if not isinstance(error_analysis, dict) or error_analysis.get("schema") != "nova-error-analysis-and-curriculum-v1":
        raise ValueError("Unsupported error-analysis schema")
    checkpoint_hash = validate_hash(error_analysis.get("checkpoint_sha256"), "checkpoint")
    test_hash = validate_hash(error_analysis.get("test_sha256"), "test")
    priorities = error_analysis.get("curriculum_priorities")
    queue = error_analysis.get("human_review_queue")
    if not isinstance(priorities, list) or not isinstance(queue, list):
        raise ValueError("Error analysis is missing curriculum priorities or review queue")
    error_counts = Counter()
    error_levels = {}
    for item in priorities:
        if not isinstance(item, dict) or not isinstance(item.get("skill"), str):
            raise ValueError("Invalid skill priority row")
        skill = item["skill"].strip().lower()
        if not skill or skill in error_counts:
            raise ValueError("Skill priority names must be unique and non-empty")
        count = item.get("issue_count")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"Invalid issue_count for {skill}")
        error_counts[skill] = count
    for row in queue:
        if not isinstance(row, dict):
            raise ValueError("Invalid human review queue row")
        level = row.get("difficulty", "unclassified")
        tags = row.get("skill_tags")
        if level not in (*LEVELS, "unclassified") or not isinstance(tags, list):
            raise ValueError("Invalid difficulty or skill tags in review queue")
        for tag in tags:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError("Invalid skill tag in review queue")
            error_levels.setdefault(tag.strip().lower(), Counter())[level] += 1

    coverage = {}
    if dataset_manifest is not None:
        if dataset_manifest.get("schema_version") not in {"2.0", "2.1"}:
            raise ValueError("Unsupported dataset manifest schema")
        if dataset_manifest.get("human_review_still_required") is not True:
            raise ValueError("Dataset manifest must preserve human-review requirement")
        raw = dataset_manifest.get("training_skill_difficulty_coverage", {})
        if not isinstance(raw, dict):
            raise ValueError("Invalid training_skill_difficulty_coverage")
        for skill, levels in raw.items():
            if not isinstance(skill, str) or not isinstance(levels, dict):
                raise ValueError("Invalid per-skill coverage row")
            coverage[skill.lower()] = {}
            for level in LEVELS:
                count = levels.get(level, 0)
                if not isinstance(count, int) or count < 0:
                    raise ValueError(f"Invalid coverage count for {skill}/{level}")
                coverage[skill.lower()][level] = count

    taxonomy_skills = {}
    if taxonomy is not None:
        if taxonomy.get("schema") != "nova-skill-taxonomy-v1" or not isinstance(taxonomy.get("skills"), list):
            raise ValueError("Unsupported skill taxonomy")
        for row in taxonomy["skills"]:
            if not isinstance(row, dict) or not isinstance(row.get("skill"), str):
                raise ValueError("Invalid taxonomy skill")
            skill = row["skill"].strip().lower()
            if not skill or skill in taxonomy_skills:
                raise ValueError("Taxonomy skills must be unique and non-empty")
            category = row.get("category")
            if not isinstance(category, str) or not category.strip():
                raise ValueError(f"Missing category for {skill}")
            taxonomy_skills[skill] = category.strip().lower()

    all_skills = sorted(set(error_counts) | set(coverage) | set(taxonomy_skills))
    skill_plan = []
    for skill in all_skills:
        counts = coverage.get(skill, {level: 0 for level in LEVELS})
        gaps = [level for level in LEVELS if counts[level] < minimum_examples_per_level]
        errors = error_counts.get(skill, 0)
        flagged = sum(error_levels.get(skill, {}).values())
        if errors:
            reason = "Evaluation triage recorded issue signals; human review must confirm genuine failures."
        elif skill not in coverage:
            reason = "No training coverage was recorded; this is not evidence that the model lacks the skill."
        elif gaps:
            reason = "Training examples are below the configured planning threshold for one or more levels."
        else:
            reason = "No priority signal from current counts; this is not evidence of mastery."
        skill_plan.append({
            "skill": skill,
            "category": taxonomy_skills.get(skill, "unmapped"),
            "evaluation_issue_count": errors,
            "flagged_evaluation_examples": flagged,
            "training_examples_by_level": counts,
            "coverage_gaps": gaps,
            "priority": "review_first" if errors else "coverage_gap" if gaps else "monitor",
            "reason": reason,
            "approval_status": "human_review_required",
        })
    skill_plan.sort(key=lambda row: (
        0 if row["priority"] == "review_first" else 1 if row["priority"] == "coverage_gap" else 2,
        -row["evaluation_issue_count"], -len(row["coverage_gaps"]), row["skill"]))
    payload = {
        "schema": "nova-learning-intelligence-plan-v1",
        "source_checkpoint_sha256": checkpoint_hash,
        "source_test_sha256": test_hash,
        "dataset_manifest_sha256": (
            hashlib.sha256(json.dumps(dataset_manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if dataset_manifest is not None else None
        ),
        "minimum_examples_per_level": minimum_examples_per_level,
        "skill_count": len(skill_plan),
        "skill_plan": skill_plan,
        "recommended_sequence": [
            {"step": 1, "action": "Human-review flagged evaluation cases and verify references/rubrics."},
            {"step": 2, "action": "Address confirmed high-priority skills with separately authored, rights-cleared examples."},
            {"step": 3, "action": "Fill missing difficulty coverage without copying held-out test material."},
            {"step": 4, "action": "Re-run independent held-out evaluation and compare the same test-set hash."},
        ],
        "limitations": [
            "Keyword, phrase, exact-match, and sparse issue counts are triage signals, not semantic capability measurements.",
            "Missing dataset coverage is not proof of a model weakness; zero recorded errors is not proof of mastery.",
            "Training coverage counts are counts of examples, not quality, diversity, or effective learning.",
            "This plan does not create, approve, export, or train on any examples.",
        ],
        "training_data_created": False,
        "human_review_required": True,
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a combined NOVA learning-intelligence plan.")
    parser.add_argument("--error-analysis", required=True, type=Path)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--taxonomy", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-examples-per-level", type=int, default=1)
    args = parser.parse_args()
    if args.minimum_examples_per_level < 0:
        parser.error("--minimum-examples-per-level cannot be negative")
    try:
        error = load_json(args.error_analysis)
        dataset = load_json(args.dataset_manifest) if args.dataset_manifest else None
        taxonomy_data = load_json(args.taxonomy) if args.taxonomy else None
        result = build_learning_plan(error, dataset, taxonomy_data, args.minimum_examples_per_level)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "learning_plan_created",
        "skills": result["skill_count"],
        "training_data_created": False,
        "human_review_required": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
