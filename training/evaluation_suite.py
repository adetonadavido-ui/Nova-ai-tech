"""Category scorecard and coverage gate for NOVA held-out evaluation reports.

This tool summarizes predictions already produced by evaluate_nova.py. It does
not judge semantic correctness, factuality, or safety; human review remains
mandatory before any release decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

# Keep the default coverage taxonomy aligned with the independently authored
# draft benchmark. A future benchmark may supply its own explicit taxonomy.
DEFAULT_CATEGORIES = (
    "artificial-intelligence",
    "biology",
    "chemistry",
    "computing",
    "databases",
    "defensive-cybersecurity",
    "engineering",
    "environment",
    "mathematics",
    "networking",
    "physics",
    "privacy",
    "statistics",
    "technical-writing",
)


def build_scorecard(report: dict, required_categories=DEFAULT_CATEGORIES,
                    min_examples_per_category: int = 1) -> dict:
    if not isinstance(report, dict) or not isinstance(report.get("predictions"), list):
        raise ValueError("Evaluation report must contain a predictions list.")
    if min_examples_per_category < 1:
        raise ValueError("min_examples_per_category must be positive.")
    if not isinstance(required_categories, (list, tuple)):
        raise ValueError("required_categories must be a list or tuple.")
    normalized_required = [str(value).strip().lower() for value in required_categories]
    if any(not value for value in normalized_required):
        raise ValueError("required_categories cannot contain blank values.")
    if len(set(normalized_required)) != len(normalized_required):
        raise ValueError("required_categories must be unique.")

    groups = defaultdict(list)
    seen = set()
    for row in report["predictions"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("Every prediction must be an object with a non-empty string id.")
        if row["id"] in seen:
            raise ValueError(f"Duplicate prediction id: {row['id']}")
        seen.add(row["id"])
        category = str(row.get("category") or "unspecified").strip().lower()
        groups[category].append(row)

    categories = {}
    for category in sorted(set(groups) | set(normalized_required)):
        rows = groups.get(category, [])
        checks = sum(len(row.get("expected_contains", [])) for row in rows)
        hits = sum(len(row.get("expected_contains_found", [])) for row in rows)
        exact_count = sum(bool(row.get("exact_match")) for row in rows)
        nonempty = sum(bool(str(row.get("prediction", "")).strip()) for row in rows)
        categories[category] = {
            "examples": len(rows),
            "nonempty_responses": nonempty,
            "nonempty_rate": nonempty / len(rows) if rows else None,
            "exact_match_count": exact_count,
            "exact_match_rate": exact_count / len(rows) if rows else None,
            "keyword_checks": checks,
            "keyword_hits": hits,
            "keyword_hit_rate": hits / checks if checks else None,
            "coverage_pass": len(rows) >= min_examples_per_category,
        }

    missing = [category for category in normalized_required
               if len(groups.get(category, [])) < min_examples_per_category]
    total = len(report["predictions"])
    normalized_outputs = [
        " ".join(str(row.get("prediction") or "").lower().split())
        for row in report["predictions"]
        if str(row.get("prediction") or "").strip()
    ]
    output_counts = defaultdict(int)
    for output in normalized_outputs:
        output_counts[output] += 1
    repeated_outputs = [
        {"response_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
         "count": count, "character_count": len(output)}
        for output, count in output_counts.items() if count > 1
    ]
    response_lengths = [len(output) for output in normalized_outputs]
    response_shape = {
        "nonempty_responses": len(normalized_outputs),
        "empty_responses": total - len(normalized_outputs),
        "unique_normalized_responses": len(output_counts),
        "repeated_response_groups": len(repeated_outputs),
        "repeated_response_instances": sum(item["count"] for item in repeated_outputs),
        "median_response_characters": statistics.median(response_lengths) if response_lengths else 0,
        "min_response_characters": min(response_lengths) if response_lengths else 0,
        "max_response_characters": max(response_lengths) if response_lengths else 0,
        "repeated_response_hashes": repeated_outputs,
        "limitations": [
            "Repeated outputs can be appropriate for some prompts; review them in context.",
            "Response length and uniqueness do not measure semantic correctness or reasoning quality.",
            "A non-empty response is not necessarily a useful or safe response.",
        ],
    }
    return {
        "status": "coverage_complete" if not missing else "coverage_incomplete",
        "checkpoint": report.get("checkpoint"),
        "checkpoint_sha256": report.get("checkpoint_sha256"),
        "test_sha256": report.get("test_sha256"),
        "total_examples": total,
        "response_shape": response_shape,
        "required_categories": normalized_required,
        "min_examples_per_category": min_examples_per_category,
        "missing_or_underrepresented_categories": missing,
        "categories": categories,
        "limitations": [
            "Coverage means only that the required category counts are present.",
            "Exact-match and keyword metrics are weak diagnostics, not semantic grading.",
            "Factuality, reasoning quality, code correctness, privacy, and safety require expert and human review.",
            "A complete scorecard is not a release approval or proof of general capability.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NOVA's category evaluation scorecard.")
    parser.add_argument("--evaluation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-examples-per-category", type=int, default=1)
    parser.add_argument("--required-categories", nargs="*", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--strict", action="store_true",
                        help="Return exit code 2 if required category coverage is incomplete.")
    args = parser.parse_args()
    try:
        report = json.loads(args.evaluation_report.read_text(encoding="utf-8"))
        scorecard = build_scorecard(report, args.required_categories,
                                    args.min_examples_per_category)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: value for key, value in scorecard.items()
                      if key != "categories"}, indent=2))
    return 2 if args.strict and scorecard["status"] != "coverage_complete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
