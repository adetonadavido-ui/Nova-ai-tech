"""Longitudinal NOVA model-quality diagnostics across evaluation reports.

Only aggregates comparable reports from the identical held-out test hash.
It detects measurable metric changes and response-shape warning signals; it
does not establish semantic correctness or select/activate checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from evaluation_suite import build_scorecard


def _valid_hash(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _load_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("predictions"), list):
        raise ValueError(f"{path}: missing predictions")
    if not _valid_hash(report.get("test_sha256")) or not _valid_hash(report.get("checkpoint_sha256")):
        raise ValueError(f"{path}: invalid test/checkpoint SHA-256")
    ids = set()
    for row in report["predictions"]:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: prediction rows must be objects")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip() or item_id in ids:
            raise ValueError(f"{path}: invalid or duplicate prediction ID")
        ids.add(item_id)
        if not isinstance(row.get("prediction"), str):
            raise ValueError(f"{path}: prediction must be text")
    if not ids:
        raise ValueError(f"{path}: empty evaluation report")
    return report


def build_quality_report(root: Path, min_examples_per_category: int = 1) -> dict:
    root = Path(root).resolve()
    candidates = sorted(root.rglob("evaluation.json"))
    reports = []
    seen_checkpoints = {}
    for path in candidates:
        report = _load_report(path)
        digest = report["checkpoint_sha256"]
        if digest in seen_checkpoints:
            continue
        seen_checkpoints[digest] = str(path.relative_to(root))
        card = build_scorecard(report, min_examples_per_category=min_examples_per_category)
        predictions = report["predictions"]
        repeated = {}
        for row in predictions:
            output = " ".join(row["prediction"].casefold().split())
            if output:
                repeated[output] = repeated.get(output, 0) + 1
        repeated_instances = sum(count for count in repeated.values() if count > 1)
        reports.append({
            "path": str(path.relative_to(root)),
            "checkpoint_sha256": digest,
            "test_sha256": report["test_sha256"],
            "examples": len(predictions),
            "nonempty_rate": card["response_shape"]["nonempty_responses"] / len(predictions),
            "exact_match_rate": sum(bool(row.get("exact_match")) for row in predictions) / len(predictions),
            "keyword_hit_rate": card["categories"] and (
                sum(len(row.get("expected_contains_found", [])) for row in predictions) /
                sum(len(row.get("expected_contains", [])) for row in predictions)
                if sum(len(row.get("expected_contains", [])) for row in predictions) else None),
            "empty_responses": card["response_shape"]["empty_responses"],
            "repeated_response_instances": repeated_instances,
            "missing_categories": card["missing_or_underrepresented_categories"],
            "category_metrics": card["categories"],
        })
    by_test = {}
    for item in reports:
        by_test.setdefault(item["test_sha256"], []).append(item)
    groups = []
    for test_hash, items in sorted(by_test.items()):
        ordered = sorted(items, key=lambda item: item["path"])
        history = []
        previous = None
        for current in ordered:
            deltas = {}
            warnings = []
            if previous:
                for metric in ("nonempty_rate", "exact_match_rate", "keyword_hit_rate"):
                    left, right = previous.get(metric), current.get(metric)
                    deltas[metric] = right - left if left is not None and right is not None else None
                if deltas["nonempty_rate"] is not None and deltas["nonempty_rate"] < 0:
                    warnings.append("nonempty_response_rate_decreased")
                if deltas["exact_match_rate"] is not None and deltas["exact_match_rate"] < 0:
                    warnings.append("exact_match_rate_decreased")
                if deltas["keyword_hit_rate"] is not None and deltas["keyword_hit_rate"] < 0:
                    warnings.append("keyword_hit_rate_decreased")
            else:
                deltas = {key: None for key in ("nonempty_rate", "exact_match_rate", "keyword_hit_rate")}
            history.append({
                "path": current["path"], "checkpoint_sha256": current["checkpoint_sha256"],
                "metrics": {key: current[key] for key in ("nonempty_rate", "exact_match_rate", "keyword_hit_rate")},
                "deltas_vs_previous_path": deltas, "warnings": warnings,
                "empty_responses": current["empty_responses"],
                "repeated_response_instances": current["repeated_response_instances"],
                "missing_categories": current["missing_categories"],
            })
            previous = current
        groups.append({"test_sha256": test_hash, "checkpoint_count": len(items), "history": history})
    return {
        "schema": "nova-model-quality-intelligence-v1",
        "evaluation_report_count": len(reports),
        "comparable_test_groups": groups,
        "status": "history_available" if reports else "no_evaluation_history",
        "selection_policy": "No automatic checkpoint ranking, selection, activation, or release approval.",
        "limitations": [
            "Reports are ordered by path, not by training time; paths should encode a meaningful chronology.",
            "Only identical test-file hashes are grouped; test set quality and representativeness still require review.",
            "Exact-match and keyword rates are weak diagnostics, not semantic grading.",
            "Metric regressions and response repetition are review signals, not proof of model failure.",
            "A single report provides a baseline, not evidence of improvement.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build longitudinal NOVA model-quality diagnostics.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-examples-per-category", type=int, default=1)
    args = parser.parse_args()
    try:
        result = build_quality_report(args.root, args.min_examples_per_category)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "evaluation_reports": result["evaluation_report_count"],
                      "test_groups": len(result["comparable_test_groups"]),
                      "automatic_selection": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
