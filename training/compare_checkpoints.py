"""Compare two NOVA checkpoint evaluation reports on identical held-out cases.

This is a transparent diagnostic comparison, not semantic grading or automatic
checkpoint selection. Both reports must come from the exact same test file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def _rate(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def _validated_report(path: Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("predictions"), list):
        raise ValueError(f"{path}: report must contain predictions.")
    digest = report.get("test_sha256")
    checkpoint = report.get("checkpoint_sha256")
    for label, value in (("test_sha256", digest), ("checkpoint_sha256", checkpoint)):
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{path}: invalid {label}.")
    rows = {}
    for row in report["predictions"]:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: prediction row must be an object.")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip() or item_id in rows:
            raise ValueError(f"{path}: prediction IDs must be unique non-empty strings.")
        prediction = row.get("prediction")
        if not isinstance(prediction, str):
            raise ValueError(f"{path}: prediction for {item_id} must be a string.")
        category = row.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{path}: category for {item_id} must be a non-empty string.")
        expected = row.get("expected_contains", [])
        if not isinstance(expected, list) or any(not isinstance(term, str) or not term.strip() for term in expected):
            raise ValueError(f"{path}: invalid expected_contains for {item_id}.")
        rows[item_id] = {
            "category": category.strip().lower(),
            "prediction": prediction,
            "exact_match": bool(row.get("exact_match")),
            "expected_contains": expected,
        }
    if not rows:
        raise ValueError(f"{path}: predictions cannot be empty.")
    return {"test_sha256": digest, "checkpoint_sha256": checkpoint, "rows": rows}


def _metrics(rows: dict) -> dict:
    exact = sum(row["exact_match"] for row in rows.values())
    nonempty = sum(bool(row["prediction"].strip()) for row in rows.values())
    checks = sum(len(row["expected_contains"]) for row in rows.values())
    hits = sum(
        term.casefold() in row["prediction"].casefold()
        for row in rows.values() for term in row["expected_contains"]
    )
    return {
        "examples": len(rows),
        "exact_match_count": exact,
        "exact_match_rate": _rate(exact, len(rows)),
        "nonempty_responses": nonempty,
        "nonempty_rate": _rate(nonempty, len(rows)),
        "keyword_hits": hits,
        "keyword_checks": checks,
        "keyword_hit_rate": _rate(hits, checks),
    }


def compare_reports(baseline_path: Path, candidate_path: Path) -> dict:
    baseline = _validated_report(baseline_path)
    candidate = _validated_report(candidate_path)
    if baseline["test_sha256"] != candidate["test_sha256"]:
        raise ValueError("Reports use different test-file hashes; comparison is invalid.")
    base_rows, cand_rows = baseline["rows"], candidate["rows"]
    if set(base_rows) != set(cand_rows):
        raise ValueError("Reports do not contain the exact same held-out case IDs.")
    changed = []
    category_rows = {}
    for item_id in sorted(base_rows):
        left, right = base_rows[item_id], cand_rows[item_id]
        if left["category"] != right["category"] or left["expected_contains"] != right["expected_contains"]:
            raise ValueError(f"Case metadata differs for {item_id}.")
        if left["prediction"] != right["prediction"]:
            changed.append(item_id)
        bucket = category_rows.setdefault(left["category"], {"baseline": {}, "candidate": {}})
        bucket["baseline"][item_id] = left
        bucket["candidate"][item_id] = right
    base_metrics, cand_metrics = _metrics(base_rows), _metrics(cand_rows)
    per_category = {}
    for category, groups in sorted(category_rows.items()):
        bm, cm = _metrics(groups["baseline"]), _metrics(groups["candidate"])
        per_category[category] = {
            "baseline": bm, "candidate": cm,
            "exact_match_rate_delta": (
                cm["exact_match_rate"] - bm["exact_match_rate"]
                if cm["exact_match_rate"] is not None and bm["exact_match_rate"] is not None else None
            ),
            "keyword_hit_rate_delta": (
                cm["keyword_hit_rate"] - bm["keyword_hit_rate"]
                if cm["keyword_hit_rate"] is not None and bm["keyword_hit_rate"] is not None else None
            ),
        }
    return {
        "schema": "nova-checkpoint-comparison-v1",
        "test_sha256": baseline["test_sha256"],
        "baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
        "candidate_checkpoint_sha256": candidate["checkpoint_sha256"],
        "baseline": base_metrics,
        "candidate": cand_metrics,
        "delta": {
            key: (cand_metrics[key] - base_metrics[key]
                  if cand_metrics[key] is not None and base_metrics[key] is not None else None)
            for key in ("exact_match_rate", "nonempty_rate", "keyword_hit_rate")
        },
        "changed_prediction_count": len(changed),
        "changed_prediction_ids": changed,
        "per_category": per_category,
        "interpretation": [
            "Only reports evaluated on the identical test-file hash and identical case IDs are compared.",
            "Exact-match and expected-phrase metrics are weak diagnostics, not semantic correctness measures.",
            "Changed answers are not necessarily improved answers; review them individually.",
            "No checkpoint is selected, activated, deployed, or granted release approval.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two NOVA checkpoint evaluation reports.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare_reports(args.baseline, args.candidate)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "comparison_created", "changed_prediction_count": result["changed_prediction_count"],
                      "automatic_selection": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
