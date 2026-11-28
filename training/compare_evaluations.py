"""Compare two NOVA evaluation runs on the exact same held-out test set."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _index(report: dict, label: str) -> dict:
    rows = report.get("predictions") if isinstance(report, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} report must contain non-empty predictions.")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{label} report contains a prediction without a string id.")
        if row["id"] in indexed:
            raise ValueError(f"{label} report contains duplicate id {row['id']!r}.")
        indexed[row["id"]] = row
    return indexed


def _metrics(rows: list[dict]) -> dict:
    count = len(rows)
    keyword_checks = sum(len(row.get("expected_contains", [])) for row in rows)
    keyword_hits = sum(len(row.get("expected_contains_found", [])) for row in rows)
    nonempty = sum(bool(str(row.get("prediction") or "").strip()) for row in rows)
    exact = sum(bool(row.get("exact_match")) for row in rows)
    return {
        "examples": count,
        "nonempty_rate": nonempty / count if count else None,
        "exact_match_rate": exact / count if count else None,
        "keyword_checks": keyword_checks,
        "keyword_hit_rate": keyword_hits / keyword_checks if keyword_checks else None,
    }


def compare_reports(baseline: dict, candidate: dict) -> dict:
    baseline_hash = baseline.get("test_sha256")
    candidate_hash = candidate.get("test_sha256")
    if not baseline_hash or baseline_hash != candidate_hash:
        raise ValueError("Reports must use the exact same held-out test file SHA-256.")
    left, right = _index(baseline, "Baseline"), _index(candidate, "Candidate")
    if set(left) != set(right):
        raise ValueError("Reports must contain exactly the same test case IDs.")

    grouped = defaultdict(list)
    changed_predictions = 0
    exact_regressions = []
    exact_improvements = []
    for case_id in sorted(left):
        a, b = left[case_id], right[case_id]
        category_a = str(a.get("category") or "unspecified").strip().lower()
        category_b = str(b.get("category") or "unspecified").strip().lower()
        if category_a != category_b:
            raise ValueError(f"Category mismatch for test case {case_id!r}.")
        grouped[category_a].append((a, b))
        if str(a.get("prediction", "")) != str(b.get("prediction", "")):
            changed_predictions += 1
        if bool(a.get("exact_match")) and not bool(b.get("exact_match")):
            exact_regressions.append(case_id)
        elif not bool(a.get("exact_match")) and bool(b.get("exact_match")):
            exact_improvements.append(case_id)

    categories = {}
    for category, pairs in sorted(grouped.items()):
        a_rows = [pair[0] for pair in pairs]
        b_rows = [pair[1] for pair in pairs]
        a_metrics, b_metrics = _metrics(a_rows), _metrics(b_rows)
        categories[category] = {
            "baseline": a_metrics,
            "candidate": b_metrics,
            "delta": {
                key: (b_metrics[key] - a_metrics[key])
                for key in ("nonempty_rate", "exact_match_rate", "keyword_hit_rate")
                if a_metrics[key] is not None and b_metrics[key] is not None
            },
        }
    return {
        "status": "compared",
        "test_sha256": baseline_hash,
        "baseline_checkpoint_sha256": baseline.get("checkpoint_sha256"),
        "candidate_checkpoint_sha256": candidate.get("checkpoint_sha256"),
        "test_cases": len(left),
        "changed_prediction_count": changed_predictions,
        "exact_match_improvements": exact_improvements,
        "exact_match_regressions": exact_regressions,
        "categories": categories,
        "warning": "This is a descriptive comparison on one test set, not a statistical significance test or proof of model quality, safety, or general capability.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare NOVA checkpoints on identical held-out cases.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
        result = compare_reports(baseline, candidate)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "categories"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
