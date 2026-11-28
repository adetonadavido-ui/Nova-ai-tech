"""Transparent checklist diagnostics for NOVA multi-step reasoning evaluations.

This module measures presence of reviewer-authored evidence phrases. It does not
judge whether reasoning is logically valid or whether a phrase is used correctly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _phrases(value, field, item_id):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list for {item_id}")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} must contain non-empty strings for {item_id}")
    return [" ".join(item.casefold().split()) for item in value]


def build_reasoning_scorecard(report: dict) -> dict:
    if not isinstance(report, dict) or not isinstance(report.get("predictions"), list):
        raise ValueError("Evaluation report must contain a predictions list.")
    seen = set()
    results = []
    total_steps = found_steps = total_final = found_final = 0
    for row in report["predictions"]:
        if not isinstance(row, dict):
            raise ValueError("Every prediction must be an object.")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip() or item_id in seen:
            raise ValueError("Every prediction needs a unique non-empty string id.")
        seen.add(item_id)
        rubric = row.get("reasoning_rubric")
        if rubric is None:
            continue
        if not isinstance(rubric, dict):
            raise ValueError(f"reasoning_rubric must be an object for {item_id}")
        steps = _phrases(rubric.get("required_steps"), "required_steps", item_id)
        finals = _phrases(rubric.get("final_answer_contains"), "final_answer_contains", item_id)
        prediction = " ".join(str(row.get("prediction") or "").casefold().split())
        step_hits = [phrase for phrase in steps if phrase in prediction]
        final_hits = [phrase for phrase in finals if phrase in prediction]
        total_steps += len(steps)
        found_steps += len(step_hits)
        total_final += len(finals)
        found_final += len(final_hits)
        results.append({
            "id": item_id,
            "category": str(row.get("category") or "unspecified"),
            "required_step_count": len(steps),
            "step_phrase_hits": len(step_hits),
            "step_phrase_coverage": len(step_hits) / len(steps),
            "final_answer_phrase_count": len(finals),
            "final_answer_phrase_hits": len(final_hits),
            "final_answer_phrase_coverage": len(final_hits) / len(finals),
            "missing_step_phrases": [phrase for phrase in steps if phrase not in prediction],
            "missing_final_answer_phrases": [phrase for phrase in finals if phrase not in prediction],
        })
    return {
        "schema": "nova-reasoning-checklist-scorecard-v1",
        "checkpoint_sha256": report.get("checkpoint_sha256"),
        "test_sha256": report.get("test_sha256"),
        "rubric_examples_scored": len(results),
        "step_phrase_hits": found_steps,
        "step_phrase_checks": total_steps,
        "step_phrase_coverage": found_steps / total_steps if total_steps else None,
        "final_answer_phrase_hits": found_final,
        "final_answer_phrase_checks": total_final,
        "final_answer_phrase_coverage": found_final / total_final if total_final else None,
        "examples": results,
        "limitations": [
            "Phrase presence is not proof that a step is correct, relevant, or logically connected.",
            "A model may express a valid step using different words and receive no phrase match.",
            "This checklist is a triage aid; human subject-matter review remains necessary.",
            "A scorecard is not a release approval or a measure of general intelligence.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score reviewer-authored reasoning checklist phrases.")
    parser.add_argument("--evaluation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = json.loads(args.evaluation_report.read_text(encoding="utf-8"))
        scorecard = build_reasoning_scorecard(report)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: value for key, value in scorecard.items()
                      if key != "examples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
