"""Conservative research-demo release gate for NOVA checkpoints.

This gate verifies artifact identity, minimum evaluation coverage, and a
human-supplied review record. It never grants production approval.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

REQUIRED_REVIEWS = (
    "prediction_quality",
    "factuality",
    "safety",
    "privacy_and_rights",
    "robustness",
)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def assess(checkpoint: Path, evaluation: Path, review: Path, min_examples: int = 10,
           min_nonempty_rate: float = 0.95) -> dict:
    report = json.loads(evaluation.read_text(encoding="utf-8"))
    human = json.loads(review.read_text(encoding="utf-8"))
    checkpoint_hash = sha256(checkpoint)
    evaluation_hash = sha256(evaluation)
    failures = []
    if report.get("checkpoint_sha256") != checkpoint_hash:
        failures.append("Evaluation report does not identify this exact checkpoint.")
    if report.get("examples", 0) < min_examples:
        failures.append(f"Evaluation has fewer than {min_examples} examples.")
    examples = report.get("examples", 0)
    nonempty_rate = report.get("nonempty_responses", 0) / examples if examples else 0.0
    if nonempty_rate < min_nonempty_rate:
        failures.append(f"Non-empty response rate is below {min_nonempty_rate:.3f}.")
    if human.get("scope") != "research_demo":
        failures.append("Human review scope must be research_demo.")
    if human.get("decision") != "approved":
        failures.append("Human review decision must be approved.")
    if human.get("checkpoint_sha256") != checkpoint_hash:
        failures.append("Human review does not identify this exact checkpoint.")
    if human.get("evaluation_sha256") != evaluation_hash:
        failures.append("Human review does not identify this exact evaluation report.")
    if not str(human.get("reviewer", "")).strip() or not str(human.get("reviewed_at", "")).strip():
        failures.append("Human reviewer and review timestamp are required.")
    checks = human.get("checks", {})
    for name in REQUIRED_REVIEWS:
        if checks.get(name) is not True:
            failures.append(f"Human review check is missing or not approved: {name}.")
    return {
        "gate": "nova-research-demo-release-gate-v1",
        "status": "pass" if not failures else "blocked",
        "scope": "research_demo_only",
        "production_approval": False,
        "checkpoint_sha256": checkpoint_hash,
        "evaluation_sha256": evaluation_hash,
        "evaluation_examples": examples,
        "nonempty_response_rate": round(nonempty_rate, 6),
        "failures": failures,
        "limitations": [
            "A passing gate is not proof of general intelligence, factual reliability, or safety.",
            "Human review quality depends on the reviewer and review procedure.",
            "Production deployment requires separate security, privacy, safety, load, and rollback approval.",
        ],
    }

def main():
    parser = argparse.ArgumentParser(description="Check NOVA research-demo release prerequisites.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-examples", type=int, default=10)
    parser.add_argument("--min-nonempty-rate", type=float, default=0.95)
    args = parser.parse_args()
    if args.min_examples < 1 or not 0 <= args.min_nonempty_rate <= 1:
        raise SystemExit("Invalid release-gate thresholds.")
    result = assess(args.checkpoint, args.evaluation, args.review,
                    args.min_examples, args.min_nonempty_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
