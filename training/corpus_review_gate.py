"""Dependency-free human-review gates for NOVA training data."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

REQUIRED_CORPUS_REVIEW_CHECKS = (
    "factual_accuracy",
    "clarity",
    "nonduplication",
    "safety",
    "rights_and_provenance",
    "training_quality",
)


def validate_reviewed_dialogue_record(record):
    """Require auditable human approval before SFT consumes a dialogue."""
    if not isinstance(record, dict):
        raise ValueError("SFT dialogue provenance must be an object.")
    if record.get("consent") is not True:
        raise ValueError("SFT dialogue must explicitly record consent=true.")
    if not str(record.get("source") or "").strip() or not str(record.get("license") or "").strip():
        raise ValueError("SFT dialogue must retain source and licence/ownership provenance.")
    if record.get("human_reviewed") is not True or record.get("review_status") != "independently_human_reviewed":
        raise ValueError("SFT blocked: every synthetic dialogue document needs independent human review approval.")
    if not str(record.get("reviewer") or "").strip() or not str(record.get("review_notes") or "").strip():
        raise ValueError("SFT blocked: approved dialogue is missing reviewer identity or evidence notes.")
    try:
        reviewed_at = datetime.fromisoformat(str(record.get("reviewed_at", "")).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("SFT blocked: reviewed_at must be a valid ISO-8601 timestamp.") from exc
    if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
        raise ValueError("SFT blocked: reviewed_at must include a timezone.")
    checks = record.get("review_checks")
    if not isinstance(checks, dict) or any(checks.get(key) is not True for key in REQUIRED_CORPUS_REVIEW_CHECKS):
        raise ValueError("SFT blocked: every required human-review checklist item must be true.")


def validate_corpus_review(provenance):
    """Block pretraining until every included document has auditable human approval."""
    if not isinstance(provenance, list) or not provenance:
        raise ValueError("Corpus review gate requires a non-empty provenance list.")
    for record in provenance:
        if not isinstance(record, dict):
            raise ValueError("Corpus review gate received an invalid provenance record.")
        if record.get("consent") is not True:
            raise ValueError(f"Training blocked: consent is not confirmed for {record.get('path', 'unknown document')}.")
        if record.get("human_reviewed") is not True or record.get("review_status") != "independently_human_reviewed":
            raise ValueError(f"Training blocked: {record.get('path', 'document')} has not passed independent human review.")
        if not str(record.get("reviewer") or "").strip() or not str(record.get("review_notes") or "").strip():
            raise ValueError(f"Training blocked: {record.get('path', 'document')} lacks reviewer identity or evidence notes.")
        try:
            reviewed_at = datetime.fromisoformat(str(record.get("reviewed_at", "")).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Training blocked: {record.get('path', 'document')} has an invalid review timestamp.") from exc
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError(f"Training blocked: {record.get('path', 'document')} review timestamp must include a timezone.")
        checks = record.get("review_checks")
        if not isinstance(checks, dict) or any(checks.get(key) is not True for key in REQUIRED_CORPUS_REVIEW_CHECKS):
            raise ValueError(f"Training blocked: {record.get('path', 'document')} has incomplete human-review checks.")
    return {"status": "approved", "documents": len(provenance)}


def load_reviewed_dialogue_paths(provenance, key, corpus):
    """Return only approved synthetic-dialogue files from one provenance split."""
    records = provenance.get(key, [])
    if not isinstance(records, list):
        raise ValueError(f"Invalid {key} provenance split.")
    paths = []
    root = Path(corpus).resolve()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Invalid {key} provenance record.")
        relative = Path(record.get("path", ""))
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"Invalid dialogue source path: {relative}")
        if record.get("data_type") == "synthetic_instruction_dialogue":
            validate_reviewed_dialogue_record(record)
            paths.append(path)
    return paths
