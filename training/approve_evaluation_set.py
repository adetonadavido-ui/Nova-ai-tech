"""Export a held-out NOVA evaluation set only after complete human review.

The draft and review log are immutable inputs. This tool never invents
reviewers, approvals, or corrected answers; it only copies rows after checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path

REQUIRED_FIELDS = (
    "prompt_clear_yes_no",
    "reference_verified_yes_no",
    "expected_terms_fair_yes_no",
    "privacy_and_rights_checked_yes_no",
    "safety_checked_yes_no",
)
REQUIRED_HEADER = {
    "item_id", "reviewer", "review_date_YYYY-MM-DD", *REQUIRED_FIELDS,
    "corrections_or_notes", "decision_pending_approved_rejected",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Draft line {line_no} is not valid JSON: {exc}") from exc
        if not isinstance(item, dict) or not str(item.get("id", "")).strip():
            raise ValueError(f"Draft line {line_no} must be an object with an id.")
        rows.append(item)
    if not rows:
        raise ValueError("Draft evaluation file is empty.")
    return rows


def validate_and_export(draft_path: Path, review_path: Path, output_path: Path,
                        min_examples: int = 10) -> dict:
    if min_examples < 1:
        raise ValueError("min_examples must be at least 1.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    draft_bytes = draft_path.read_bytes()
    draft = load_jsonl(draft_path)
    draft_by_id = {}
    for item in draft:
        item_id = item["id"]
        if item_id in draft_by_id:
            raise ValueError(f"Duplicate draft item id: {item_id}")
        if item.get("consent") is not True or not item.get("source") or not item.get("license"):
            raise ValueError(f"Draft item {item_id} is missing provenance or explicit consent.")
        if item.get("review_status") != "pending":
            raise ValueError(f"Draft item {item_id} must remain pending; do not pre-approve the draft.")
        if not isinstance(item.get("messages"), list) or not item["messages"]:
            raise ValueError(f"Draft item {item_id} has no prompt messages.")
        if any(not isinstance(m, dict) or m.get("role") == "assistant" for m in item["messages"]):
            raise ValueError(f"Draft item {item_id} must contain prompt-only messages.")
        if any(m.get("role") not in {"system", "user"} for m in item["messages"]):
            raise ValueError(f"Draft item {item_id} contains an unsupported prompt role.")
        draft_by_id[item_id] = item

    with review_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or [])
        missing_headers = REQUIRED_HEADER - headers
        if missing_headers:
            raise ValueError(f"Review CSV is missing columns: {sorted(missing_headers)}")
        reviews = {}
        for line_no, row in enumerate(reader, 2):
            item_id = (row.get("item_id") or "").strip()
            if not item_id:
                raise ValueError(f"Review CSV row {line_no} has no item_id.")
            if item_id in reviews:
                raise ValueError(f"Duplicate review row for item {item_id}.")
            reviews[item_id] = row

    missing_reviews = sorted(set(draft_by_id) - set(reviews))
    unknown_reviews = sorted(set(reviews) - set(draft_by_id))
    if missing_reviews or unknown_reviews:
        raise ValueError(
            f"Review IDs must exactly match draft IDs. Missing={missing_reviews}; unknown={unknown_reviews}"
        )

    approved = []
    for item_id, item in draft_by_id.items():
        row = reviews[item_id]
        decision = (row.get("decision_pending_approved_rejected") or "").strip().lower()
        if decision != "approved":
            raise ValueError(f"Item {item_id} is not approved (decision={decision or 'blank'}).")
        reviewer = (row.get("reviewer") or "").strip()
        reviewed_date = (row.get("review_date_YYYY-MM-DD") or "").strip()
        if not reviewer:
            raise ValueError(f"Item {item_id} has no reviewer identity.")
        try:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", reviewed_date):
                raise ValueError("date must use YYYY-MM-DD")
            date.fromisoformat(reviewed_date)
        except ValueError as exc:
            raise ValueError(f"Item {item_id} needs a valid YYYY-MM-DD review date.") from exc
        for field in REQUIRED_FIELDS:
            if (row.get(field) or "").strip().lower() != "yes":
                raise ValueError(f"Item {item_id} has not passed review field {field}.")
        if (row.get("corrections_or_notes") or "").strip():
            raise ValueError(
                f"Item {item_id} has correction notes. Apply and re-review corrections in a new reviewed draft first."
            )
        exported = dict(item)
        exported["review_status"] = "approved"
        exported["human_review"] = {"reviewer": reviewer, "reviewed_at": reviewed_date}
        approved.append(exported)

    if len(approved) < min_examples:
        raise ValueError(f"Only {len(approved)} approved examples; at least {min_examples} are required.")

    output_bytes = "".join(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
        for item in approved
    ).encode("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of a prior benchmark.
    with output_path.open("xb") as stream:
        stream.write(output_bytes)

    review_bytes = review_path.read_bytes()
    manifest = {
        "schema": "nova-heldout-evaluation-manifest-v1",
        "status": "human_reviewed_export",
        "examples": len(approved),
        "source_draft": str(draft_path),
        "source_draft_sha256": sha256_bytes(draft_bytes),
        "review_log": str(review_path),
        "review_log_sha256": sha256_bytes(review_bytes),
        "approved_test_file": str(output_path),
        "approved_test_sha256": sha256_bytes(output_bytes),
        "reviewer_count": len({x["human_review"]["reviewer"] for x in approved}),
        "note": "This manifest records supplied human decisions; software cannot verify reviewer competence or truthfulness. Re-review any corrected item.",
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    try:
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate human review and export NOVA held-out test JSONL.")
    parser.add_argument("--draft", type=Path, default=Path("data/evaluation/heldout-draft.jsonl"))
    parser.add_argument("--review-log", type=Path, default=Path("data/evaluation/review-log.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/evaluation/approved-test.jsonl"))
    parser.add_argument("--min-examples", type=int, default=10)
    args = parser.parse_args()
    try:
        result = validate_and_export(args.draft, args.review_log, args.output, args.min_examples)
    except (ValueError, FileExistsError, OSError) as exc:
        raise SystemExit(f"Evaluation approval blocked: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
