"""Strict structural, provenance, leakage and coverage checks for NOVA datasets.

This validator does not certify factual correctness, rights, consent quality,
or semantic equivalence. Human review remains mandatory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

DIFFICULTIES = {"introductory", "intermediate", "advanced"}
ROLES = {"system", "user", "assistant"}


def canonical_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def fingerprint(value: str) -> str:
    return hashlib.sha256(canonical_text(value).encode("utf-8")).hexdigest()


def prompt_shingles(value: str, size: int = 3) -> set[str]:
    tokens = canonical_text(value).split()
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[index:index + size]) for index in range(len(tokens) - size + 1)}


def near_duplicate_prompt_candidates(rows: list[dict], threshold: float = 0.80) -> list[dict]:
    """Find lexical near-duplicate prompt candidates; human review decides."""
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("near-duplicate threshold must be between 0.5 and 1.0")
    signatures = [(row["split"], row["id"], prompt_shingles(row["prompt"]))
                  for row in rows]
    candidates = []
    for index, (left_split, left_id, left) in enumerate(signatures):
        for right_split, right_id, right in signatures[index + 1:]:
            if not left or not right:
                continue
            union = len(left | right)
            similarity = len(left & right) / union if union else 0.0
            if similarity >= threshold:
                candidates.append({
                    "id_a": left_id, "split_a": left_split,
                    "id_b": right_id, "split_b": right_split,
                    "jaccard_similarity": round(similarity, 6),
                    "review_status": "pending_human_review",
                })
    return sorted(candidates, key=lambda row: (-row["jaccard_similarity"], row["id_a"], row["id_b"]))


def validate_record(record: dict, split: str, line_no: int) -> tuple[str, list[str], list[str]]:
    where = f"{split}:{line_no}"
    if not isinstance(record, dict):
        raise ValueError(f"{where}: record must be an object")
    eid = record.get("id")
    if not isinstance(eid, str) or not eid.strip():
        raise ValueError(f"{where}: id must be a non-empty string")
    for field in ("source", "license"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"{where}: {field} must be a non-empty string")
    if record.get("consent") is not True:
        raise ValueError(f"{where}: consent must explicitly be true")
    if record.get("review_status") != "approved":
        raise ValueError(f"{where}: record not approved")
    review = record.get("human_review")
    if not isinstance(review, dict) or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError(f"{where}: human_review.reviewer is required")
    if split == "test":
        category = record.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{where}: category must be a non-empty string for held-out evaluation")
    review_date = review.get("date")
    if not isinstance(review_date, str):
        raise ValueError(f"{where}: human_review.date is required")
    try:
        from datetime import date
        date.fromisoformat(review_date)
    except ValueError:
        raise ValueError(f"{where}: human_review.date must be a valid ISO date")
    difficulty = record.get("difficulty")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"{where}: difficulty must be one of {sorted(DIFFICULTIES)}")
    tags = record.get("skill_tags")
    if not isinstance(tags, list) or not tags or any(not isinstance(tag, str) or not tag.strip() for tag in tags):
        raise ValueError(f"{where}: skill_tags must be a non-empty list of strings")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{where}: messages must be a non-empty list")
    roles, user_text, assistant_text = [], [], []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise ValueError(f"{where}: message {index} has unsupported role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{where}: message {index} content must be non-empty")
        roles.append(message["role"])
        if message["role"] == "user":
            user_text.append(content)
        if message["role"] == "assistant":
            assistant_text.append(content)
    if not user_text:
        raise ValueError(f"{where}: at least one user message is required")
    if split == "test":
        if assistant_text:
            raise ValueError(f"{where}: test messages must be prompt-only")
        expected = record.get("expected_contains")
        if not isinstance(expected, list) or any(not isinstance(v, str) or not v.strip() for v in expected):
            raise ValueError(f"{where}: expected_contains must be a list of non-empty strings")
    else:
        if not assistant_text:
            raise ValueError(f"{where}: train/validation require assistant targets")
    if split != "test" and not record.get("reference_answer", "").strip() and not assistant_text:
        raise ValueError(f"{where}: reference answer or assistant target required")
    return eid, user_text, assistant_text


def validate_splits(paths: dict[str, str | Path]) -> dict:
    if set(paths) != {"train", "validation", "test"}:
        raise ValueError("Exactly train, validation, and test paths are required")
    ids: dict[str, set[str]] = {}
    fingerprints: dict[str, dict[str, set[str]]] = {}
    split_results = {}
    prompt_records = []
    skill_counts, difficulty_counts = Counter(), Counter()
    skill_difficulty_counts = {}
    for split in ("train", "validation", "test"):
        path = Path(paths[split])
        seen_ids, prompt_hashes, answer_hashes = set(), set(), set()
        count = 0
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{split}:{line_no}: invalid JSON: {error}") from error
            eid, user_text, assistant_text = validate_record(record, split, line_no)
            if eid in seen_ids:
                raise ValueError(f"{split}:{line_no}: duplicate id {eid}")
            seen_ids.add(eid)
            for prompt in user_text:
                prompt_records.append({"split": split, "id": eid, "prompt": prompt})
                key = fingerprint(prompt)
                if key in prompt_hashes:
                    raise ValueError(f"{split}:{line_no}: duplicate normalized user prompt")
                prompt_hashes.add(key)
            for answer in assistant_text:
                answer_hashes.add(fingerprint(answer))
            if split != "test":
                for tag in record["skill_tags"]:
                    normalized_tag = tag.strip().lower()
                    skill_counts[normalized_tag] += 1
                    skill_difficulty_counts.setdefault(normalized_tag, Counter())[record["difficulty"]] += 1
                difficulty_counts[record["difficulty"]] += 1
            count += 1
        ids[split] = seen_ids
        fingerprints[split] = {"prompts": prompt_hashes, "answers": answer_hashes}
        split_results[split] = {
            "path": str(path),
            "examples": count,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if count == 0:
            raise ValueError(f"{split} split is empty")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = ids[left] & ids[right]
        if overlap:
            raise ValueError(f"ID overlap between {left} and {right}: {sorted(overlap)[:5]}")
    leakage_warnings = []
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        prompt_overlap = fingerprints[left]["prompts"] & fingerprints[right]["prompts"]
        if prompt_overlap:
            raise ValueError(f"prompt leakage between {left} and {right}")
        answer_overlap = fingerprints[left]["answers"] & fingerprints[right]["answers"]
        if answer_overlap:
            leakage_warnings.append({
                "splits": [left, right],
                "identical_normalized_assistant_answers": len(answer_overlap),
                "note": "Candidate leakage only; generic short answers may naturally repeat and require human inspection.",
            })
    near_duplicates = near_duplicate_prompt_candidates(prompt_records)
    return {
        "schema_version": "2.1",
        "dataset_status": "validated_structure_provenance_labels_and_exact_prompt_split_isolation",
        "human_review_still_required": True,
        "splits": split_results,
        "training_skill_coverage": dict(sorted(skill_counts.items())),
        "training_skill_difficulty_coverage": {
            skill: {level: counts[level] for level in sorted(DIFFICULTIES)}
            for skill, counts in sorted(skill_difficulty_counts.items())
        },
        "training_difficulty_coverage": {key: difficulty_counts[key] for key in sorted(DIFFICULTIES)},
        "identical_answer_overlap_warnings": leakage_warnings,
        "near_duplicate_prompt_candidates": near_duplicates,
        "limitations": [
            "This structural validator cannot establish factual accuracy, copyright ownership, consent quality, safety, or semantic deduplication.",
            "Normalized exact prompt matching catches only identical prompts after basic normalization, not paraphrases.",
            "Repeated generic answers are warnings, not automatic proof of leakage.",
            "A human reviewer must verify each record and its rights basis.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate NOVA train/validation/test JSONL datasets.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="sft_dataset_manifest.json")
    args = parser.parse_args()
    try:
        result = validate_splits({"train": args.train, "validation": args.validation, "test": args.test})
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
