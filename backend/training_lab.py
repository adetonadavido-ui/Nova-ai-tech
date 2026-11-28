"""Prepare traceable, privacy-screened NOVA chat data for future fine-tuning.

Input JSONL rows require:
  prompt, response, source, license, consent=true

Output:
  train.jsonl       Chat-style examples for a future supervised fine-tuning job
  validation.jsonl  Held-out chat-style examples
  provenance.jsonl  Per-example hashes and source/license/consent metadata (no text)
  manifest.json     Counts, split settings, and limitations

This prepares data only. It does NOT train or update model weights.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

MAX_CHARS = 12000
DEFAULT_VALIDATION_RATIO = 0.1

# Conservative screening for common accidental disclosures. This is not a
# complete PII detector and must never be treated as a privacy guarantee.
SENSITIVE_PATTERNS = [
    ("email-like value", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
    ("secret/token-like value", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{12,})\b")),
    ("private-key header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]


def screen_text(text: str) -> str | None:
    for label, pattern in SENSITIVE_PATTERNS:
        if pattern.search(text):
            return label
    return None


def stable_bucket(fingerprint: str) -> float:
    digest = hashlib.sha256(fingerprint.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / (2**64)


def prepare(source: Path, destination: Path, validation_ratio: float = DEFAULT_VALIDATION_RATIO) -> dict[str, Any]:
    if not 0.05 <= validation_ratio <= 0.3:
        raise ValueError("validation ratio must be between 0.05 and 0.30")

    seen: set[str] = set()
    train_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError("row must be a JSON object")
            prompt, response = item.get("prompt"), item.get("response")
            source_name, license_name = item.get("source"), item.get("license")
            consent = item.get("consent")
            if not isinstance(prompt, str) or not isinstance(response, str):
                raise ValueError("prompt and response must be strings")
            prompt, response = prompt.strip(), response.strip()
            if not prompt or not response:
                raise ValueError("prompt and response cannot be empty")
            if len(prompt) > MAX_CHARS or len(response) > MAX_CHARS:
                raise ValueError("prompt or response exceeds 12000 characters")
            if not isinstance(source_name, str) or not source_name.strip():
                raise ValueError("source provenance is required")
            if not isinstance(license_name, str) or not license_name.strip():
                raise ValueError("license/rights basis is required")
            if consent is not True:
                raise ValueError("consent must explicitly be true")
            sensitive = screen_text(prompt + "\n" + response)
            if sensitive:
                raise ValueError(f"possible {sensitive}; manually review and remove sensitive data")

            fingerprint = hashlib.sha256(
                (prompt.casefold() + "\0" + response.casefold()).encode("utf-8")
            ).hexdigest()
            if fingerprint in seen:
                reject("duplicate example")
                continue
            seen.add(fingerprint)

            chat_row = {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ]
            }
            if stable_bucket(fingerprint) < validation_ratio:
                validation_rows.append(chat_row)
                split = "validation"
            else:
                train_rows.append(chat_row)
                split = "train"
            provenance_rows.append({
                "example_sha256": fingerprint,
                "source": source_name.strip(),
                "license": license_name.strip(),
                "consent": True,
                "split": split,
                "input_line": line_number,
            })
        except (json.JSONDecodeError, ValueError, AttributeError) as exc:
            reject(str(exc))

    accepted = len(train_rows) + len(validation_rows)
    if accepted < 2:
        raise ValueError("At least two valid unique examples are required to create train and validation files.")
    if not train_rows or not validation_rows:
        # Small datasets can hash into a single split. Move one example so both
        # output files exist; never silently claim this is a statistically sound split.
        if not validation_rows:
            validation_rows.append(train_rows.pop())
            provenance_rows[-1]["split"] = "validation"
        elif not train_rows:
            train_rows.append(validation_rows.pop())
            provenance_rows[-1]["split"] = "train"

    destination.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(destination / "train.jsonl", train_rows)
    write_jsonl(destination / "validation.jsonl", validation_rows)
    write_jsonl(destination / "provenance.jsonl", provenance_rows)

    manifest = {
        "format": "chat-messages-jsonl",
        "accepted_examples": accepted,
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "rejected_examples": sum(rejected.values()),
        "rejection_reasons": rejected,
        "requested_validation_ratio": validation_ratio,
        "privacy_screen": "basic pattern checks only; manual review is still required",
        "training_status": "prepared_only_no_weights_changed",
        "important": [
            "Use only data you created or are licensed to use.",
            "Obtain appropriate consent and remove personal or confidential information.",
            "Review the provenance file and every example before training.",
            "A small dataset is not enough to establish model quality or safety.",
        ],
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare NOVA fine-tuning data without training model weights.")
    parser.add_argument("input", type=Path, help="Input JSONL with prompt, response, source, license, consent=true")
    parser.add_argument("output_dir", type=Path, help="Directory for train/validation/provenance/manifest outputs")
    parser.add_argument("--validation-ratio", type=float, default=DEFAULT_VALIDATION_RATIO)
    args = parser.parse_args()
    result = prepare(args.input, args.output_dir, args.validation_ratio)
    print(f"Prepared {result['accepted_examples']} examples.")
    print(f"Train: {result['train_examples']} | Validation: {result['validation_examples']}")
    print(f"Rejected: {result['rejected_examples']}")
    print("No model weights were trained or changed.")
