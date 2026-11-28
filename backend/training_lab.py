"""Prepare consented, licensed NOVA instruction data for later model training.

Usage:
  python backend/training_lab.py input.jsonl cleaned.jsonl

Each input line must be JSON with non-empty "prompt" and "response" strings.
This tool validates and deduplicates examples; it does not train a model.
"""
import json
import sys
from pathlib import Path

MAX_CHARS = 12000


def prepare(source: Path, destination: Path) -> tuple[int, int]:
    seen = set()
    accepted = 0
    rejected = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as src, destination.open("w", encoding="utf-8") as dst:
        for line_number, line in enumerate(src, 1):
            try:
                item = json.loads(line)
                prompt = item.get("prompt")
                response = item.get("response")
                if not isinstance(prompt, str) or not isinstance(response, str):
                    raise ValueError("prompt and response must be strings")
                prompt, response = prompt.strip(), response.strip()
                if not prompt or not response or len(prompt) > MAX_CHARS or len(response) > MAX_CHARS:
                    raise ValueError("empty or oversized prompt/response")
                fingerprint = (prompt.casefold(), response.casefold())
                if fingerprint in seen:
                    rejected += 1
                    continue
                seen.add(fingerprint)
                dst.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")
                accepted += 1
            except (json.JSONDecodeError, ValueError, AttributeError) as exc:
                print(f"Skipping line {line_number}: {exc}", file=sys.stderr)
                rejected += 1
    return accepted, rejected


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python backend/training_lab.py input.jsonl cleaned.jsonl")
    good, bad = prepare(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Prepared {good} examples; rejected {bad}.")
    print("Use only data you own or are licensed to use, with appropriate consent and personal-data removal.")
    print("This is dataset preparation only; no model weights were trained.")
