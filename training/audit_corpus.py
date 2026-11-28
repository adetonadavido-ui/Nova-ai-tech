"""Audit NOVA-Scratch corpus integrity and tokenizer coverage before training."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from nova_tokenizer import NOVATokenizer, TOKEN_PATTERN


def load_documents(manifest_path: Path, corpus_root: Path):
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = data.get("documents") if isinstance(data, dict) else None
    if not isinstance(docs, list) or len(docs) < 2:
        raise ValueError("Manifest must contain at least two documents.")
    root = corpus_root.resolve()
    records, seen_paths, seen_hashes = [], set(), {}
    for index, item in enumerate(docs, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entry {index} must be an object.")
        if item.get("consent") is not True:
            raise ValueError(f"Manifest entry {index} must explicitly set consent=true.")
        if not str(item.get("source") or "").strip() or not str(item.get("license") or "").strip():
            raise ValueError(f"Manifest entry {index} needs source and licence/ownership basis.")
        rel = str(item.get("path") or "").strip()
        path = (root / rel).resolve()
        if root not in path.parents or path.suffix.lower() not in {".md", ".txt"}:
            raise ValueError(f"Unsafe or unsupported corpus path at entry {index}: {rel}")
        if path in seen_paths:
            raise ValueError(f"Duplicate manifest path: {rel}")
        seen_paths.add(path)
        if not path.is_file():
            raise ValueError(f"Manifest file is missing: {rel}")
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="strict").strip()
        if not text:
            raise ValueError(f"Empty document: {rel}")
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate document content: {rel} duplicates {seen_hashes[digest]}")
        seen_hashes[digest] = rel
        records.append({"path": rel, "text": text, "sha256": digest})
    declared = data.get("document_count")
    if declared is not None and declared != len(records):
        raise ValueError(f"Manifest document_count={declared}, but {len(records)} entries exist.")
    return records, data


def split_records(records, fraction: float, seed: int):
    import random
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    n_validation = min(max(1, round(len(indices) * fraction)), len(indices) - 1)
    validation = set(indices[:n_validation])
    return ([row for i, row in enumerate(records) if i not in validation],
            [row for i, row in enumerate(records) if i in validation])


def coverage(tokenizer: NOVATokenizer, records):
    total = unknown = 0
    per_document = []
    for row in records:
        tokens = TOKEN_PATTERN.findall(row["text"])
        unknown_count = sum(tokenizer.token_to_id(token) is None for token in tokens)
        count = len(tokens)
        total += count
        unknown += unknown_count
        per_document.append({
            "path": row["path"],
            "token_count": count,
            "unknown_tokens": unknown_count,
            "unknown_rate": round(unknown_count / count, 6) if count else 0.0,
        })
    return {
        "token_count": total,
        "unknown_tokens": unknown,
        "unknown_rate": round(unknown / total, 6) if total else 0.0,
        "known_token_rate": round(1 - unknown / total, 6) if total else 0.0,
        "documents": per_document,
    }


def repeated_paragraphs(records):
    seen = {}
    duplicates = []
    for row in records:
        for paragraph in re.split(r"\n\s*\n", row["text"]):
            normalized = " ".join(paragraph.lower().split())
            if len(normalized) < 100:
                continue
            if normalized in seen:
                duplicates.append({"path": row["path"], "duplicate_of": seen[normalized]})
            else:
                seen[normalized] = row["path"]
    return duplicates


def run(manifest_path: Path, corpus_root: Path, vocab_size: int, validation_fraction: float, seed: int):
    records, source_manifest = load_documents(manifest_path, corpus_root)
    train, validation = split_records(records, validation_fraction, seed)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="nova-tokenizer-audit-") as tmp:
        temp_paths = []
        for index, row in enumerate(train):
            path = Path(tmp) / f"train-{index}.txt"
            path.write_text(row["text"], encoding="utf-8")
            temp_paths.append(path)
        tokenizer = NOVATokenizer.train(temp_paths, max_vocab_size=vocab_size)
    train_coverage = coverage(tokenizer, train)
    validation_coverage = coverage(tokenizer, validation)
    all_coverage = coverage(tokenizer, records)
    special = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]
    report = {
        "report_schema": "nova-corpus-audit-v1",
        "corpus_status": source_manifest.get("corpus_status", "unspecified"),
        "document_count": len(records),
        "train_document_count": len(train),
        "validation_document_count": len(validation),
        "manifest_count_matches": source_manifest.get("document_count", len(records)) == len(records),
        "unique_document_hashes": len({row["sha256"] for row in records}),
        "total_characters": sum(len(row["text"]) for row in records),
        "total_words_approx": sum(len(row["text"].split()) for row in records),
        "tokenizer": {
            "format": "nova-word-v1",
            "vocabulary_size": tokenizer.get_vocab_size(),
            "requested_max_vocabulary": vocab_size,
            "all_required_special_tokens_present": all(tokenizer.token_to_id(token) is not None for token in special),
            "train": train_coverage,
            "validation": validation_coverage,
            "all_documents": all_coverage,
        },
        "repeated_long_paragraphs": repeated_paragraphs(records),
        "document_hashes": [{"path": row["path"], "sha256": row["sha256"]} for row in records],
        "split_seed": seed,
        "validation_fraction": validation_fraction,
        "interpretation": [
            "This is a data-integrity and tokenizer-coverage audit, not a factuality or safety certification.",
            "Validation unknown-token rate is especially important because the tokenizer is trained on the training split only.",
            "Review duplicate or near-duplicate passages manually; exact matching cannot detect paraphrases.",
            "A low unknown-token rate does not make this small corpus sufficient for a capable general-purpose assistant.",
        ],
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit NOVA-Scratch corpus integrity and tokenizer coverage.")
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("training/corpus/audit-report.json"))
    parser.add_argument("--vocab-size", type=int, default=12000)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-validation-unknown-rate", type=float, default=None,
                        help="Optional quality gate; exit non-zero if validation unknown rate exceeds this value.")
    args = parser.parse_args()
    if args.vocab_size < 7 or not 0.05 <= args.validation_fraction <= 0.4:
        raise SystemExit("Use vocab-size >= 7 and validation-fraction between 0.05 and 0.40.")
    result = run(args.manifest, args.corpus, args.vocab_size, args.validation_fraction, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {key: value for key, value in result.items() if key not in {"tokenizer", "document_hashes", "repeated_long_paragraphs"}}
    summary["train_unknown_rate"] = result["tokenizer"]["train"]["unknown_rate"]
    summary["validation_unknown_rate"] = result["tokenizer"]["validation"]["unknown_rate"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    threshold = args.max_validation_unknown_rate
    if threshold is not None:
        if not 0 <= threshold <= 1:
            raise SystemExit("--max-validation-unknown-rate must be between 0 and 1.")
        if result["tokenizer"]["validation"]["unknown_rate"] > threshold:
            raise SystemExit("Tokenizer coverage quality gate failed.")
