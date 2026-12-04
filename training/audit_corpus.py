"""Audit NOVA-Scratch corpus integrity and tokenizer coverage before training."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from nova_tokenizer import NOVATokenizer, TOKEN_PATTERN
from corpus_text_cleaner import clean_corpus_text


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
        training_text = clean_corpus_text(text).text
        if not training_text:
            raise ValueError(f"Document has no training content after metadata cleaning: {rel}")
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate document content: {rel} duplicates {seen_hashes[digest]}")
        seen_hashes[digest] = rel
        records.append({"path": rel, "text": text, "training_text": training_text, "sha256": digest})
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
        tokens = TOKEN_PATTERN.findall(row.get("training_text", row["text"]))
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
        for paragraph in re.split(r"\n\s*\n", row.get("training_text", row["text"])):
            normalized = " ".join(paragraph.lower().split())
            if len(normalized) < 100:
                continue
            if normalized in seen:
                duplicates.append({"path": row["path"], "duplicate_of": seen[normalized]})
            else:
                seen[normalized] = row["path"]
    return duplicates


def document_shingles(text: str, size: int = 5):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) >= size:
        return {" ".join(tokens[index:index + size])
                for index in range(len(tokens) - size + 1)}
    compact = " ".join(tokens)
    return {compact[index:index + size] for index in range(max(0, len(compact) - size + 1))}


def near_duplicate_documents(records, threshold: float = 0.80, shingle_size: int = 5):
    """Find candidate near-duplicates with pairwise shingle Jaccard similarity."""
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("near-duplicate threshold must be between 0.5 and 1.0.")
    if shingle_size < 2:
        raise ValueError("shingle_size must be at least 2.")
    signatures = [(row["path"], document_shingles(row.get("training_text", row["text"]), shingle_size))
                  for row in records]
    candidates = []
    for index, (left_path, left) in enumerate(signatures):
        if not left:
            continue
        for right_path, right in signatures[index + 1:]:
            if not right:
                continue
            intersection = len(left & right)
            if not intersection:
                continue
            union = len(left | right)
            similarity = intersection / union if union else 0.0
            if similarity >= threshold:
                candidates.append({
                    "path_a": left_path,
                    "path_b": right_path,
                    "jaccard_similarity": round(similarity, 6),
                    "shared_shingles": intersection,
                })
    candidates.sort(key=lambda row: (-row["jaccard_similarity"], row["path_a"], row["path_b"]))
    return candidates


def document_quality_profile(records):
    """Collect transparent structural signals; never infer factual correctness."""
    profiles = []
    for row in records:
        text = row.get("training_text", row["text"])
        words = re.findall(r"\b[\w'-]+\b", text.lower())
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        sentences = [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
        headings = sum(bool(re.match(r"^#{1,6}\s+", line)) for line in text.splitlines())
        list_lines = sum(bool(re.match(r"^\s*(?:[-*+] |\d+[.)] )", line)) for line in text.splitlines())
        code_lines = sum(line.lstrip().startswith(("    ", "\t", "```")) for line in text.splitlines())
        unique_ratio = len(set(words)) / len(words) if words else 0.0
        flags = []
        if len(words) < 120:
            flags.append("short_document")
        if len(paragraphs) < 2:
            flags.append("single_or_no_paragraph_break")
        if unique_ratio < 0.25 and len(words) >= 100:
            flags.append("low_lexical_variety")
        if any(len(part.split()) > 350 for part in paragraphs):
            flags.append("very_long_paragraph")
        if not headings:
            flags.append("no_markdown_headings")
        profiles.append({
            "path": row["path"],
            "characters": len(text),
            "words": len(words),
            "paragraphs": len(paragraphs),
            "sentences": len(sentences),
            "markdown_headings": headings,
            "list_lines": list_lines,
            "code_lines": code_lines,
            "lexical_diversity_ratio": round(unique_ratio, 4),
            "question_marks": text.count("?"),
            "triage_flags": flags,
        })
    return {
        "documents": profiles,
        "documents_with_triage_flags": sum(bool(row["triage_flags"]) for row in profiles),
        "limitations": [
            "These are structural signals for human triage, not a quality score.",
            "They cannot establish factual accuracy, originality, completeness, bias, safety or pedagogical value.",
            "A short document or low lexical-diversity ratio is not automatically poor.",
        ],
    }


def review_status_summary(records, manifest):
    entries = manifest.get("documents", [])
    reviewed = sum(item.get("human_reviewed") is True for item in entries if isinstance(item, dict))
    statuses = Counter(str(item.get("review_status") or "unspecified")
                       for item in entries if isinstance(item, dict))
    return {
        "documents_marked_human_reviewed": reviewed,
        "documents_not_marked_human_reviewed": len(records) - reviewed,
        "review_status_counts": dict(sorted(statuses.items())),
        "all_documents_human_reviewed": reviewed == len(records),
        "note": "Manifest flags are declarations, not independent proof that review occurred.",
    }


def run(manifest_path: Path, corpus_root: Path, vocab_size: int, validation_fraction: float, seed: int,
        near_duplicate_threshold: float = 0.80):
    records, source_manifest = load_documents(manifest_path, corpus_root)
    train, validation = split_records(records, validation_fraction, seed)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="nova-tokenizer-audit-") as tmp:
        temp_paths = []
        for index, row in enumerate(train):
            path = Path(tmp) / f"train-{index}.txt"
            path.write_text(row.get("training_text", row["text"]), encoding="utf-8")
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
        "training_text_characters": sum(len(row["training_text"]) for row in records),
        "training_text_words_approx": sum(len(row["training_text"].split()) for row in records),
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
        "near_duplicate_document_pairs": near_duplicate_documents(records, near_duplicate_threshold),
        "near_duplicate_threshold": near_duplicate_threshold,
        "review_status": review_status_summary(records, source_manifest),
        "document_quality_profile": document_quality_profile(records),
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
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.80,
                        help="Candidate near-duplicate Jaccard threshold (0.5 to 1.0).")
    parser.add_argument("--max-validation-unknown-rate", type=float, default=None,
                        help="Optional quality gate; exit non-zero if validation unknown rate exceeds this value.")
    args = parser.parse_args()
    if args.vocab_size < 7 or not 0.05 <= args.validation_fraction <= 0.4:
        raise SystemExit("Use vocab-size >= 7 and validation-fraction between 0.05 and 0.40.")
    result = run(args.manifest, args.corpus, args.vocab_size, args.validation_fraction,
                 args.seed, args.near_duplicate_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {key: value for key, value in result.items() if key not in {"tokenizer", "document_hashes", "repeated_long_paragraphs"}}
    summary["train_unknown_rate"] = result["tokenizer"]["train"]["unknown_rate"]
    summary["validation_unknown_rate"] = result["tokenizer"]["validation"]["unknown_rate"]
    summary["near_duplicate_candidate_count"] = len(result["near_duplicate_document_pairs"])
    summary["review_status"] = result["review_status"]
    summary["documents_with_quality_triage_flags"] = result["document_quality_profile"]["documents_with_triage_flags"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    threshold = args.max_validation_unknown_rate
    if threshold is not None:
        if not 0 <= threshold <= 1:
            raise SystemExit("--max-validation-unknown-rate must be between 0 and 1.")
        if result["tokenizer"]["validation"]["unknown_rate"] > threshold:
            raise SystemExit("Tokenizer coverage quality gate failed.")
