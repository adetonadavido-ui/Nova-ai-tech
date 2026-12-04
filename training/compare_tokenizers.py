"""Benchmark NOVA word and byte-BPE tokenizers on one provenance-checked holdout.

Measures tokenizer fit time, encoding throughput, sequence lengths, vocabulary
utilisation and unknown-token coverage. It does not claim model-level quality:
that requires separate matched pretraining runs and held-out evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import time
from pathlib import Path

from nova_tokenizer import NOVATokenizer
from nova_bpe_tokenizer import NOVABPETokenizer
from corpus_text_cleaner import clean_corpus_text
import tempfile


def load_corpus(manifest_path: Path, corpus_root: Path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    documents = manifest.get("documents") if isinstance(manifest, dict) else None
    if not isinstance(documents, list) or len(documents) < 2:
        raise ValueError("Manifest must contain at least two documents.")
    root = Path(corpus_root).resolve()
    files, seen_paths, seen_hashes = [], set(), set()
    for index, item in enumerate(documents, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entry {index} must be an object.")
        if item.get("consent") is not True:
            raise ValueError(f"Manifest entry {index} must explicitly set consent=true.")
        if not str(item.get("source") or "").strip() or not str(item.get("license") or "").strip():
            raise ValueError(f"Manifest entry {index} needs source and licence/ownership basis.")
        relative = str(item.get("path") or "").strip()
        candidate = (root / relative).resolve()
        if root not in candidate.parents or candidate.suffix.lower() not in {".md", ".txt"}:
            raise ValueError(f"Unsafe or unsupported corpus path at entry {index}: {relative}")
        if candidate in seen_paths or not candidate.is_file():
            raise ValueError(f"Duplicate or missing corpus path: {relative}")
        raw = candidate.read_bytes()
        raw.decode("utf-8", errors="strict")
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate document content: {relative}")
        if not raw.strip():
            raise ValueError(f"Empty corpus document: {relative}")
        seen_paths.add(candidate)
        seen_hashes.add(digest)
        cleaned = clean_corpus_text(raw.decode("utf-8")).text
        if not cleaned:
            raise ValueError(f"Document has no training content after metadata cleaning: {relative}")
        files.append((candidate, cleaned))
    declared = manifest.get("document_count")
    if declared is not None and declared != len(files):
        raise ValueError(f"Manifest declares {declared} documents but contains {len(files)}.")
    return files, manifest


def split_documents(files, validation_fraction: float, seed: int):
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("validation_fraction must be between 0.05 and 0.40.")
    indices = list(range(len(files)))
    random.Random(seed).shuffle(indices)
    count = min(max(1, round(len(indices) * validation_fraction)), len(indices) - 1)
    validation_indices = set(indices[:count])
    train = [entry for index, entry in enumerate(files) if index not in validation_indices]
    validation = [entry for index, entry in enumerate(files) if index in validation_indices]
    return train, validation


def benchmark_tokenizer(tokenizer, documents, repeats: int, word_level: bool):
    texts = [text for _, text in documents]
    total_chars = sum(len(text) for text in texts)
    samples = []
    token_counts = []
    unknown = 0
    used_ids = set()
    # First pass warms interpreter/code paths; it is not included in timing.
    for text in texts:
        tokenizer.encode(text)
    for _ in range(repeats):
        start = time.perf_counter()
        round_tokens = 0
        round_unknown = 0
        round_lengths = []
        for text in texts:
            ids = tokenizer.encode(text)
            round_tokens += len(ids)
            round_lengths.append(len(ids))
            used_ids.update(ids)
            if word_level:
                round_unknown += sum(token_id == tokenizer.unk_id for token_id in ids)
        elapsed = max(time.perf_counter() - start, 1e-12)
        samples.append({
            "elapsed_seconds": round(elapsed, 6),
            "tokens_per_second": round(round_tokens / elapsed, 2),
            "characters_per_second": round(total_chars / elapsed, 2),
        })
        token_counts = round_lengths
        unknown = round_unknown
    median_seconds = statistics.median(item["elapsed_seconds"] for item in samples)
    token_total = sum(token_counts)
    vocab_size = tokenizer.get_vocab_size()
    return {
        "documents": len(documents),
        "characters": total_chars,
        "token_count_per_pass": token_total,
        "tokens_per_document": {
            "min": min(token_counts) if token_counts else 0,
            "median": statistics.median(token_counts) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
        },
        "characters_per_token": round(total_chars / token_total, 4) if token_total else 0,
        "tokens_per_second_median": round(statistics.median(
            item["tokens_per_second"] for item in samples
        ), 2),
        "characters_per_second_median": round(statistics.median(
            item["characters_per_second"] for item in samples
        ), 2),
        "unknown_tokens": unknown,
        "unknown_rate": round(unknown / token_total, 8) if token_total else 0.0,
        "vocab_size": vocab_size,
        "vocabulary_utilisation_estimate": round(len(used_ids) / vocab_size, 6) if vocab_size else 0.0,
        "timing_samples": samples,
        "median_elapsed_seconds": round(median_seconds, 6),
    }


def fit_tokenizer(train_files, vocab_size: int, kind: str):
    with tempfile.TemporaryDirectory(prefix="nova-clean-tokenizer-") as directory:
        paths = []
        for index, (_, text) in enumerate(train_files):
            path = Path(directory) / f"{index:03d}.txt"
            path.write_text(text + "\n", encoding="utf-8")
            paths.append(path)
        start = time.perf_counter()
        if kind == "word":
            tokenizer = NOVATokenizer.train(paths, max_vocab_size=vocab_size)
        elif kind == "bpe":
            tokenizer = NOVABPETokenizer.train(paths, vocab_size=vocab_size)
        else:
            raise ValueError(f"Unknown tokenizer kind: {kind}")
        elapsed = round(time.perf_counter() - start, 6)
    return tokenizer, elapsed


def run_benchmark(manifest_path: Path, corpus_root: Path, vocab_size: int,
                  validation_fraction: float, seed: int, repeats: int):
    if vocab_size < 263:
        raise ValueError("Use vocab_size >= 263 so both tokenizer formats can fit their reserved tokens.")
    if repeats < 1 or repeats > 20:
        raise ValueError("repeats must be between 1 and 20.")
    files, manifest = load_corpus(manifest_path, corpus_root)
    train, validation = split_documents(files, validation_fraction, seed)
    word, word_fit_seconds = fit_tokenizer(train, vocab_size, "word")
    bpe, bpe_fit_seconds = fit_tokenizer(train, vocab_size, "bpe")
    train_hash = hashlib.sha256("\n".join(sorted(
        hashlib.sha256(text.encode("utf-8")).hexdigest() for _, text in train
    )).encode("utf-8")).hexdigest()
    validation_hash = hashlib.sha256("\n".join(sorted(
        hashlib.sha256(text.encode("utf-8")).hexdigest() for _, text in validation
    )).encode("utf-8")).hexdigest()
    return {
        "schema": "nova-tokenizer-benchmark-v2",
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "source_manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "split": {
            "seed": seed, "validation_fraction": validation_fraction,
            "train_documents": len(train), "validation_documents": len(validation),
            "train_document_hash": train_hash, "validation_document_hash": validation_hash,
        },
        "budget": {"requested_vocabulary_size": vocab_size, "timing_repeats": repeats},
        "word_tokenizer": {
            "format": "nova-word-v1", "fit_seconds": word_fit_seconds,
            "train": benchmark_tokenizer(word, train, repeats, True),
            "validation": benchmark_tokenizer(word, validation, repeats, True),
        },
        "byte_bpe_tokenizer": {
            "format": "nova-byte-bpe-v1", "fit_seconds": bpe_fit_seconds,
            "train": benchmark_tokenizer(bpe, train, repeats, False),
            "validation": benchmark_tokenizer(bpe, validation, repeats, False),
        },
        "interpretation": [
            "Tokenizer timing is a microbenchmark on this machine; compare only on the same hardware and software environment.",
            "Byte-BPE unknown rate is zero by construction for valid UTF-8 input; this is not a quality score.",
            "Token count and throughput influence model compute, but do not establish next-token quality.",
            "Choose a tokenizer only after matched-configuration scratch training and held-out loss comparison.",
            "This benchmark does not measure Transformer training throughput, peak accelerator memory, factuality, safety or assistant usefulness.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark NOVA word and byte-BPE tokenizers.")
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        report = run_benchmark(args.manifest, args.corpus, args.vocab_size,
                               args.validation_fraction, args.seed, args.repeats)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
