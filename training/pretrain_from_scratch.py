"""Pretrain NOVA-Scratch from random weights with document-level holdout.

Uses NOVA Portable Compute to train on detected CUDA, Apple MPS, or CPU hardware.
CPU is suitable only for small research experiments, not large-model training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
import platform
from datetime import datetime
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch

from nova_transformer import NOVATransformer, NOVATransformerConfig
from nova_tokenizer import NOVATokenizer
from nova_bpe_tokenizer import NOVABPETokenizer
from compute_engine import select_device
from runtime_telemetry import emit_event, verify_artifacts
from checkpoint_artifact_registry import register_checkpoint



def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_run_fingerprints(manifest_path, tokenizer_path, train_tokens_path,
                           validation_tokens_path, corpus_fingerprint, args, device):
    """Bind a run to its exact source manifest, split, tokenizer, token streams and settings."""
    stable_settings = {
        "tokenizer_type": args.tokenizer, "vocab_size": args.vocab_size,
        "context": args.context, "width": args.width, "layers": args.layers,
        "heads": args.heads, "batch_size": args.batch_size,
        "eval_interval": args.eval_interval, "learning_rate": args.learning_rate,
        "validation_fraction": args.validation_fraction, "seed": args.seed,
        "deterministic": args.deterministic, "max_unknown_rate": args.max_unknown_rate,
        "device": str(device),
    }
    return {
        "schema": "nova-run-fingerprints-v1",
        "source_manifest_sha256": sha256_file(manifest_path),
        "corpus_split_sha256": corpus_fingerprint,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "train_tokens_sha256": sha256_file(train_tokens_path),
        "validation_tokens_sha256": sha256_file(validation_tokens_path),
        "training_settings_sha256": canonical_sha256(stable_settings),
        "training_settings": stable_settings,
    }


def load_manifest(path: Path, root: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    docs = obj.get("documents") if isinstance(obj, dict) else None
    if not isinstance(docs, list) or len(docs) < 2:
        raise ValueError("Manifest needs at least two documents for a document-level train/validation split.")
    files, provenance = [], []
    root = root.resolve()
    seen = set()
    for index, item in enumerate(docs, 1):
        if not isinstance(item, dict) or item.get("consent") is not True:
            raise ValueError(f"Document {index} must explicitly set consent=true.")
        if not str(item.get("source") or "").strip() or not str(item.get("license") or "").strip():
            raise ValueError(f"Document {index} needs source and licence/ownership basis.")
        relative = str(item.get("path") or "").strip()
        candidate = (root / relative).resolve()
        if root not in candidate.parents or not candidate.is_file() or candidate.suffix.lower() not in {".txt", ".md"}:
            raise ValueError(f"Document {index} must be an existing .txt/.md file inside the corpus directory.")
        if candidate in seen:
            raise ValueError(f"Duplicate manifest path: {relative}")
        seen.add(candidate)
        text = candidate.read_text(encoding="utf-8", errors="strict").strip()
        if not text:
            raise ValueError(f"Document {index} is empty: {relative}")
        files.append(candidate)
        provenance.append({
            "path": str(candidate.relative_to(root)),
            "source": str(item["source"]),
            "license": str(item["license"]),
            "license_url": item.get("license_url"),
            "rights_basis": item.get("rights_basis"),
            "consent": True,
            "data_type": item.get("data_type"),
            "review_status": item.get("review_status"),
            "human_reviewed": item.get("human_reviewed") is True,
            "reviewer": item.get("reviewer"),
            "reviewed_at": item.get("reviewed_at"),
            "review_notes": item.get("review_notes"),
            "review_checks": item.get("review_checks"),
            "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        })
    return files, provenance


REQUIRED_CORPUS_REVIEW_CHECKS = (
    "factual_accuracy",
    "clarity",
    "nonduplication",
    "safety",
    "rights_and_provenance",
    "training_quality",
)


def validate_corpus_review(provenance):
    """Block training until every included document has auditable human approval."""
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


def split_documents(files, provenance, validation_fraction, seed):
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("Validation fraction must be between 0.05 and 0.40.")
    indices = list(range(len(files)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, round(len(indices) * validation_fraction))
    validation_count = min(validation_count, len(indices) - 1)
    validation_set = set(indices[:validation_count])
    # Hold out up to three complete dialogue documents so SFT validation
    # contains enough independent response pairs to detect overfitting.
    dialogue_indices = [
        index for index, metadata in enumerate(provenance)
        if metadata.get("data_type") == "synthetic_instruction_dialogue"
    ]
    target_dialogue_validation = min(3, max(0, len(dialogue_indices) - 1), validation_count)
    dialogue_validation = validation_set & set(dialogue_indices)
    while len(dialogue_validation) < target_dialogue_validation:
        replacement = next(index for index in dialogue_indices if index not in validation_set)
        displaced = next(index for index in validation_set if index not in set(dialogue_indices))
        validation_set.remove(displaced)
        validation_set.add(replacement)
        dialogue_validation.add(replacement)
    # Never strand all dialogue documents in validation: SFT needs dialogue
    # pairs for optimisation as well as unseen dialogue pairs for evaluation.
    if len(dialogue_indices) >= 2 and len(dialogue_validation) == len(dialogue_indices):
        replacement = next(index for index in indices if index not in validation_set and index not in set(dialogue_indices))
        displaced = next(index for index in dialogue_validation)
        validation_set.remove(displaced)
        validation_set.add(replacement)
    train_files, validation_files, train_meta, validation_meta = [], [], [], []
    for index, (file_path, metadata) in enumerate(zip(files, provenance)):
        if index in validation_set:
            validation_files.append(file_path)
            validation_meta.append({**metadata, "split": "validation"})
        else:
            train_files.append(file_path)
            train_meta.append({**metadata, "split": "train"})
    return train_files, validation_files, train_meta, validation_meta


def train_tokenizer(files, path, vocab_size, tokenizer_type):
    if tokenizer_type == "bpe":
        tokenizer = NOVABPETokenizer.train(files, vocab_size=vocab_size)
    else:
        tokenizer = NOVATokenizer.train(files, max_vocab_size=vocab_size)
    tokenizer.save(path)
    return tokenizer


def load_tokenizer(path):
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("format") == "nova-byte-bpe-v1":
        return NOVABPETokenizer.from_file(path)
    if metadata.get("format") == "nova-word-v1":
        return NOVATokenizer.from_file(path)
    raise ValueError("Unsupported tokenizer format in run directory.")


def write_tokens(files, tokenizer, path):
    bos = tokenizer.token_to_id("<|bos|>")
    eos = tokenizer.token_to_id("<|eos|>")
    if bos is None or eos is None:
        raise ValueError("Tokenizer is missing required BOS/EOS tokens.")
    count = 0
    with path.open("wb") as output:
        for file_path in files:
            text = file_path.read_text(encoding="utf-8")
            ids = [bos, *tokenizer.encode(text), eos]
            if len(ids) > 1:
                np.asarray(ids, dtype="<u4").tofile(output)
                count += len(ids)
    if count == 0:
        raise ValueError(f"No tokens were produced for {path}.")
    return count


def tokenizer_coverage(files, tokenizer):
    total = unknown = 0
    per_document = []
    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        ids = tokenizer.encode(text)
        unknown_count = sum(token_id == tokenizer.unk_id for token_id in ids)
        total += len(ids)
        unknown += unknown_count
        per_document.append({
            "path": file_path.name,
            "token_count": len(ids),
            "unknown_tokens": unknown_count,
            "unknown_rate": round(unknown_count / len(ids), 6) if ids else 0.0,
        })
    return {
        "token_count": total,
        "unknown_tokens": unknown,
        "unknown_rate": round(unknown / total, 6) if total else 0.0,
        "known_token_rate": round(1 - unknown / total, 6) if total else 0.0,
        "documents": per_document,
    }


def batch(data, size, context, device):
    high = len(data) - context - 1
    if high <= 0:
        raise ValueError("A data split is too small for the configured context length.")
    starts = np.random.randint(0, high, size=size)
    x = np.stack([data[i:i + context].astype(np.int64) for i in starts])
    y = np.stack([data[i + 1:i + context + 1].astype(np.int64) for i in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def evaluate(model, data, batch_size, context, device, rounds=20):
    model.eval()
    values = []
    for _ in range(rounds):
        x, y = batch(data, batch_size, context, device)
        logits = model(x)
        values.append(torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        ).item())
    model.train()
    return sum(values) / len(values)


def atomic_torch_save(state, path: Path):
    """Write a checkpoint beside its destination, then atomically replace it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(state, temporary_path)
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_checkpoint(path, model, optimizer, scaler, config, tokenizer_name, step, best, args, corpus_fingerprint, run_fingerprints):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": config.to_dict(),
        "tokenizer": tokenizer_name,
        "step": step,
        "best_validation_loss": best,
        "seed": args.seed,
        "training_args": {"vocab_size": args.vocab_size, "context": args.context, "width": args.width, "layers": args.layers, "heads": args.heads, "batch_size": args.batch_size, "steps": args.steps, "eval_interval": args.eval_interval, "learning_rate": args.learning_rate, "validation_fraction": args.validation_fraction, "seed": args.seed, "deterministic": args.deterministic, "max_unknown_rate": args.max_unknown_rate, "tokenizer_type": args.tokenizer, "device": str(next(model.parameters()).device)},
        "corpus_fingerprint": corpus_fingerprint,
        "run_fingerprints": run_fingerprints,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    atomic_torch_save(state, path)


def main():
    parser = argparse.ArgumentParser(description="Train NOVA-Scratch from random weights.")
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("training/runs/nova-scratch-v0.0.5"))
    parser.add_argument("--vocab-size", type=int, default=12000)
    parser.add_argument("--tokenizer", choices=["word", "bpe"], default="word", help="Tokenizer architecture; changing it requires a fresh run.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=40, help="Total target steps, not additional steps on resume.")
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True, help="Request deterministic PyTorch algorithms where supported.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from this run's last.pt checkpoint.")
    parser.add_argument("--max-unknown-rate", type=float, default=None, help="Optional maximum unknown-token rate across validation documents; abort above this threshold.")
    args = parser.parse_args()

    if min(args.vocab_size, args.context, args.width, args.layers, args.heads,
           args.batch_size, args.steps, args.eval_interval) < 1:
        raise SystemExit("Training dimensions, steps and evaluation interval must be positive.")
    if args.context < 16 or args.width % args.heads:
        raise SystemExit("Use context >= 16 and width divisible by attention heads.")
    try:
        device = select_device(args.device)
    except RuntimeError as exc:
        raise SystemExit(str(exc))

    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume is None and any(args.output.iterdir()):
        raise SystemExit("Output directory is not empty; choose a new versioned run path or use --resume.")
    if args.resume is not None and not args.resume.is_file():
        raise SystemExit(f"Resume checkpoint does not exist: {args.resume}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(args.deterministic, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = args.deterministic
        torch.backends.cudnn.benchmark = not args.deterministic
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    files, provenance = load_manifest(args.manifest, args.corpus)
    try:
        review_gate = validate_corpus_review(provenance)
    except ValueError as exc:
        raise SystemExit(str(exc))
    train_files, validation_files, train_meta, validation_meta = split_documents(
        files, provenance, args.validation_fraction, args.seed
    )
    corpus_fingerprint = hashlib.sha256(json.dumps(
        {"train": train_meta, "validation": validation_meta}, sort_keys=True
    ).encode("utf-8")).hexdigest()
    tokenizer_path = args.output / "tokenizer.json"
    train_tokens_path = args.output / "train_tokens.bin"
    validation_tokens_path = args.output / "validation_tokens.bin"

    if args.resume is None:
        tokenizer = train_tokenizer(train_files, tokenizer_path, args.vocab_size, args.tokenizer)
        train_count = write_tokens(train_files, tokenizer, train_tokens_path)
        validation_count = write_tokens(validation_files, tokenizer, validation_tokens_path)
    else:
        required = [tokenizer_path, train_tokens_path, validation_tokens_path]
        if not all(path.is_file() for path in required):
            raise SystemExit("Resume requires tokenizer.json and both token binary files from the original run.")
        tokenizer = load_tokenizer(tokenizer_path)
        saved_tokenizer_format = json.loads(tokenizer_path.read_text(encoding="utf-8")).get("format")
        expected_tokenizer_format = "nova-byte-bpe-v1" if args.tokenizer == "bpe" else "nova-word-v1"
        if saved_tokenizer_format != expected_tokenizer_format:
            raise SystemExit(
                f"Resume tokenizer mismatch: run contains {saved_tokenizer_format}, "
                f"but --tokenizer={args.tokenizer} requests {expected_tokenizer_format}. "
                "Use the original tokenizer type or start a fresh versioned run."
            )
        train_count = train_tokens_path.stat().st_size // 4
        validation_count = validation_tokens_path.stat().st_size // 4

    train_coverage = tokenizer_coverage(train_files, tokenizer)
    validation_coverage = tokenizer_coverage(validation_files, tokenizer)
    if args.max_unknown_rate is not None:
        if not 0 <= args.max_unknown_rate <= 1:
            raise SystemExit("--max-unknown-rate must be between 0 and 1.")
        if validation_coverage["unknown_rate"] > args.max_unknown_rate:
            raise SystemExit(
                f"Tokenizer coverage gate failed: validation unknown rate "
                f"{validation_coverage['unknown_rate']:.2%} exceeds "
                f"{args.max_unknown_rate:.2%}. Expand or improve the tokenizer vocabulary."
            )
    print(json.dumps({
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "train_unknown_rate": train_coverage["unknown_rate"],
        "validation_unknown_rate": validation_coverage["unknown_rate"],
    }), flush=True)

    minimum_tokens = args.context + 2
    if train_count < minimum_tokens or validation_count < minimum_tokens:
        raise SystemExit(
            "Train and validation splits must each contain at least context+2 tokens. "
            "Add more approved documents or reduce --context."
        )
    train_data = np.memmap(train_tokens_path, dtype="<u4", mode="r")
    validation_data = np.memmap(validation_tokens_path, dtype="<u4", mode="r")

    config = NOVATransformerConfig(
        tokenizer.get_vocab_size(), args.context, args.width, args.layers, args.heads
    )
    run_fingerprints = build_run_fingerprints(
        args.manifest, tokenizer_path, train_tokens_path, validation_tokens_path,
        corpus_fingerprint, args, device,
    )
    model = NOVATransformer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1
    )
    use_cuda = device.type == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    best = math.inf
    start_step = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("corpus_fingerprint") != corpus_fingerprint:
            raise SystemExit("Resume corpus or document split differs from the original run; start a new versioned run.")
        if checkpoint.get("run_fingerprints") != run_fingerprints:
            raise SystemExit(
                "Resume fingerprint mismatch: source manifest, tokenizer, token streams, "
                "training settings or device differ from the original run. Restore exact "
                "original artifacts/settings or start a new versioned run."
            )
        if checkpoint.get("config") != config.to_dict():
            raise SystemExit("Resume config differs from checkpoint config; use the original architecture arguments.")
        saved_args = checkpoint.get("training_args", {})
        for key in ("vocab_size", "context", "width", "layers", "heads", "batch_size",
                    "eval_interval", "learning_rate", "validation_fraction", "seed", "deterministic", "max_unknown_rate", "tokenizer_type"):
            if key in saved_args and saved_args[key] != getattr(args, key):
                raise SystemExit(f"Resume setting {key} differs from the original run.")
        if "device" in saved_args and saved_args["device"] != str(device):
            raise SystemExit("Resume device differs from the original run; use the original device for reproducibility.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
        start_step = int(checkpoint["step"])
        best = float(checkpoint.get("best_validation_loss", math.inf))
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if use_cuda and checkpoint.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        if args.steps <= start_step:
            raise SystemExit(f"--steps ({args.steps}) must be greater than resumed step ({start_step}).")

    history = []
    validation_byte_count = sum(path.stat().st_size for path in validation_files)
    if validation_byte_count <= 0:
        raise SystemExit("Validation documents contain no bytes.")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    for step in range(start_step + 1, args.steps + 1):
        x, y = batch(train_data, args.batch_size, args.context, device)
        optimizer.zero_grad(set_to_none=True)
        amp_context = (torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
                       if use_cuda else nullcontext())
        with amp_context:
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            val = evaluate(model, validation_data, args.batch_size, args.context, device)
            validation_bits_per_byte = (val * validation_count) / (validation_byte_count * math.log(2))
            row = {"step": step, "train_loss": round(loss.item(), 5),
                   "validation_loss": round(val, 5),
                   "validation_bits_per_byte": round(validation_bits_per_byte, 6)}
            history.append(row)
            print(json.dumps(row), flush=True)
            emit_event(args.output, "scratch_pretraining", "evaluation", **row)
            improved = val < best
            if improved:
                best = val
            save_checkpoint(
                args.output / "last.pt", model, optimizer, scaler, config,
                "tokenizer.json", step, best, args, corpus_fingerprint, run_fingerprints,
            )
            if improved:
                save_checkpoint(
                    args.output / "best.pt", model, optimizer, scaler, config,
                    "tokenizer.json", step, best, args, corpus_fingerprint, run_fingerprints,
                )
            registry_path = args.output.parent / "checkpoint-artifact-registry.jsonl"
            for checkpoint_path in (args.output / "last.pt", args.output / "best.pt"):
                if checkpoint_path.is_file():
                    registered = register_checkpoint(checkpoint_path, registry_path, args.output)
                    emit_event(args.output, "scratch_pretraining", "checkpoint_registered",
                               checkpoint=checkpoint_path.name, sha256=registered["sha256"])
            emit_event(args.output, "scratch_pretraining", "checkpoint_saved", step=step,
                       best_validation_loss=best, artifacts=verify_artifacts(args.output))

    elapsed_seconds = round(time.time() - started, 2)
    completed_steps = max(0, args.steps - start_step)
    processed_tokens_estimate = completed_steps * args.batch_size * args.context
    training_performance = {
        "session_wall_seconds": elapsed_seconds,
        "completed_steps_this_session": completed_steps,
        "steps_per_second": round(completed_steps / elapsed_seconds, 4) if elapsed_seconds > 0 else 0.0,
        "estimated_training_tokens_processed": processed_tokens_estimate,
        "estimated_training_tokens_per_second": round(processed_tokens_estimate / elapsed_seconds, 2) if elapsed_seconds > 0 else 0.0,
        "validation_bytes": validation_byte_count,
        "validation_tokens": validation_count,
        "best_validation_bits_per_byte": round((best * validation_count) / (validation_byte_count * math.log(2)), 6),
        "peak_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if use_cuda else None,
        "memory_metric_note": "CUDA allocated memory only; CPU peak RSS is available in best-effort runtime telemetry. This is not total device memory usage.",
        "bits_per_byte_note": "Approximate token-loss normalisation over held-out UTF-8 bytes; compare only matched corpus splits and training configurations.",
    }
    manifest = {
        "model_name": "NOVA-Scratch",
        "version": "0.0.5-research",
        "initialisation": "random",
        "tokenizer": {"type": args.tokenizer, "format": "nova-byte-bpe-v1" if args.tokenizer == "bpe" else "nova-word-v1"},
        "architecture": "decoder-only Transformer",
        "parameters": model.parameter_count(),
        "config": config.to_dict(),
        "token_count": train_count + validation_count,
        "run_fingerprints": run_fingerprints,
        "train_token_count": train_count,
        "validation_token_count": validation_count,
        "validation_byte_count": validation_byte_count,
        "tokenizer_coverage": {
            "train": train_coverage,
            "validation": validation_coverage,
            "max_unknown_rate_gate": args.max_unknown_rate,
        },
        "corpus_review_gate": review_gate,
        "train_documents": train_meta,
        "validation_documents": validation_meta,
        "total_target_steps": args.steps,
        "training_args": {"vocab_size": args.vocab_size, "context": args.context, "width": args.width, "layers": args.layers, "heads": args.heads, "batch_size": args.batch_size, "steps": args.steps, "eval_interval": args.eval_interval, "learning_rate": args.learning_rate, "validation_fraction": args.validation_fraction, "seed": args.seed, "deterministic": args.deterministic, "max_unknown_rate": args.max_unknown_rate, "tokenizer_type": args.tokenizer},
        "best_validation_loss": best,
        "history_this_session": history,
        "elapsed_seconds_this_session": elapsed_seconds,
        "training_performance": training_performance,
        "compute_device": str(device),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "deterministic_algorithms_requested": args.deterministic,
        "hardware": (torch.cuda.get_device_name(device) if device.type == "cuda" else device.type),
        "training_status": "scratch_pretraining_completed",
        "release_status": "not_approved_for_production",
        "limitations": [
            "A small research model is not comparable to a large pretrained assistant.",
            "Validation loss alone does not establish factuality, safety or usefulness.",
            "Review rights, contamination, memorisation and safety before release.",
            "This run starts from random weights and does not modify third-party weights.",
            "Document-level holdout reduces leakage but does not prove that documents are unrelated."
        ],
    }
    (args.output / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    manifest["artifacts"] = verify_artifacts(args.output)
    emit_event(args.output, "scratch_pretraining", "run_completed", step=args.steps,
               best_validation_loss=best, artifacts=manifest["artifacts"])
    (args.output / "corpus_provenance.json").write_text(
        json.dumps({"train": train_meta, "validation": validation_meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved NOVA scratch checkpoint to {args.output}", flush=True)


if __name__ == "__main__":
    main()
