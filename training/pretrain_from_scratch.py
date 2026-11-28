"""Pretrain NOVA-Scratch from random weights with document-level holdout.

Uses NOVA Portable Compute to train on detected CUDA, Apple MPS, or CPU hardware.
CPU is suitable only for small research experiments, not large-model training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from contextlib import nullcontext

from nova_transformer import NOVATransformer, NOVATransformerConfig
from nova_tokenizer import NOVATokenizer
from compute_engine import select_device

SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]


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
            "consent": True,
            "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        })
    return files, provenance


def split_documents(files, provenance, validation_fraction, seed):
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("Validation fraction must be between 0.05 and 0.40.")
    indices = list(range(len(files)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, round(len(indices) * validation_fraction))
    validation_count = min(validation_count, len(indices) - 1)
    validation_set = set(indices[:validation_count])
    train_files, validation_files, train_meta, validation_meta = [], [], [], []
    for index, (file_path, metadata) in enumerate(zip(files, provenance)):
        if index in validation_set:
            validation_files.append(file_path)
            validation_meta.append({**metadata, "split": "validation"})
        else:
            train_files.append(file_path)
            train_meta.append({**metadata, "split": "train"})
    return train_files, validation_files, train_meta, validation_meta


def train_tokenizer(files, path, vocab_size):
    tokenizer = NOVATokenizer.train(files, max_vocab_size=vocab_size)
    tokenizer.save(path)
    return tokenizer

"""Pretrain NOVA-Scratch from random weights with document-level holdout.

Requires a reviewed corpus manifest and a CUDA GPU. This is a small research
runner, not a production foundation-model training claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from contextlib import nullcontext

from nova_transformer import NOVATransformer, NOVATransformerConfig
from nova_tokenizer import NOVATokenizer
from compute_engine import select_device

SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]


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
            "consent": True,
            "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        })
    return files, provenance


def split_documents(files, provenance, validation_fraction, seed):
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("Validation fraction must be between 0.05 and 0.40.")
    indices = list(range(len(files)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, round(len(indices) * validation_fraction))
    validation_count = min(validation_count, len(indices) - 1)
    validation_set = set(indices[:validation_count])
    train_files, validation_files, train_meta, validation_meta = [], [], [], []
    for index, (file_path, metadata) in enumerate(zip(files, provenance)):
        if index in validation_set:
            validation_files.append(file_path)
            validation_meta.append({**metadata, "split": "validation"})
        else:
            train_files.append(file_path)
            train_meta.append({**metadata, "split": "train"})
    return train_files, validation_files, train_meta, validation_meta


def train_tokenizer(files, path, vocab_size):
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    # Crucially, validation documents are never used to fit the tokenizer.
    tokenizer.train([str(p) for p in files], trainer)
    tokenizer.save(str(path))
    return tokenizer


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


def save_checkpoint(path, model, optimizer, scaler, config, tokenizer_name, step, best, args, corpus_fingerprint):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": config.to_dict(),
        "tokenizer": tokenizer_name,
        "step": step,
        "best_validation_loss": best,
        "seed": args.seed,
        "corpus_fingerprint": corpus_fingerprint,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(state, path)


def main():
    parser = argparse.ArgumentParser(description="Train NOVA-Scratch from random weights.")
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("training/runs/nova-scratch-v0"))
    parser.add_argument("--vocab-size", type=int, default=12000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2000, help="Total target steps, not additional steps on resume.")
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None, help="Resume from this run's last.pt checkpoint.")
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
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    files, provenance = load_manifest(args.manifest, args.corpus)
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
        tokenizer = train_tokenizer(train_files, tokenizer_path, args.vocab_size)
        train_count = write_tokens(train_files, tokenizer, train_tokens_path)
        validation_count = write_tokens(validation_files, tokenizer, validation_tokens_path)
    else:
        required = [tokenizer_path, train_tokens_path, validation_tokens_path]
        if not all(path.is_file() for path in required):
            raise SystemExit("Resume requires tokenizer.json and both token binary files from the original run.")
        tokenizer = NOVATokenizer.from_file(tokenizer_path)
        train_count = train_tokens_path.stat().st_size // 4
        validation_count = validation_tokens_path.stat().st_size // 4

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
        if checkpoint.get("config") != config.to_dict():
            raise SystemExit("Resume config differs from checkpoint config; use the original architecture arguments.")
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
            row = {"step": step, "train_loss": round(loss.item(), 5),
                   "validation_loss": round(val, 5)}
            history.append(row)
            print(json.dumps(row), flush=True)
            if val < best:
                best = val
            save_checkpoint(
                args.output / "last.pt", model, optimizer, scaler, config,
                "tokenizer.json", step, best, args, corpus_fingerprint,
            )
            if val <= best:
                save_checkpoint(
                    args.output / "best.pt", model, optimizer, scaler, config,
                    "tokenizer.json", step, best, args, corpus_fingerprint,
                )

    manifest = {
        "model_name": "NOVA-Scratch",
        "version": "0.0.2-research",
        "initialisation": "random",
        "architecture": "decoder-only Transformer",
        "parameters": model.parameter_count(),
        "config": config.to_dict(),
        "token_count": train_count + validation_count,
        "train_token_count": train_count,
        "validation_token_count": validation_count,
        "train_documents": train_meta,
        "validation_documents": validation_meta,
        "total_target_steps": args.steps,
        "best_validation_loss": best,
        "history_this_session": history,
        "elapsed_seconds_this_session": round(time.time() - started, 2),
        "compute_device": str(device),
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
    (args.output / "corpus_provenance.json").write_text(
        json.dumps({"train": train_meta, "validation": validation_meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved NOVA scratch checkpoint to {args.output}", flush=True)


if __name__ == "__main__":
    main()
