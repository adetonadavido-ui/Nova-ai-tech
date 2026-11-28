"""Pretrain NOVA's small language model from random initial weights.

Requires a CUDA GPU and a reviewed corpus_manifest.json. This is a research
runner, not a production foundation-model training claim.
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, struct, time
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from nova_transformer import NOVATransformer, NOVATransformerConfig

SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]

def load_manifest(path: Path, root: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    docs = obj.get("documents") if isinstance(obj, dict) else None
    if not isinstance(docs, list) or not docs:
        raise ValueError("Manifest needs a non-empty documents list.")
    files, provenance = [], []
    root = root.resolve()
    for index, item in enumerate(docs, 1):
        if not isinstance(item, dict) or item.get("consent") is not True:
            raise ValueError(f"Document {index} must explicitly set consent=true.")
        if not str(item.get("source") or "").strip() or not str(item.get("license") or "").strip():
            raise ValueError(f"Document {index} needs source and licence/ownership basis.")
        path = (root / str(item.get("path") or "")).resolve()
        if root not in path.parents or not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            raise ValueError(f"Document {index} must be an existing .txt/.md file inside the corpus directory.")
        files.append(path)
        provenance.append({
            "path": str(path.relative_to(root)), "source": item["source"],
            "license": item["license"], "consent": True,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return files, provenance

def train_tokenizer(files, path, vocab_size):
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train([str(p) for p in files], trainer)
    tokenizer.save(str(path))
    return tokenizer

def write_tokens(files, tokenizer, path):
    bos, eos, count = tokenizer.token_to_id("<|bos|>"), tokenizer.token_to_id("<|eos|>"), 0
    with path.open("wb") as output:
        for file in files:
            with file.open("r", encoding="utf-8", errors="replace") as source:
                for line in source:
                    ids = [bos, *tokenizer.encode(line).ids, eos]
                    output.write(struct.pack(f"<{len(ids)}I", *ids))
                    count += len(ids)
    return count

def batch(data, split, size, context, device, validation=False):
    low = split if validation else 0
    high = len(data) - context - 1 if validation else split - context - 1
    if high <= low:
        raise ValueError("Corpus too small for this context length and validation split.")
    starts = np.random.randint(low, high, size=size)
    x = np.stack([data[i:i+context].astype(np.int64) for i in starts])
    y = np.stack([data[i+1:i+context+1].astype(np.int64) for i in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

@torch.no_grad()
def evaluate(model, data, split, size, context, device, rounds=20):
    model.eval()
    values = []
    for _ in range(rounds):
        x, y = batch(data, split, size, context, device, True)
        logits = model(x)
        values.append(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item())
    model.train()
    return sum(values) / len(values)

def main():
    p = argparse.ArgumentParser(description="Train NOVA from random weights.")
    p.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    p.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    p.add_argument("--output", type=Path, default=Path("training/runs/nova-scratch-v0"))
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Output directory is not empty; choose a new versioned run path.")
    if min(args.vocab_size, args.context, args.width, args.layers, args.heads, args.batch_size, args.steps) < 1:
        raise SystemExit("Training dimensions must be positive.")
    if args.context < 64 or args.width % args.heads:
        raise SystemExit("Use context >= 64 and width divisible by attention heads.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required. No silent phone/CPU fallback is provided.")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    files, provenance = load_manifest(args.manifest, args.corpus)
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = train_tokenizer(files, args.output / "tokenizer.json", args.vocab_size)
    token_file = args.output / "corpus_tokens.bin"
    token_count = write_tokens(files, tokenizer, token_file)
    if token_count < args.context * 20:
        raise SystemExit("Corpus too small. Add substantially more licensed text.")
    data = np.memmap(token_file, dtype=np.uint32, mode="r")
    split = int(len(data) * 0.95)
    config = NOVATransformerConfig(tokenizer.get_vocab_size(), args.context, args.width, args.layers, args.heads)
    model = NOVATransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1)
    use_bf16 = torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    best = math.inf
    history = []
    started = time.time()
    for step in range(1, args.steps + 1):
        x, y = batch(data, split, args.batch_size, args.context, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            val = evaluate(model, data, split, args.batch_size, args.context, device)
            row = {"step": step, "train_loss": round(loss.item(), 5), "validation_loss": round(val, 5)}
            history.append(row); print(json.dumps(row))
            state = {"model_state_dict": model.state_dict(), "config": config.to_dict(),
                     "tokenizer": "tokenizer.json", "step": step, "validation_loss": val}
            torch.save(state, args.output / "last.pt")
            if val < best:
                best = val; torch.save(state, args.output / "best.pt")
    manifest = {
        "model_name": "NOVA-Scratch", "version": "0.0.1-research",
        "initialisation": "random", "architecture": "decoder-only Transformer",
        "parameters": model.parameter_count(), "config": config.to_dict(),
        "token_count": token_count, "corpus_documents": provenance,
        "steps": args.steps, "best_validation_loss": best, "history": history,
        "elapsed_seconds": round(time.time()-started, 2),
        "gpu": torch.cuda.get_device_name(0),
        "training_status": "scratch_pretraining_completed",
        "release_status": "not_approved_for_production",
        "limitations": [
            "A small research model is not comparable to a large pretrained assistant.",
            "Validation loss alone does not establish factuality, safety or usefulness.",
            "Review rights, contamination, memorisation and safety before release.",
            "This run starts from random weights and does not modify third-party weights."
        ]
    }
    (args.output / "training_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    (args.output / "corpus_provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print(f"Saved NOVA scratch checkpoint to {args.output}")

if __name__ == "__main__":
    main()
