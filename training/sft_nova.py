"""Assistant-span supervised fine-tuning for NOVA-Scratch research checkpoints."""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F

from nova_bpe_tokenizer import NOVABPETokenizer
from nova_tokenizer import NOVATokenizer
from nova_transformer import NOVATransformer, NOVATransformerConfig
from corpus_review_gate import load_reviewed_dialogue_paths, validate_reviewed_dialogue_record
from corpus_text_cleaner import clean_corpus_text

PAIR_PATTERN = re.compile(
    r"<\|user\|>\s*(.*?)\s*<\|assistant\|>\s*(.*?)(?=\s*<\|user\|>|\Z)",
    re.DOTALL,
)


def read_pairs(paths):
    pairs = []
    for path in paths:
        text = clean_corpus_text(Path(path).read_text(encoding="utf-8")).text
        for match in PAIR_PATTERN.finditer(text):
            question, answer = match.group(1).strip(), match.group(2).strip()
            if question and answer:
                pairs.append({"question": question, "answer": answer, "source": str(path)})
    return pairs


def load_split(provenance, key, corpus):
    return load_reviewed_dialogue_paths(provenance, key, corpus)


def encode_pair(pair, tokenizer, context_length):
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    pad_id = tokenizer.token_to_id("<|pad|>")
    if None in (bos_id, eos_id, pad_id):
        raise ValueError("Tokenizer is missing BOS, EOS or PAD.")
    prefix = [bos_id] + tokenizer.encode(
        f"<|user|>\n{pair['question']}\n<|assistant|>\n"
    )
    answer = tokenizer.encode(pair["answer"])
    # Keep a bounded response and reserve enough context for the role marker
    # and the end-of-sequence target.
    response_limit = max(8, context_length // 2)
    answer = answer[: response_limit - 1] + [eos_id]
    prefix_limit = context_length - len(answer)
    if prefix_limit < 2:
        raise ValueError("Context is too small for a supervised response.")
    prefix = prefix[-prefix_limit:]
    sequence = prefix + answer
    inputs = sequence[:-1]
    targets = sequence[1:]
    mask = [0.0] * (len(prefix) - 1) + [1.0] * len(answer)
    if len(inputs) > context_length or len(targets) != len(mask):
        raise ValueError("Encoded SFT example exceeds the context window.")
    padding = context_length - len(inputs)
    inputs += [pad_id] * padding
    targets += [pad_id] * padding
    mask += [0.0] * padding
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(mask, dtype=torch.float32),
    )


def masked_loss(model, batch, device):
    inputs = torch.stack([row[0] for row in batch]).to(device)
    targets = torch.stack([row[1] for row in batch]).to(device)
    masks = torch.stack([row[2] for row in batch]).to(device)
    logits = model(inputs)
    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    return (losses * masks).sum() / masks.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model, examples, batch_size, device):
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    supervised_tokens = 0.0
    try:
        for start in range(0, len(examples), batch_size):
            batch_rows = examples[start:start + batch_size]
            loss = masked_loss(model, batch_rows, device)
            token_count = float(torch.stack([row[2] for row in batch_rows]).sum().item())
            weighted_loss += float(loss.item()) * token_count
            supervised_tokens += token_count
    finally:
        model.train(was_training)
    if supervised_tokens <= 0:
        raise ValueError("SFT validation contains no supervised assistant tokens.")
    return weighted_loss / supervised_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="Separate SFT output directory; base checkpoint is never overwritten.")
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-training-pairs", type=int, default=24)
    parser.add_argument("--min-validation-pairs", type=int, default=4)
    args = parser.parse_args()
    if min(args.steps, args.eval_interval, args.batch_size) < 1 or args.learning_rate <= 0:
        raise SystemExit("SFT steps, interval, batch size and learning rate must be positive.")

    checkpoint_path = args.checkpoint.resolve()
    run_dir = checkpoint_path.parent
    output_dir = (args.output or (run_dir / "sft")).resolve()
    provenance_path = run_dir / "corpus_provenance.json"
    tokenizer_path = run_dir / "tokenizer.json"
    if output_dir == run_dir:
        raise SystemExit("SFT output must be separate; refusing to overwrite pretraining artifacts.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"SFT output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint_path.is_file() or not provenance_path.is_file() or not tokenizer_path.is_file():
        raise SystemExit("Checkpoint, corpus_provenance.json and tokenizer.json are required.")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = NOVATransformerConfig(**state["config"])
    metadata = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if metadata.get("format") == "nova-byte-bpe-v1":
        tokenizer = NOVABPETokenizer.from_file(tokenizer_path)
    elif metadata.get("format") == "nova-word-v1":
        tokenizer = NOVATokenizer.from_file(tokenizer_path)
    else:
        raise SystemExit("Unsupported tokenizer format.")
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise SystemExit("Checkpoint/tokenizer vocabulary mismatch.")

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    train_paths = load_split(provenance, "train", args.corpus)
    validation_paths = load_split(provenance, "validation", args.corpus)
    train_pairs = read_pairs(train_paths)
    validation_pairs = read_pairs(validation_paths)
    if len(train_pairs) < args.min_training_pairs or len(validation_pairs) < args.min_validation_pairs:
        raise SystemExit(
            f"Insufficient supervised data: require at least {args.min_training_pairs} training "
            f"and {args.min_validation_pairs} held-out validation pairs; "
            f"found train={len(train_pairs)}, validation={len(validation_pairs)}. "
            "Expand the reviewed dialogue corpus instead of overfitting a tiny sample."
        )

    train_examples = [encode_pair(pair, tokenizer, config.context_length) for pair in train_pairs]
    validation_examples = [
        encode_pair(pair, tokenizer, config.context_length) for pair in validation_pairs
    ]
    device = torch.device("cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = NOVATransformer(config)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.01
    )
    initial_validation_loss = evaluate(model, validation_examples, args.batch_size, device)
    best_validation_loss = initial_validation_loss
    best_step = 0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    history = []

    for step in range(1, args.steps + 1):
        batch = [random.choice(train_examples) for _ in range(args.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        loss = masked_loss(model, batch, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            validation_loss = evaluate(model, validation_examples, args.batch_size, device)
            row = {
                "step": step,
                "train_response_loss": round(float(loss.item()), 5),
                "validation_response_loss": round(validation_loss, 5),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_step = step
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    last_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    sft_metadata = {
        "status": "assistant_span_supervised_finetuning_completed",
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "training_dialogue_pairs": len(train_pairs),
        "validation_dialogue_pairs": len(validation_pairs),
        "initial_validation_response_loss": initial_validation_loss,
        "best_validation_response_loss": best_validation_loss,
        "best_step": best_step,
        "history": history,
        "base_checkpoint": str(checkpoint_path),
        "objective": "cross-entropy only on assistant response tokens and EOS; user prompt tokens are masked",
    }
    best_checkpoint = dict(state)
    best_checkpoint["model_state_dict"] = best_state
    best_checkpoint["sft"] = sft_metadata
    last_checkpoint = dict(state)
    last_checkpoint["model_state_dict"] = last_state_dict
    last_checkpoint["sft"] = sft_metadata
    shutil.copy2(tokenizer_path, output_dir / "tokenizer.json")
    shutil.copy2(provenance_path, output_dir / "corpus_provenance.json")
    torch.save(best_checkpoint, output_dir / "best.pt")
    torch.save(last_checkpoint, output_dir / "last.pt")
    report = {
        "status": "sft_completed",
        "base_checkpoint": str(checkpoint_path),
        "base_checkpoint_preserved": True,
        "output_directory": str(output_dir),
        "final_checkpoint": str(output_dir / "best.pt"),
        "training_dialogue_pairs": len(train_pairs),
        "validation_dialogue_pairs": len(validation_pairs),
        "initial_validation_response_loss": initial_validation_loss,
        "best_validation_response_loss": best_validation_loss,
        "best_step": best_step,
        "steps_requested": args.steps,
    }
    (output_dir / "sft-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
