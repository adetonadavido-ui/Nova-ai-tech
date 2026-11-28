"""Compare NOVA word-level and byte-BPE tokenizers on a document holdout."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from nova_tokenizer import NOVATokenizer
from nova_bpe_tokenizer import NOVABPETokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not 0.05 <= args.validation_fraction <= 0.4:
        raise SystemExit("--validation-fraction must be between 0.05 and 0.40.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    files = [args.corpus / item["path"] for item in manifest["documents"]]
    if len(files) < 2 or any(not path.is_file() for path in files):
        raise SystemExit("Manifest must contain at least two existing corpus documents.")
    indices = list(range(len(files)))
    random.Random(args.seed).shuffle(indices)
    validation_count = min(max(1, round(len(indices) * args.validation_fraction)), len(indices) - 1)
    validation_indices = set(indices[:validation_count])
    train_files = [path for i, path in enumerate(files) if i not in validation_indices]
    validation_files = [path for i, path in enumerate(files) if i in validation_indices]
    # Keep both tokenizers at the same requested vocabulary ceiling so their
    # sequence-length and unknown-token measurements are meaningfully comparable.
    word = NOVATokenizer.train(train_files, max_vocab_size=args.vocab_size)
    bpe = NOVABPETokenizer.train(train_files, vocab_size=args.vocab_size)

    def measure(paths, tokenizer, word_level):
        total = unknown = 0
        for path in paths:
            ids = tokenizer.encode(path.read_text(encoding="utf-8"))
            total += len(ids)
            if word_level:
                unknown += sum(token == tokenizer.unk_id for token in ids)
        return {
            "documents": len(paths), "token_count": total,
            "unknown_tokens": unknown,
            "unknown_rate": round(unknown / total, 6) if total else 0.0,
        }

    report = {
        "split": {"seed": args.seed, "validation_fraction": args.validation_fraction,
                  "train_documents": len(train_files), "validation_documents": len(validation_files)},
        "vocabulary_budget": {"requested_max_size_for_each_tokenizer": args.vocab_size},
        "word_tokenizer": {
            "format": "nova-word-v1", "vocab_size": word.get_vocab_size(),
            "train": measure(train_files, word, True),
            "validation": measure(validation_files, word, True),
        },
        "byte_bpe_tokenizer": {
            "format": "nova-byte-bpe-v1", "vocab_size": bpe.get_vocab_size(),
            "train": measure(train_files, bpe, False),
            "validation": measure(validation_files, bpe, False),
            "unknown_rate": 0.0,
        },
        "note": "BPE byte fallback guarantees coverage for valid Unicode text. It does not prove better model quality. Compare sequence length, throughput, and held-out loss before selecting a tokenizer."
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
