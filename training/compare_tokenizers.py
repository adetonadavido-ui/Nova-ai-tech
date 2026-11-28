"""Compare NOVA word-level and byte-BPE tokenizer coverage/sequence length."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from nova_tokenizer import NOVATokenizer
from nova_bpe_tokenizer import NOVABPETokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    files = [args.corpus / item["path"] for item in manifest["documents"]]
    word = NOVATokenizer.train(files)
    bpe = NOVABPETokenizer.train(files, vocab_size=args.vocab_size)
    total_words = unknown_words = total_bpe = 0
    per_doc = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        word_ids = word.encode(text)
        bpe_ids = bpe.encode(text)
        unknown = sum(token == word.unk_id for token in word_ids)
        total_words += len(word_ids)
        unknown_words += unknown
        total_bpe += len(bpe_ids)
        per_doc.append({
            "path": path.name,
            "word_tokens": len(word_ids),
            "word_unknown_rate": round(unknown / len(word_ids), 6) if word_ids else 0,
            "bpe_tokens": len(bpe_ids),
            "bpe_unknown_tokens": sum(token == bpe.unk_id for token in bpe_ids),
        })
    report = {
        "word_tokenizer": {
            "format": "nova-word-v1", "vocab_size": word.get_vocab_size(),
            "token_count": total_words,
            "unknown_rate": round(unknown_words / total_words, 6) if total_words else 0,
        },
        "byte_bpe_tokenizer": {
            "format": "nova-byte-bpe-v1", "vocab_size": bpe.get_vocab_size(),
            "token_count": total_bpe, "unknown_rate": 0.0,
            "relative_sequence_length": round(total_bpe / total_words, 6) if total_words else None,
        },
        "documents": per_doc,
        "note": "Zero unknowns come from byte fallback; this does not prove better model quality. Compare sequence length, throughput, and held-out loss before selecting a tokenizer."
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
