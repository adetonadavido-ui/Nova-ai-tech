"""Small, dependency-light word tokenizer for NOVA-Scratch research runs."""
from __future__ import annotations
import json
import re
from pathlib import Path

SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]
TOKEN_PATTERN = re.compile(r"<\|[^|]+\|>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", re.UNICODE)


class NOVATokenizer:
    def __init__(self, vocab):
        self.vocab = {str(k): int(v) for k, v in vocab.items()}
        self.inverse = {value: key for key, value in self.vocab.items()}
        self.unk_id = self.vocab["<|unk|>"]

    @classmethod
    def train(cls, files, max_vocab_size=12000):
        counts = {}
        for path in files:
            text = Path(path).read_text(encoding="utf-8")
            for token in TOKEN_PATTERN.findall(text):
                counts[token] = counts.get(token, 0) + 1
        vocab = {token: index for index, token in enumerate(SPECIAL)}
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        for token, _ in ranked:
            if token not in vocab:
                if len(vocab) >= max_vocab_size:
                    break
                vocab[token] = len(vocab)
        return cls(vocab)

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "nova-word-v1":
            raise ValueError("Unsupported NOVA tokenizer format.")
        return cls(data["vocab"])

    def save(self, path):
        Path(path).write_text(json.dumps({
            "format": "nova-word-v1",
            "tokenizer_type": "word-level research tokenizer",
            "vocab": self.vocab,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def encode(self, text):
        return [self.vocab.get(token, self.unk_id) for token in TOKEN_PATTERN.findall(text)]

    def decode(self, ids):
        tokens = [self.inverse.get(int(index), "<|unk|>") for index in ids]
        text = " ".join(tokens)
        for punctuation in [",", ".", ";", ":", "!", "?", ")", "]", "}"]:
            text = text.replace(" " + punctuation, punctuation)
        for opening in ["(", "[", "{"]:
            text = text.replace(opening + " ", opening)
        return text

    def token_to_id(self, token):
        return self.vocab.get(token)

    def get_vocab_size(self):
        return len(self.vocab)
