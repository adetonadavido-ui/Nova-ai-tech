"""Deterministic byte-level BPE tokenizer owned by NOVA-Scratch.

The format is deliberately separate from nova-word-v1. Existing word-tokenizer
checkpoints remain compatible only with their original tokenizer.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]
SPECIAL_PATTERN = re.compile("(" + "|".join(re.escape(x) for x in sorted(SPECIAL, key=len, reverse=True)) + ")")

class NOVABPETokenizer:
    FORMAT = "nova-byte-bpe-v1"

    def __init__(self, merges):
        self.merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in merges]
        self.special_to_id = {token: i for i, token in enumerate(SPECIAL)}
        self.byte_to_id = {bytes([value]): len(SPECIAL) + value for value in range(256)}
        self.merge_to_id = {}
        self.id_to_piece = {i: token for token, i in self.special_to_id.items()}
        self.id_to_piece.update({i: piece for piece, i in self.byte_to_id.items()})
        for index, (left, right) in enumerate(self.merges):
            piece = left + right
            token_id = len(SPECIAL) + 256 + index
            self.merge_to_id[piece] = token_id
            self.id_to_piece[token_id] = piece
        self.pair_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.unk_id = self.special_to_id["<|unk|>"]

    @classmethod
    def train(cls, files, vocab_size=2000, min_frequency=2):
        if vocab_size < len(SPECIAL) + 256:
            raise ValueError(f"vocab_size must be at least {len(SPECIAL) + 256}.")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2.")
        sequences = []
        for path in files:
            text = Path(path).read_text(encoding="utf-8")
            for part in SPECIAL_PATTERN.split(text):
                if not part:
                    continue
                if part in SPECIAL:
                    continue
                sequences.append(list(part.encode("utf-8")))
        merges = []
        max_merges = vocab_size - len(SPECIAL) - 256
        for _ in range(max_merges):
            counts = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            best_count = max(counts.values())
            if best_count < min_frequency:
                break
            # Stable tie-break makes training reproducible across runs.
            best_pair = min(pair for pair, count in counts.items() if count == best_count)
            left, right = best_pair
            merges.append((bytes([left]), bytes([right])) if not merges else cls._pair_bytes(best_pair, sequences))
            merged = left + right
            updated = []
            for sequence in sequences:
                out, i = [], 0
                while i < len(sequence):
                    if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == best_pair:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(sequence[i])
                        i += 1
                updated.append(out)
            sequences = updated
        return cls([(a.hex(), b.hex()) for a, b in merges])

    @staticmethod
    def _pair_bytes(pair, sequences):
        # Recover the byte strings represented by the selected pair.
        left_id, right_id = pair
        lookup = {}
        for sequence in sequences:
            for piece in sequence:
                lookup.setdefault(id(piece), piece)
        # BPE training symbols are bytes initially and bytes objects after merges.
        # Pair keys are the actual symbols, so callers use this helper only for
        # the integer-pair case retained for backward clarity.
        return bytes([left_id]), bytes([right_id])

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != cls.FORMAT:
            raise ValueError("Unsupported NOVA tokenizer format.")
        return cls(data["merges"])

    def save(self, path):
        Path(path).write_text(json.dumps({
            "format": self.FORMAT,
            "tokenizer_type": "byte-level BPE",
            "special_tokens": SPECIAL,
            "base_byte_count": 256,
            "merges": [[a.hex(), b.hex()] for a, b in self.merges],
        }, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    def _encode_bytes(self, raw):
        sequence = [bytes([value]) for value in raw]
        while len(sequence) > 1:
            candidates = [(self.pair_ranks[(sequence[i], sequence[i + 1])], i)
                          for i in range(len(sequence) - 1)
                          if (sequence[i], sequence[i + 1]) in self.pair_ranks]
            if not candidates:
                break
            _, index = min(candidates)
            sequence[index:index + 2] = [sequence[index] + sequence[index + 1]]
        return [self.merge_to_id.get(piece, self.byte_to_id[piece]) for piece in sequence]

    def encode(self, text):
        ids = []
        for part in SPECIAL_PATTERN.split(text):
            if not part:
                continue
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
            else:
                ids.extend(self._encode_bytes(part.encode("utf-8")))
        return ids

    def decode(self, ids):
        raw = bytearray()
        output = []
        for value in ids:
            piece = self.id_to_piece.get(int(value))
            if piece is None:
                piece = self.id_to_piece[self.unk_id]
            if isinstance(piece, str):
                output.append(bytes(raw).decode("utf-8", errors="replace"))
                raw.clear()
                output.append(piece)
            else:
                raw.extend(piece)
        output.append(bytes(raw).decode("utf-8", errors="replace"))
        return "".join(output)

    def token_to_id(self, token):
        return self.special_to_id.get(token)

    def get_vocab_size(self):
        return len(self.special_to_id) + 256 + len(self.merges)
