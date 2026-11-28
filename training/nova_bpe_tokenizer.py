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
        self.special_to_id = {token: i for i, token in enumerate(SPECIAL)}
        self.byte_to_id = {bytes([value]): len(SPECIAL) + value for value in range(256)}
        self.merge_to_id = {}
        self.id_to_piece = {i: token for token, i in self.special_to_id.items()}
        self.id_to_piece.update({i: piece for piece, i in self.byte_to_id.items()})
        self.merges = []
        self.pair_ranks = {}
        for raw_pair in merges:
            if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
                raise ValueError("Each BPE merge must contain exactly two hexadecimal pieces.")
            try:
                left, right = bytes.fromhex(raw_pair[0]), bytes.fromhex(raw_pair[1])
            except (TypeError, ValueError) as exc:
                raise ValueError("BPE merge pieces must be valid hexadecimal byte strings.") from exc
            if not left or not right:
                raise ValueError("BPE merge pieces cannot be empty.")
            known = set(self.id_to_piece.values())
            if left not in known or right not in known:
                raise ValueError("BPE merges must reference base bytes or pieces created by earlier merges.")
            pair = (left, right)
            if pair in self.pair_ranks:
                raise ValueError("Duplicate BPE merge pair.")
            self.pair_ranks[pair] = len(self.merges)
            self.merges.append(pair)
            piece = left + right
            # Multiple merge paths can yield the same byte string. Reuse its
            # existing ID so the model vocabulary remains contiguous.
            if piece not in self.merge_to_id and piece not in self.byte_to_id:
                token_id = len(self.id_to_piece)
                self.merge_to_id[piece] = token_id
                self.id_to_piece[token_id] = piece
            elif piece in self.byte_to_id:
                self.merge_to_id[piece] = self.byte_to_id[piece]
            else:
                self.merge_to_id[piece] = self.merge_to_id[piece]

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
                if part and part not in SPECIAL:
                    sequences.append([bytes([value]) for value in part.encode("utf-8")])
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
            best_pair = min(pair for pair, count in counts.items() if count == best_count)
            merges.append((best_pair[0].hex(), best_pair[1].hex()))
            merged = best_pair[0] + best_pair[1]
            updated = []
            for sequence in sequences:
                out, index = [], 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == best_pair:
                        out.append(merged)
                        index += 2
                    else:
                        out.append(sequence[index])
                        index += 1
                updated.append(out)
            sequences = updated
        return cls(merges)

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != cls.FORMAT:
            raise ValueError("Unsupported NOVA tokenizer format.")
        if data.get("special_tokens") != SPECIAL or data.get("base_byte_count") != 256:
            raise ValueError("Tokenizer special-token or base-byte metadata is incompatible.")
        merges = data.get("merges")
        if not isinstance(merges, list):
            raise ValueError("Tokenizer merges must be a list.")
        return cls(merges)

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
        return [self.merge_to_id[piece] if piece in self.merge_to_id else self.byte_to_id[piece]
                for piece in sequence]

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
            piece = self.id_to_piece.get(int(value), self.id_to_piece[self.unk_id])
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
        return len(self.id_to_piece)
