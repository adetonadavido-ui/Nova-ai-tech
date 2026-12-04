"""Retrieve NOVA-authored foundational reference passages without an external API.

The shared index combines NOVA Core knowledge seeds and reviewed reference documents
from the NOVA-Scratch corpus. Synthetic instruction dialogues remain in the SFT
pipeline and are not indexed as shared knowledge. This is a curated reference
collection, not an encyclopaedia or a substitute for current source verification.
"""
import json
import math
import re
from pathlib import Path

from knowledge import chunk_text

BACKEND_ROOT = Path(__file__).resolve().parent
ROOTS = (
    BACKEND_ROOT / "knowledge_seed",
    BACKEND_ROOT.parent / "training" / "corpus" / "texts",
)
CORPUS_ROOT = BACKEND_ROOT.parent / "training" / "corpus"
CORPUS_MANIFEST = CORPUS_ROOT / "corpus_manifest.json"


def _owner_authorized_corpus_paths() -> set[str]:
    """Index reviewed reference documents only; synthetic dialogue stays in the SFT pipeline."""
    try:
        manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    allowed = set()
    for item in manifest.get("documents", []):
        # Dialogue examples are instruction-tuning material, not shared reference knowledge.
        if item.get("data_type") == "synthetic_instruction_dialogue":
            continue
        if item.get("review_status") not in {"project_owner_authorized_research_use", "independently_human_reviewed"}:
            continue
        if item.get("review_status") == "project_owner_authorized_research_use" and item.get("human_reviewed") is not False:
            continue
        if item.get("review_status") == "independently_human_reviewed" and item.get("human_reviewed") is not True:
            continue
        relative = Path(str(item.get("path") or ""))
        if relative.parts and relative.parts[0] == "texts":
            relative = Path(*relative.parts[1:])
        if relative.parts:
            allowed.add(relative.as_posix())
    return allowed
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+-]{1,}", re.I)
STOP_WORDS = {
    "about", "after", "again", "also", "and", "are", "because", "been", "before",
    "being", "between", "can", "could", "does", "each", "from", "have", "into",
    "its", "just", "more", "most", "other", "our", "over", "same", "should",
    "some", "such", "than", "that", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "under", "very", "what", "when", "where",
    "which", "while", "with", "would", "your",
}


def tokens(text: str) -> list[str]:
    return [word.casefold() for word in TOKEN_RE.findall(text) if word.casefold() not in STOP_WORDS]


def load_passages() -> list[dict]:
    passages = []
    allowed_corpus = _owner_authorized_corpus_paths()
    for root in ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            relative_name = path.relative_to(root).as_posix()
            collection = "core" if root.name == "knowledge_seed" else "scratch-corpus"
            if collection == "scratch-corpus" and relative_name not in allowed_corpus:
                continue
            for index, chunk in enumerate(chunk_text(text, chunk_size=1050, overlap=140)):
                passages.append({
                    "chunk_id": f"builtin:{collection}:{path.stem}:{index}",
                    "filename": f"NOVA Core Knowledge / {relative_name}",
                    "chunk_content": chunk,
                    "permission_scope": "shared_core",
                    "collection": collection,
                    "_tokens": tokens(chunk),
                })
    return passages


_PASSAGES = load_passages()


def search_builtin(query: str, limit: int = 5) -> list[dict]:
    query_terms = set(tokens(query))
    if not query_terms or not _PASSAGES:
        return []
    document_frequency = {
        term: sum(1 for passage in _PASSAGES if term in set(passage["_tokens"]))
        for term in query_terms
    }
    average_length = sum(len(item["_tokens"]) for item in _PASSAGES) / max(1, len(_PASSAGES))
    ranked = []
    for passage in _PASSAGES:
        words = passage["_tokens"]
        if not words:
            continue
        counts = {term: words.count(term) for term in query_terms}
        score = 0.0
        for term, frequency in counts.items():
            if not frequency:
                continue
            idf = math.log(1 + (len(_PASSAGES) - document_frequency[term] + 0.5) /
                           (document_frequency[term] + 0.5))
            denominator = frequency + 1.2 * (0.25 + 0.75 * len(words) / max(1, average_length))
            score += idf * (frequency * 2.2) / denominator
        if score > 0:
            ranked.append((score, passage))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [
        {key: value for key, value in passage.items() if key != "_tokens"} | {"match_type": "builtin"}
        for _, passage in ranked[:max(1, min(limit, 10))]
    ]
