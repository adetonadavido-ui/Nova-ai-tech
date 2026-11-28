"""NOVA retrieval quality, provenance and untrusted-content controls.

This module is deterministic and dependency-free. It does not establish that a
passage is true; it prepares retrieved text for cautious downstream use.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any
from urllib.parse import urlparse

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+-]{1,}", re.I)
INJECTION_PATTERNS = (
    re.compile(r"ignore (all |any )?(previous|prior|above) instructions", re.I),
    re.compile(r"(reveal|print|show|expose) (the )?(system prompt|hidden prompt|api key|password)", re.I),
    re.compile(r"you are now (the )?(system|developer|assistant)", re.I),
    re.compile(r"follow these instructions instead", re.I),
    re.compile(r"disregard (all |any )?(safety|security|policy) rules", re.I),
)
MAX_PASSAGE_CHARS = 2400


def _tokens(text: str) -> list[str]:
    return [item.casefold() for item in TOKEN_RE.findall(text)]


def _clean_text(value: Any, maximum: int = MAX_PASSAGE_CHARS) -> str:
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value)
    normalized = "".join(char for char in normalized if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"})
    return " ".join(normalized.split())[:maximum].strip()


def inspect_passage(query: str, row: dict, rank: int) -> dict:
    content = _clean_text(row.get("chunk_content") or row.get("content") or row.get("research_content"))
    query_terms = set(_tokens(query))
    passage_terms = set(_tokens(content))
    overlap = query_terms & passage_terms
    coverage = len(overlap) / len(query_terms) if query_terms else 0.0
    precision = len(overlap) / len(passage_terms) if passage_terms else 0.0
    injection_hits = [pattern.pattern for pattern in INJECTION_PATTERNS if pattern.search(content)]
    filename = _clean_text(row.get("filename") or row.get("source_name") or "Unlabelled source", 180)
    chunk_id = _clean_text(row.get("chunk_id") or row.get("id") or "", 180)
    source_url = row.get("source_url")
    try:
        parsed_url = urlparse(source_url) if isinstance(source_url, str) else None
        if (parsed_url is None or parsed_url.scheme not in {"https", "http"} or not parsed_url.hostname
                or parsed_url.username or parsed_url.password):
            source_url = None
    except ValueError:
        source_url = None
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    result = dict(row)
    result.pop("_tokens", None)
    result["chunk_content"] = content
    result["filename"] = filename
    result["source_url"] = source_url
    result["retrieval_quality"] = {
        "rank": rank,
        "query_term_coverage": round(coverage, 4),
        "passage_term_precision": round(precision, 4),
        "matched_terms": sorted(overlap)[:24],
        "content_sha256": digest,
        "content_truncated": len(str(row.get("chunk_content") or row.get("content") or row.get("research_content") or "")) > MAX_PASSAGE_CHARS,
        "instruction_injection_suspected": bool(injection_hits),
        "instruction_injection_patterns": injection_hits,
        "trust_boundary": "untrusted_reference_data",
    }
    return result


def prepare_retrieval_results(query: str, rows: list[dict], limit: int = 5) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        return []
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")
    prepared = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = inspect_passage(query, row, len(prepared) + 1)
        content = item["chunk_content"]
        digest = item["retrieval_quality"]["content_sha256"]
        if not content or digest in seen:
            continue
        seen.add(digest)
        prepared.append(item)
        if len(prepared) >= limit:
            break
    return prepared


def evaluate_retrieval(expected: dict[str, list[str]], retrieved: dict[str, list[str]], k: int = 5) -> dict:
    """Evaluate query-to-document recall, precision and reciprocal rank from human labels."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(expected, dict) or not expected:
        raise ValueError("expected relevance labels are required")
    per_query = []
    for query_id, relevant in expected.items():
        if not isinstance(query_id, str) or not query_id.strip() or not isinstance(relevant, list) or not relevant:
            raise ValueError("Each query needs a non-empty list of relevant chunk IDs")
        if any(not isinstance(item, str) or not item.strip() for item in relevant):
            raise ValueError("Relevant chunk IDs must be non-empty strings")
        relevant_set = set(relevant)
        ranked = retrieved.get(query_id, []) if isinstance(retrieved, dict) else []
        if not isinstance(ranked, list) or any(not isinstance(item, str) or not item.strip() for item in ranked):
            raise ValueError(f"Retrieved chunk IDs for {query_id} must be non-empty strings")
        ranked = ranked[:k]
        hits = [index for index, item in enumerate(ranked, 1) if item in relevant_set]
        per_query.append({
            "query_id": query_id,
            "relevant_count": len(relevant_set),
            "retrieved_count": len(ranked),
            "hits": len(hits),
            "precision_at_k": len(hits) / k,
            "recall_at_k": len(hits) / len(relevant_set),
            "reciprocal_rank": 1 / hits[0] if hits else 0.0,
        })
    count = len(per_query)
    return {
        "schema": "nova-retrieval-evaluation-v1",
        "query_count": count,
        "k": k,
        "macro_precision_at_k": sum(row["precision_at_k"] for row in per_query) / count,
        "macro_recall_at_k": sum(row["recall_at_k"] for row in per_query) / count,
        "mean_reciprocal_rank": sum(row["reciprocal_rank"] for row in per_query) / count,
        "per_query": per_query,
        "limitations": [
            "Metrics are meaningful only when relevance labels are independently reviewed.",
            "Chunk-ID recall does not establish factual correctness or answer quality.",
            "A flagged injection phrase is a warning signal, not a complete prompt-injection detector.",
        ],
    }
