"""Deterministic, citation-aware claim checks for NOVA research answers.

This is a transparent lexical/numeric evidence audit, not an LLM judge and
not a guarantee of truth. It never upgrades a source's reliability tier.
"""
from __future__ import annotations

import re
from collections import Counter

VERSION = "1.0"
STOP = {
    "about", "above", "after", "again", "against", "also", "among", "and",
    "are", "because", "been", "before", "being", "below", "between", "both",
    "but", "can", "could", "did", "does", "each", "for", "from", "had",
    "has", "have", "here", "how", "into", "its", "may", "might", "more",
    "most", "not", "often", "only", "other", "our", "over", "per", "same",
    "should", "some", "such", "than", "that", "the", "their", "them",
    "there", "these", "they", "this", "those", "through", "under", "was",
    "were", "what", "when", "where", "which", "while", "who", "will",
    "with", "would", "you", "your", "according", "reported", "says",
}
HEADING = re.compile(r"^\s{0,3}(?:#{1,6}\s|[-*]\s*$|\d+[.)]\s*$)")
CITATION = re.compile(r"\[(E\d+)\]")
TOKEN = re.compile(r"[a-z0-9]+(?:[.'’-][a-z0-9]+)?", re.I)
NUMBER = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?\s?(?:%|percent|million|billion|thousand|km|miles|years|people)?", re.I)


def _terms(text: str) -> set[str]:
    return {
        token.casefold().replace(",", "")
        for token in TOKEN.findall(text or "")
        if len(token) > 2 and token.casefold() not in STOP
    }


def _numbers(text: str) -> set[str]:
    values = set()
    for raw in NUMBER.findall(text or ""):
        value = re.sub(r"\s+", "", raw.casefold()).replace(",", "")
        values.add(value)
    return values


def _sentences(answer: str) -> list[str]:
    cleaned = re.sub(r"\n{2,}", "\n", answer or "")
    output = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line or HEADING.match(line) or line.startswith("|"):
            continue
        # Keep sentence boundaries conservative; abbreviations may split but
        # the audit is advisory and every extracted claim retains its text.
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|(?<=; )", line):
            sentence = sentence.strip(" •-*\t")
            if len(_terms(sentence)) >= 4:
                output.append(sentence[:1200])
    return output[:80]


def _source_text(source: dict) -> str:
    parts = [
        str(source.get("research_content") or ""),
        str(source.get("chunk_content") or ""),
        str(source.get("search_snippet") or ""),
    ]
    page = source.get("page_reading") or {}
    passages = page.get("relevant_passages") or []
    for passage in passages:
        if isinstance(passage, str):
            parts.append(passage)
        elif isinstance(passage, dict):
            parts.append(str(passage.get("text") or passage.get("content") or passage.get("passage") or ""))
    return " ".join(part for part in parts if part)


def verify_claims(answer: str, analysis: dict, sources: list[dict]) -> dict:
    """Map each answer sentence to its cited evidence and report conservative labels."""
    assessments = analysis.get("source_assessments") or []
    id_to_source = {}
    for index, assessment in enumerate(assessments):
        source = sources[index] if index < len(sources) else {}
        citation_id = str(assessment.get("citation_id") or f"E{index + 1}")
        id_to_source[citation_id] = {
            "assessment": assessment,
            "text": _source_text(source),
            "name": assessment.get("source_name") or source.get("filename") or "Unknown source",
            "url": assessment.get("source_url") or source.get("source_url") or "",
        }

    claims = []
    counts = Counter()
    for sentence in _sentences(answer):
        cited = sorted(set(CITATION.findall(sentence)))
        terms = _terms(CITATION.sub("", sentence))
        values = _numbers(CITATION.sub("", sentence))
        unknown = [item for item in cited if item not in id_to_source]
        candidate_rows = [id_to_source[item] for item in cited if item in id_to_source]
        if unknown:
            status, score, reason = "invalid_citation", 0.0, "One or more citation IDs do not exist in the supplied evidence set."
            matched = []
        elif not cited:
            status, score, reason = ("uncited" if assessments else "not_checkable"), 0.0, (
                "No evidence citation was attached to this factual-looking sentence."
                if assessments else "No retrieved evidence was available for claim-level checking."
            )
            matched = []
        else:
            best = (0.0, set(), set(), None)
            matched = []
            for row in candidate_rows:
                evidence_terms = _terms(row["text"])
                overlap = terms & evidence_terms
                coverage = len(overlap) / max(1, len(terms))
                evidence_numbers = _numbers(row["text"])
                numeric_ok = not values or values.issubset(evidence_numbers)
                adjusted = coverage if numeric_ok else coverage * 0.55
                if adjusted > best[0]:
                    best = (adjusted, overlap, evidence_numbers, row)
            score, overlap, evidence_numbers, best_row = best
            if best_row:
                matched = [{
                    "citation_id": next((key for key, val in id_to_source.items() if val is best_row), ""),
                    "source_name": best_row["name"],
                    "matched_terms": sorted(overlap)[:20],
                    "numeric_values_found": sorted(values & evidence_numbers),
                }]
            if values and best_row and not values.issubset(evidence_numbers) and len(overlap) >= 3:
                status = "possible_numeric_conflict"
                reason = "The cited passage shares topic terms but does not contain all numerical values in the claim. Check units, dates and scope; this is not proof of contradiction."
            elif score >= 0.55 and (not values or values.issubset(evidence_numbers)):
                status, reason = "supported_by_cited_text", "The cited passage contains substantial lexical overlap and all detected numerical values."
            elif score >= 0.28:
                status, reason = "partially_supported", "Some claim terms match the cited passage, but the evidence is incomplete or the numeric detail needs checking."
            else:
                status, reason = "insufficient_evidence", "The cited passage does not contain enough matching content to substantiate this sentence."
        counts[status] += 1
        claims.append({
            "claim_id": f"C{len(claims) + 1}",
            "text": sentence,
            "citation_ids": cited,
            "unknown_citation_ids": unknown,
            "status": status,
            "lexical_support_score": round(score, 3),
            "matched_evidence": matched,
            "reason": reason,
        })

    total = len(claims)
    checked = counts["supported_by_cited_text"] + counts["partially_supported"] + counts["insufficient_evidence"] + counts["possible_numeric_conflict"] + counts["invalid_citation"]
    return {
        "engine_version": VERSION,
        "status": "completed",
        "claim_count": total,
        "counts": dict(counts),
        "claims": claims,
        "summary": {
            "supported": counts["supported_by_cited_text"],
            "partial": counts["partially_supported"],
            "needs_review": counts["possible_numeric_conflict"] + counts["invalid_citation"],
            "insufficient_or_uncited": counts["insufficient_evidence"] + counts["uncited"] + counts["not_checkable"],
            "checked_claims": checked,
        },
        "methodology": [
            "Claims are sentence-level candidates, not guaranteed atomic propositions.",
            "Support scores use transparent keyword overlap, not semantic entailment.",
            "Numeric checks compare literal values and do not normalise units or time periods.",
            "A possible numeric conflict is a review flag, never an automatic contradiction verdict.",
            "This audit checks whether cited passages resemble the claim; it does not prove source truth, source independence, or completeness.",
            "A human reviewer should inspect every high-impact claim before relying on it.",
        ],
    }
