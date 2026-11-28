"""NOVA v1.5 citation alignment and evidence verification.

Deterministic lexical and literal-number diagnostics. This is not semantic
entailment, a fact-checker, or a source-quality guarantee.
"""
from __future__ import annotations

import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9][a-z0-9'-]{2,}", re.I)
NUMBER = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?\s?(?:%|percent|million|billion|thousand|km|miles|years|people)?", re.I)
CITATION = re.compile(r"\[(E\d+)\]")
STOP = {
    "about", "after", "again", "also", "among", "and", "are", "because",
    "been", "before", "being", "between", "both", "but", "can", "could",
    "did", "does", "each", "for", "from", "had", "has", "have", "here",
    "how", "into", "its", "may", "might", "more", "most", "not", "often",
    "only", "other", "our", "over", "per", "same", "should", "some", "such",
    "than", "that", "the", "their", "them", "there", "these", "they", "this",
    "those", "through", "under", "was", "were", "what", "when", "where",
    "which", "while", "who", "will", "with", "would", "you", "your",
}


def _terms(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN.findall(text or "") if t.casefold() not in STOP}


def _numbers(text: str) -> set[str]:
    return {re.sub(r"\s+", "", n.casefold()).replace(",", "") for n in NUMBER.findall(text or "")}


def _source_text(source: dict) -> str:
    parts = [source.get("chunk_content"), source.get("research_content"), source.get("search_snippet")]
    page = source.get("page_reading") or {}
    for item in page.get("relevant_passages") or []:
        parts.append(item if isinstance(item, str) else item.get("text") or item.get("content") or "")
    return " ".join(str(p) for p in parts if p)


def _sentences(answer: str) -> list[str]:
    output = []
    for line in (answer or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("|"):
            continue
        for sentence in re.split(r"(?<=[.!?])\\s+(?!\\[E\\d+\\])(?=[A-Z0-9])|(?<=\\])\\s+(?=[A-Z0-9])", line):
            sentence = sentence.strip(" •-*\t")
            if len(_terms(CITATION.sub("", sentence))) >= 4:
                output.append(sentence[:1200])
    return output[:80]


def build_evidence_verification(answer: str, sources: list[dict], research: dict, claim_audit: dict | None = None) -> dict:
    """Audit citation IDs, lexical evidence alignment and literal numeric support."""
    assessments = research.get("source_assessments") or []
    id_to_index = {str(row.get("citation_id")): i for i, row in enumerate(assessments) if row.get("citation_id")}
    source_rows = []
    for i, source in enumerate(sources):
        assessment = assessments[i] if i < len(assessments) else {}
        source_rows.append({
            "citation_id": str(assessment.get("citation_id") or f"E{i + 1}"),
            "source_name": str(assessment.get("source_name") or source.get("filename") or "Unknown source"),
            "source_url": str(assessment.get("source_url") or source.get("source_url") or ""),
            "text": _source_text(source),
        })
    claims = []
    counts = Counter()
    for index, sentence in enumerate(_sentences(answer), 1):
        cited = sorted(set(CITATION.findall(sentence)))
        invalid = [cid for cid in cited if cid not in id_to_index]
        terms = _terms(CITATION.sub("", sentence))
        values = _numbers(CITATION.sub("", sentence))
        candidates = []
        for row in source_rows:
            evidence_terms = _terms(row["text"])
            overlap = terms & evidence_terms
            coverage = len(overlap) / max(1, len(terms))
            evidence_numbers = _numbers(row["text"])
            numeric_coverage = len(values & evidence_numbers) / max(1, len(values)) if values else None
            candidates.append({
                "citation_id": row["citation_id"],
                "source_name": row["source_name"],
                "source_url": row["source_url"],
                "lexical_coverage": round(coverage, 3),
                "matched_terms": sorted(overlap)[:16],
                "numeric_values_found": sorted(values & evidence_numbers),
                "numeric_values_missing": sorted(values - evidence_numbers) if values else [],
                "numeric_coverage": round(numeric_coverage, 3) if numeric_coverage is not None else None,
            })
        candidates.sort(key=lambda row: (row["lexical_coverage"], row["numeric_coverage"] if row["numeric_coverage"] is not None else 0), reverse=True)
        cited_candidates = [row for row in candidates if row["citation_id"] in cited]
        best_cited = cited_candidates[0] if cited_candidates else None
        best_any = candidates[0] if candidates else None
        if invalid:
            status = "invalid_citation"
        elif not cited:
            status = "uncited_claim"
        elif not best_cited or best_cited["lexical_coverage"] < 0.25:
            status = "weak_citation_alignment"
        elif values and best_cited["numeric_coverage"] < 1:
            status = "numeric_support_incomplete"
        elif best_cited["lexical_coverage"] >= 0.55:
            status = "strong_lexical_alignment"
        else:
            status = "partial_lexical_alignment"
        counts[status] += 1
        claims.append({
            "claim_id": f"EV{index}",
            "text": sentence,
            "citation_ids": cited,
            "invalid_citation_ids": invalid,
            "status": status,
            "best_cited_evidence": best_cited,
            "best_available_evidence": best_any,
            "numeric_values_in_claim": sorted(values),
            "alternative_evidence_candidates": [row for row in candidates if row["citation_id"] not in cited][:3],
            "existing_claim_audit_status": next((row.get("status") for row in (claim_audit or {}).get("claims", []) if row.get("text") == sentence), None),
        })

    # Flag only possible numeric disagreements: same topic terms, different
    # literal values. Date/unit/context differences require human inspection.
    numeric_claims = []
    for row in source_rows:
        text = row["text"][:6000]
        for match in NUMBER.finditer(text):
            start, end = max(0, match.start() - 100), min(len(text), match.end() + 80)
            context = _terms(text[start:end])
            value = re.sub(r"\s+", "", match.group().casefold()).replace(",", "")
            if len(context) >= 2:
                numeric_claims.append({"citation_id": row["citation_id"], "source_name": row["source_name"], "value": value, "context_terms": context})
    conflicts = []
    for i, left in enumerate(numeric_claims):
        for right in numeric_claims[i + 1:]:
            if left["citation_id"] == right["citation_id"] or left["value"] == right["value"]:
                continue
            shared = left["context_terms"] & right["context_terms"]
            similarity = len(shared) / max(1, min(len(left["context_terms"]), len(right["context_terms"])))
            if similarity >= 0.65:
                pair = {left["citation_id"], right["citation_id"], left["value"], right["value"]}
                if not any({x["left"]["citation_id"], x["right"]["citation_id"], x["left"]["value"], x["right"]["value"]} == pair for x in conflicts):
                    conflicts.append({
                        "status": "possible_numeric_disagreement_needs_review",
                        "left": {"citation_id": left["citation_id"], "source_name": left["source_name"], "value": left["value"]},
                        "right": {"citation_id": right["citation_id"], "source_name": right["source_name"], "value": right["value"]},
                        "shared_topic_terms": sorted(shared)[:12],
                        "note": "Check units, dates, definitions and population scope. Different values are not automatically contradictory.",
                    })
                if len(conflicts) >= 20:
                    break
        if len(conflicts) >= 20:
            break

    total = len(claims)
    return {
        "schema": "nova-evidence-verification-v1.5",
        "status": "completed",
        "claim_count": total,
        "counts": dict(counts),
        "claims": claims,
        "possible_numeric_disagreements": conflicts,
        "summary": {
            "strong_lexical_alignment": counts["strong_lexical_alignment"],
            "partial_or_weak_alignment": counts["partial_lexical_alignment"] + counts["weak_citation_alignment"],
            "uncited_or_invalid": counts["uncited_claim"] + counts["invalid_citation"],
            "numeric_support_incomplete": counts["numeric_support_incomplete"],
            "possible_numeric_disagreements": len(conflicts),
        },
        "limitations": [
            "Lexical overlap is not semantic entailment and does not prove a claim.",
            "Literal number matching does not normalize units, dates, denominators or scope.",
            "Possible numeric disagreements are review candidates, not confirmed contradictions.",
            "Source-domain reputation and retrieved text do not prove source truth or independence.",
            "High-impact claims require human review against the original source.",
        ],
    }
