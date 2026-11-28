"""Evidence assessment and research synthesis helpers for NOVA.

Reliability labels are transparent metadata heuristics, not truth guarantees.
Conflict detection is deliberately conservative and emits candidates for model
review instead of declaring either source correct.
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

HIGH_SIGNAL_SUFFIXES = (".gov", ".gov.uk", ".gov.ng", ".edu", ".edu.ng", ".int")
ACADEMIC_HOSTS = (
    "doi.org", "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "nature.com", "science.org", "sciencedirect.com", "springer.com",
    "wiley.com", "tandfonline.com", "journals.plos.org", "arxiv.org",
)
NEWS_HOSTS = (
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "theguardian.com",
    "nytimes.com", "npr.org", "aljazeera.com", "ft.com", "wsj.com",
)
STOP_WORDS = {
    "about", "after", "also", "are", "been", "being", "between", "by", "for",
    "from", "has", "have", "into", "its", "more", "than", "that", "the",
    "their", "there", "these", "this", "those", "was", "were", "with", "and",
    "but", "per", "year", "years", "estimated", "estimate", "approximately",
}


def _host(source: dict) -> str:
    raw = str(source.get("source_url") or "")
    try:
        return (urlsplit(raw).hostname or str(source.get("domain") or "")).lower().strip(".")
    except ValueError:
        return str(source.get("domain") or "").lower().strip(".")


def _root_domain(host: str) -> str:
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "gov", "ac", "edu"} and parts[-1] in {"uk", "ng", "au", "nz", "za", "in", "jp"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _source_reliability(source: dict) -> dict:
    host = _host(source)
    kind = str(source.get("match_type") or "reference")
    text_present = bool(str(source.get("chunk_content") or "").strip())
    if kind != "web_search":
        return {
            "tier": "library_reference",
            "score": None,
            "basis": "Retrieved from NOVA's shared or owner-authorised knowledge library; original document quality and freshness are not independently verified.",
            "limitations": ["Library inclusion is not proof of accuracy or currency."],
        }
    if not host:
        tier, score, basis = "unknown", 0, "No source domain was available to assess."
    elif host.endswith(HIGH_SIGNAL_SUFFIXES):
        tier, score, basis = "strong_source_signal", 85, "Government, recognised education, or intergovernmental domain signal."
    elif any(host == item or host.endswith("." + item) for item in ACADEMIC_HOSTS):
        tier, score, basis = "strong_source_signal", 82, "Recognised scholarly, research-index, or academic-publisher domain signal."
    elif any(host == item or host.endswith("." + item) for item in NEWS_HOSTS):
        tier, score, basis = "established_publisher_signal", 70, "Recognised news publisher domain; individual reporting still needs checking."
    else:
        tier, score, basis = "unassessed", 40, "No trusted publisher classification is built into NOVA for this domain."
    limitations = [
        "This is a domain-level heuristic, not a fact-check or endorsement.",
        "The result is a search listing/snippet; the full page has not been fetched or independently reviewed.",
    ]
    if not text_present:
        limitations.append("No usable snippet text was supplied.")
    return {"tier": tier, "score": score, "basis": basis, "limitations": limitations}


def _numeric_claims(text: str) -> list[dict]:
    claims = []
    pattern = re.compile(
        r"(?P<context>[A-Za-z][A-Za-z0-9 ,()'’/-]{2,65}?)\s+"
        r"(?:is|was|were|of|at|reached|has|had|about|approximately|equals|=)?\s*"
        r"(?P<value>\d[\d,]*(?:\.\d+)?\s?(?:%|percent|million|billion|thousand|km|miles|years|people)?)",
        re.I,
    )
    for match in pattern.finditer(text[:1400]):
        context = match.group("context").lower()
        tokens = [word for word in re.findall(r"[a-z]{3,}", context) if word not in STOP_WORDS]
        if not tokens:
            continue
        value = re.sub(r"\s+", "", match.group("value").lower()).replace(",", "")
        claims.append({"context": " ".join(tokens[-6:]), "value": value, "quote": match.group(0)[:180]})
    return claims


def _candidate_conflicts(evidence: list[dict]) -> list[dict]:
    claims = []
    for item in evidence:
        if item.get("source_type") != "web_search":
            continue
        for claim in _numeric_claims(str(item.get("snippet") or "")):
            claims.append({**claim, "citation_id": item["citation_id"], "source_name": item["source_name"], "source_url": item.get("source_url", "")})
    conflicts = []
    for index, left in enumerate(claims):
        for right in claims[index + 1:]:
            if left["citation_id"] == right["citation_id"] or left["value"] == right["value"]:
                continue
            a, b = set(left["context"].split()), set(right["context"].split())
            if not a or not b:
                continue
            overlap = len(a & b) / max(1, min(len(a), len(b)))
            if overlap >= 0.72:
                conflicts.append({
                    "type": "numeric_claim_difference",
                    "status": "candidate_needs_review",
                    "topic": left["context"],
                    "claims": [
                        {"citation_id": left["citation_id"], "source_name": left["source_name"], "claim": left["quote"], "source_url": left["source_url"]},
                        {"citation_id": right["citation_id"], "source_name": right["source_name"], "claim": right["quote"], "source_url": right["source_url"]},
                    ],
                    "note": "Different numerical statements share a similar topic. Check dates, definitions, units and context before treating them as a true contradiction.",
                })
                if len(conflicts) >= 8:
                    return conflicts
    return conflicts


def build_research_analysis(sources: list[dict], ledger: list[dict]) -> dict:
    """Attach traceable citation IDs, source signals and cautious conflict candidates."""
    assessments = []
    domain_counts = {}
    for source in sources:
        if str(source.get("match_type") or "") == "web_search":
            root = _root_domain(_host(source))
            if root:
                domain_counts[root] = domain_counts.get(root, 0) + 1

    by_id = {str(row.get("source_id") or ""): row for row in ledger}
    for index, source in enumerate(sources, start=1):
        source_id = str(source.get("chunk_id") or "")
        row = by_id.get(source_id, {})
        reliability = _source_reliability(source)
        host = _host(source)
        root = _root_domain(host) if host else ""
        item = {
            "citation_id": f"E{index}",
            "evidence_id": row.get("evidence_id", f"evidence-{index}"),
            "source_id": source_id,
            "source_name": str(source.get("filename") or "Knowledge source"),
            "source_type": str(source.get("match_type") or "reference"),
            "source_url": str(source.get("source_url") or ""),
            "domain": host,
            "snippet": str(source.get("chunk_content") or "")[:1400],
            "permission_scope": str(source.get("permission_scope") or "shared_reference"),
            "reliability": reliability,
            "independence_group": root or "private/shared library",
            "independent_domain_result_count": domain_counts.get(root, 1) if root else 1,
        }
        assessments.append(item)

    conflicts = _candidate_conflicts(assessments)
    return {
        "source_assessments": [
            {key: value for key, value in item.items() if key != "snippet"}
            for item in assessments
        ],
        "conflicts": conflicts,
        "citation_count": len(assessments),
        "independent_web_domains": len(domain_counts),
        "methodology": [
            "Source tiers are domain-level signals only; they do not prove a claim.",
            "Multiple results from the same publisher/domain are not independent corroboration.",
            "Conflict alerts are candidates from matching numerical snippets, not final contradiction verdicts.",
            "Search snippets are not full-page verification; dates, definitions, units and context may be missing.",
        ],
    }


def build_research_prompt(analysis: dict) -> str:
    import json
    return (
        "\n\nNOVA RESEARCH SYNTHESIS POLICY:\n"
        "Use only evidence IDs supplied in the research analysis. Cite every externally sourced factual claim inline using [E1], [E2] and so on. "
        "Do not invent or renumber citations. If a claim has no supporting evidence, say it is unverified or answer from general knowledge without pretending it was researched.\n"
        "Compare sources before concluding. Separate agreement, disagreement and gaps. If two sources differ, describe the exact difference and possible date, definition, unit or scope reasons. Do not silently choose one.\n"
        "Use reliability tiers only as cautious source signals. Government/academic/news domain signals are not guarantees; unknown domains are unassessed, not automatically false. "
        "Do not treat repeated results from one domain as independent corroboration.\n"
        "A detected conflict is only a candidate requiring review. Do not state it as a proven contradiction unless the supplied passages clearly support that conclusion.\n"
        "If evidence consists only of search snippets, explicitly say full source pages were not independently checked. Never fabricate publication dates, authors, facts or source contents.\n"
        "Research analysis for this response:\n"
        + json.dumps(analysis, ensure_ascii=False)
    )



def audit_answer_citations(answer: str, analysis: dict) -> dict:
    """Check whether model citation markers map to evidence returned to the caller."""
    cited = sorted(set(re.findall(r"\[(E\d+)\]", answer or "")))
    known = {str(item.get("citation_id")) for item in analysis.get("source_assessments", [])}
    unknown = [item for item in cited if item not in known]
    return {
        "status": "unknown_citation_ids" if unknown else ("citations_present" if cited else ("no_sources_available" if not known else "sources_available_but_not_cited")),
        "cited_ids": cited,
        "unknown_ids": unknown,
        "available_ids": sorted(known),
        "note": "This checks citation-ID traceability only; it does not prove that a cited source supports the nearby sentence.",
    }
