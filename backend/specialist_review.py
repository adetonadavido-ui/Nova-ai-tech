"""NOVA deterministic specialist review pipeline.

These are bounded software roles executed in sequence over one request's
available evidence. They are not independent LLM agents or parallel workers.
"""
from __future__ import annotations

import re

from advanced_intelligence import build_knowledge_discovery, extract_entity_candidates

MAX_EVIDENCE_ITEMS = 40
MAX_EVIDENCE_CHARS = 12000


def run_specialist_review(
    question: str,
    answer: str,
    evidence: list[dict] | None = None,
    claim_verification: dict | None = None,
    visible_result_audit: dict | None = None,
) -> dict:
    """Run deterministic evidence, coverage, entity and skeptic checks."""
    rows = (evidence or [])[:MAX_EVIDENCE_ITEMS]
    bounded_rows = [
        {
            "source_name": str(row.get("source_name", "Knowledge source"))[:160],
            "content": str(row.get("content", ""))[:MAX_EVIDENCE_CHARS],
        }
        for row in rows
    ]
    corpus = " ".join(row["source_name"] + " " + row["content"] for row in bounded_rows).casefold()

    discovery = build_knowledge_discovery(question, bounded_rows)
    entity_report = extract_entity_candidates(answer)
    entity_checks = []
    for item in entity_report["entities"]:
        entity_checks.append({
            "candidate": item["text"],
            "lexical_mention_in_evidence": item["text"].casefold() in corpus,
            "identity_verified": False,
            "status": "candidate_requires_source_review",
        })

    claim_report = claim_verification or {}
    claim_counts = claim_report.get("counts", {}) if isinstance(claim_report, dict) else {}
    if not isinstance(claim_counts, dict):
        claim_counts = {}
    risk_statuses = {
        "invalid_citation", "possible_numeric_conflict", "insufficient_evidence",
        "uncited", "not_checkable",
    }
    flagged_claims = {
        key: int(value) for key, value in claim_counts.items()
        if key in risk_statuses and isinstance(value, int) and value > 0
    }

    visible = visible_result_audit or {}
    visible_status = visible.get("status", "not_run") if isinstance(visible, dict) else "not_run"
    source_names = list(dict.fromkeys(row["source_name"] for row in bounded_rows))
    return {
        "schema": "nova-specialist-review-v3.2",
        "execution_mode": "deterministic_sequential_roles",
        "independent_model_agents": False,
        "workstreams": [
            {
                "role": "evidence_scout",
                "status": "completed",
                "result": {
                    "evidence_count": len(bounded_rows),
                    "source_names": source_names[:20],
                },
            },
            {
                "role": "coverage_analyst",
                "status": "completed",
                "result": {
                    "covered_terms": discovery["lexically_covered_terms"],
                    "possible_gaps": discovery["possible_gaps"],
                },
            },
            {
                "role": "entity_auditor",
                "status": "completed",
                "result": {
                    "candidate_count": len(entity_checks),
                    "candidates": entity_checks,
                },
            },
            {
                "role": "skeptic",
                "status": "completed" if claim_report else "not_run",
                "result": {
                    "claim_status_counts": claim_counts,
                    "flagged_claim_counts": flagged_claims,
                    "requires_human_review": bool(flagged_claims) or not bool(claim_report),
                },
            },
            {
                "role": "quality_auditor",
                "status": "completed" if visible else "not_run",
                "result": {"visible_result_status": visible_status},
            },
        ],
        "synthesis": {
            "status": "diagnostics_aggregated",
            "evidence_count": len(bounded_rows),
            "possible_gaps": discovery["possible_gaps"],
            "human_review_required": bool(flagged_claims) or not bool(claim_report),
        },
        "limitations": [
            "These roles are deterministic checks, not independent model agents.",
            "Lexical overlap does not establish semantic support, identity or truth.",
            "No specialist can promote a claim or entity to verified status.",
            "Missing evidence is reported as a gap, not filled with a guess.",
        ],
    }
