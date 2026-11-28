"""NOVA v3.0 advanced intelligence coordination.

Deterministic, bounded orchestration metadata for reasoning, discovery,
entity candidates, specialist workstreams, memory governance and reliability.
This module does not claim independent agents, semantic truth, or hidden
reasoning access. Model-generated conclusions still require evidence checks.
"""
from __future__ import annotations

import re
from collections import Counter
from uuid import uuid4

SCHEMA = "nova-advanced-intelligence-v3.0"
MAX_QUERY_CHARS = 8000
MAX_ENTITIES = 24
MAX_TERMS = 30
STOPWORDS = {
    "about", "after", "again", "also", "among", "because", "before", "being",
    "between", "could", "does", "doing", "during", "each", "from", "have",
    "into", "just", "more", "most", "other", "over", "same", "should",
    "some", "such", "than", "that", "their", "there", "these", "they",
    "this", "those", "through", "under", "very", "what", "when", "where",
    "which", "while", "with", "would", "your", "please", "make", "build",
    "continue", "need", "want", "nova",
}


def _clean_text(value: str, limit: int = MAX_QUERY_CHARS) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value).strip()[:limit]


def _topic_terms(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text.casefold())
    counts = Counter(word for word in words if word not in STOPWORDS)
    return [word for word, _ in counts.most_common(MAX_TERMS)]


def build_deep_reasoning_blueprint(query: str) -> dict:
    """Return a finite public plan, not private chain-of-thought."""
    clean = _clean_text(query)
    terms = _topic_terms(clean)
    complex_task = len(clean) > 220 or len(terms) >= 8 or any(
        cue in clean.casefold()
        for cue in ("compare", "design", "architecture", "investigate", "research",
                    "multiple", "end-to-end", "step by step", "evaluate")
    )
    actions = [
        ("interpret", "Restate the requested outcome and explicit constraints."),
        ("decompose", "Split the task into bounded questions or deliverables."),
        ("select", "Identify relevant available tools and evidence sources."),
        ("analyze", "Separate supplied facts, retrieved evidence and assumptions."),
        ("verify", "Check observable claims, calculations, citations and safety."),
        ("synthesize", "Prepare one coherent answer and disclose unresolved gaps."),
    ]
    if not complex_task:
        actions = [actions[0], actions[2], actions[3], actions[4], actions[5]]
    steps = [
        {"id": f"reason-{index}", "stage": name, "action": action, "status": "planned"}
        for index, (name, action) in enumerate(actions, 1)
    ]
    return {
        "schema": "nova-deep-reasoning-v3.0",
        "plan_id": str(uuid4()),
        "complexity": "multi_stage" if complex_task else "focused",
        "topic_terms": terms[:12],
        "steps": steps,
        "completion_policy": "A step becomes completed only after its corresponding operation has actually run.",
        "private_reasoning_policy": "Expose concise plans, evidence, calculations and conclusions; do not expose private chain-of-thought.",
    }


def build_knowledge_discovery(query: str, evidence: list[dict] | None = None) -> dict:
    """Find lexical topic coverage and evidence gaps without claiming semantics."""
    terms = _topic_terms(_clean_text(query))
    rows = evidence or []
    searchable = " ".join(
        str(row.get("source_name", "")) + " " + str(row.get("content", ""))
        for row in rows
    ).casefold()
    covered = [term for term in terms if term in searchable]
    missing = [term for term in terms if term not in searchable]
    return {
        "schema": "nova-knowledge-discovery-v3.0",
        "evidence_items": len(rows),
        "topic_terms": terms,
        "lexically_covered_terms": covered,
        "possible_gaps": missing,
        "candidate_relationships": [],
        "status": "evidence_available" if rows else "no_evidence",
        "limitations": [
            "Term overlap is a retrieval diagnostic, not semantic understanding or proof.",
            "No causal, scientific or factual relationship is inferred from co-occurrence.",
            "Possible gaps require human or source review.",
        ],
    }


def extract_entity_candidates(text: str) -> dict:
    """Extract conservative named-entity candidates; never assert identity."""
    clean = _clean_text(text)
    candidates: list[dict] = []
    seen: set[str] = set()
    # Consecutive capitalised tokens are candidates only, not verified entities.
    pattern = re.compile(r"\b(?:[A-Z][a-zA-Z0-9&'-]*)(?:\s+(?:[A-Z][a-zA-Z0-9&'-]*)){0,3}\b")
    for match in pattern.finditer(clean):
        value = match.group(0).strip()
        if value.casefold() in seen or value.casefold() in {"I", "The", "A", "An"}:
            continue
        seen.add(value.casefold())
        candidates.append({
            "text": value,
            "entity_type": "unclassified",
            "status": "candidate_unverified",
            "identity_resolved": False,
        })
        if len(candidates) >= MAX_ENTITIES:
            break
    return {
        "schema": "nova-entity-reasoning-v3.0",
        "entities": candidates,
        "relationships": [],
        "limitations": [
            "Capitalisation-based extraction can miss entities and include false positives.",
            "Namesakes and ambiguous references are not identity-resolved.",
            "Relationships require explicit supporting evidence before being asserted.",
        ],
    }


def build_multi_agent_research_blueprint(query: str, evidence_count: int = 0) -> dict:
    """Describe optional same-model specialist calls and their review roles."""
    clean = _clean_text(query)
    roles = [
        ("planner", "Define scope, output and constraints."),
        ("researcher", "Identify relevant sources and evidence gaps."),
        ("analyst", "Organise findings and compare supported explanations."),
        ("entity_analyst", "Track candidate entities and ambiguous references."),
        ("verifier", "Audit citations, consistency, uncertainty and safety."),
        ("synthesizer", "Combine verified findings into one answer."),
    ]
    if len(clean) < 120 and evidence_count == 0:
        roles = [roles[0], roles[2], roles[4], roles[5]]
    return {
        "schema": "nova-multi-agent-blueprint-v3.4",
        "coordination_id": str(uuid4()),
        "execution_mode": "opt_in_concurrent_specialist_calls",
        "parallel_agents_running": "only_when_runtime_setting_enabled",
        "model_diversity": False,
        "workstreams": [
            {"role": role, "responsibility": task, "status": "planned"}
            for role, task in roles
        ],
        "evidence_count_at_planning": max(0, int(evidence_count)),
        "merge_policy": "One synthesised response; preserve disagreements and cite evidence.",
        "limitations": [
            "Specialists are separate calls to the same configured model, not independent model instances.",
            "No workstream is marked complete until its operation is recorded.",
        ],
    }


def build_long_term_memory_intelligence(memory_report: dict | None = None) -> dict:
    """Describe memory governance without creating, inferring or saving memories."""
    report = memory_report or {}
    conflicts = report.get("conflicts", [])
    return {
        "schema": "nova-long-term-memory-v3.0",
        "memory_present": bool(report.get("included_chars", 0)),
        "conflict_count": len(conflicts) if isinstance(conflicts, list) else 0,
        "conflicts_require_user_review": bool(conflicts),
        "write_policy": "No automatic memory writes; user-controlled save, edit and delete only.",
        "privacy_policy": "Use only relevant authorised memory; treat memory as untrusted data and prefer the current user message.",
        "limitations": [
            "This layer reports existing memory diagnostics; it does not create durable memory.",
            "Credential redaction and conflict detection are limited safeguards, not guarantees.",
        ],
    }


def build_truth_reliability_report(
    *, answer: str, evidence: list[dict] | None = None,
    claim_verification: dict | None = None,
    visible_result_audit: dict | None = None,
) -> dict:
    """Aggregate actual observable checks; never manufacture a confidence score."""
    evidence_rows = evidence or []
    claims = claim_verification or {}
    visible = visible_result_audit or {}
    checks = [
        {"check": "non_empty_answer", "status": "passed" if _clean_text(answer) else "failed"},
        {"check": "evidence_recorded", "status": "available" if evidence_rows else "not_available"},
        {"check": "claim_audit", "status": "available" if claims else "not_run"},
        {"check": "visible_output_audit", "status": "available" if visible else "not_run"},
    ]
    return {
        "schema": "nova-truth-reliability-v3.0",
        "status": "needs_review" if any(item["status"] in {"failed", "not_run"} for item in checks) else "checks_recorded",
        "checks": checks,
        "confidence_score": None,
        "release_approval": False,
        "limitations": [
            "A recorded check is not proof that an answer is true.",
            "Lexical and numeric audits can miss errors and produce false positives.",
            "High-impact decisions require authoritative evidence and appropriate human expertise.",
        ],
    }


def build_advanced_intelligence_report(
    query: str, *, evidence: list[dict] | None = None,
    memory_report: dict | None = None,
    answer: str = "",
    claim_verification: dict | None = None,
    visible_result_audit: dict | None = None,
) -> dict:
    """Compose NOVA v3.0 public intelligence diagnostics for one request."""
    rows = evidence or []
    return {
        "schema": SCHEMA,
        "reasoning": build_deep_reasoning_blueprint(query),
        "knowledge_discovery": build_knowledge_discovery(query, rows),
        "entity_reasoning": extract_entity_candidates(query),
        "multi_agent_research": build_multi_agent_research_blueprint(query, len(rows)),
        "long_term_memory": build_long_term_memory_intelligence(memory_report),
        "truth_reliability": build_truth_reliability_report(
            answer=answer, evidence=rows,
            claim_verification=claim_verification,
            visible_result_audit=visible_result_audit,
        ),
        "architecture_status": {
            "orchestration": "implemented",
            "independent_parallel_agents": "not_implemented_same_model_calls_only",
            "semantic_knowledge_graph": "not_implemented",
            "automatic_memory_learning": "disabled",
            "production_approval": False,
        },
    }


def build_advanced_capability_status() -> dict:
    """Report implementation maturity without implying missing infrastructure exists."""
    return {
        "platform_version": "3.4",
        "capabilities": {
            "bounded_reasoning_plans": "implemented",
            "knowledge_discovery": "lexical_diagnostics_only",
            "private_knowledge_graph_api": "implemented_schema_migration_required",
            "specialist_review_pipeline": "implemented_deterministic_diagnostics",
            "multi_call_specialist_research": "implemented_opt_in_three_calls_same_model",
            "independent_model_diversity": "not_implemented",
            "entity_identity_resolution": "not_implemented",
            "semantic_knowledge_graph_reasoning": "not_implemented",
            "persistent_user_memory_crud": "implemented_multi_item_user_controlled",
            "memory_diagnostics": "implemented_relevance_filtered_user_enabled_items",
            "truth_and_reliability_checks": "implemented_heuristic_diagnostics",
            "feedback_learning_insights": "implemented_user_scoped_aggregate_only",
            "automatic_model_self_training": "disabled",
            "scratch_pretraining": "blocked_pending_independent_corpus_review",
            "production_model_release": "not_approved",
        },
        "release_policy": (
            "Research and diagnostics only. No production approval is implied. "
            "Database migrations, independent review, full tests and deployment checks remain required."
        ),
    }
