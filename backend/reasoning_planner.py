"""NOVA v1.7 bounded task planning and visible-result checks.

This module exposes concise task plans and checks observable answer structure.
It deliberately does not generate or reveal private chain-of-thought.
"""
from __future__ import annotations

import re
from uuid import uuid4

CUES = {
    "comparison": ("compare", "versus", " vs ", "difference between"),
    "calculation": ("calculate", "solve", "compute", "how many", "mole ratio", "percentage"),
    "research": ("research", "investigate", "latest", "current", "sources", "evidence"),
    "implementation": ("build", "develop", "implement", "create", "design", "code"),
    "explanation": ("explain", "describe", "how does", "why does", "teach"),
}
MAX_TASKS = 8


def _detect_types(text: str) -> list[str]:
    lowered = text.casefold()
    return [kind for kind, cues in CUES.items() if any(cue in lowered for cue in cues)]


def build_reasoning_plan(question: str, evidence_count: int = 0, tool_count: int = 0) -> dict:
    """Create a bounded, user-safe work plan; steps are plans, not claimed executions."""
    clean = (question or "").strip()
    kinds = _detect_types(clean)
    complex_request = len(kinds) > 1 or len(clean) > 220 or any(
        cue in clean.casefold() for cue in ("step by step", "multiple parts", "comprehensive", "end to end")
    )
    if not kinds:
        kinds = ["explanation"]
    steps = [
        {"id": "step-1", "action": "Identify the requested outcome and constraints.", "status": "planned"},
    ]
    if "calculation" in kinds:
        steps.extend([
            {"id": "step-2", "action": "Identify known values, unknowns, units and applicable relationships.", "status": "planned"},
            {"id": "step-3", "action": "Calculate and independently check arithmetic and units where possible.", "status": "planned"},
        ])
    if "research" in kinds:
        steps.append({"id": f"step-{len(steps)+1}", "action": "Gather relevant evidence and distinguish supported facts from assumptions.", "status": "planned"})
    if "comparison" in kinds:
        steps.append({"id": f"step-{len(steps)+1}", "action": "Compare options using the same criteria and note meaningful differences.", "status": "planned"})
    if "implementation" in kinds:
        steps.append({"id": f"step-{len(steps)+1}", "action": "Break implementation into components, dependencies and verification checks.", "status": "planned"})
    if "explanation" in kinds:
        steps.append({"id": f"step-{len(steps)+1}", "action": "Explain the core idea, then support it with an example where useful.", "status": "planned"})
    steps.append({"id": f"step-{len(steps)+1}", "action": "Review the final response for coverage, consistency, safety and uncertainty.", "status": "planned"})
    steps = steps[:MAX_TASKS]
    return {
        "schema": "nova-reasoning-plan-v1.7",
        "plan_id": str(uuid4()),
        "complexity": "multi_step" if complex_request or len(steps) > 3 else "focused",
        "task_types": kinds,
        "steps": steps,
        "execution_snapshot": {
            "evidence_items_available": max(0, int(evidence_count)),
            "connected_tools_available": max(0, int(tool_count)),
            "plan_status": "prepared",
            "step_completion_claimed": False,
        },
        "user_visible_summary": "NOVA prepared a concise work plan; this is not a transcript of private reasoning.",
        "policy": "Do not claim a step was completed unless the corresponding action or check actually ran.",
    }


def audit_visible_result(question: str, answer: str, plan: dict) -> dict:
    """Audit only observable output properties; no semantic correctness is inferred."""
    answer = answer if isinstance(answer, str) else ""
    question = question if isinstance(question, str) else ""
    checks = []
    if not answer.strip():
        checks.append({"check": "non_empty_response", "status": "failed", "detail": "No answer text was returned."})
    else:
        checks.append({"check": "non_empty_response", "status": "passed", "detail": "Answer text was returned."})
    q_words = {w.casefold() for w in re.findall(r"[A-Za-z0-9]{3,}", question)}
    a_words = {w.casefold() for w in re.findall(r"[A-Za-z0-9]{3,}", answer)}
    overlap = q_words & a_words
    coverage = len(overlap) / len(q_words) if q_words else None
    checks.append({
        "check": "question_term_overlap",
        "status": "diagnostic_only",
        "value": round(coverage, 3) if coverage is not None else None,
        "detail": "Lexical overlap is not proof of relevance or completeness.",
    })
    required_types = set(plan.get("task_types") or [])
    if "calculation" in required_types:
        has_digit = bool(re.search(r"\d", answer))
        checks.append({
            "check": "calculation_result_visibility",
            "status": "passed" if has_digit else "review",
            "detail": "A numeric character appears in the answer." if has_digit else "No numeric result is visible; inspect whether a calculation was required.",
        })
    if "research" in required_types:
        checks.append({
            "check": "evidence_presence",
            "status": "passed" if plan.get("execution_snapshot", {}).get("evidence_items_available", 0) else "review",
            "detail": "Evidence items were available to the response pipeline." if plan.get("execution_snapshot", {}).get("evidence_items_available", 0) else "No retrieved evidence count was recorded.",
        })
    return {
        "schema": "nova-visible-result-audit-v1.7",
        "checks": checks,
        "check_count": len(checks),
        "failed_check_count": sum(row["status"] == "failed" for row in checks),
        "limitations": [
            "These checks inspect visible structure only; they are not proof of relevance, completeness, private reasoning, or semantic correctness.",
            "Question-term overlap and numeric-character checks are weak diagnostics.",
            "A generated response does not prove that every planned step was completed.",
        ],
    }
