"""NOVA v1.6 deterministic answer-quality diagnostics.

Heuristics surface review candidates; they do not establish truth, entailment,
or completeness and never rewrite the model's answer.
"""
from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9][a-z0-9'-]{2,}", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_NEGATION = {"not", "never", "no", "cannot", "can't", "doesn't", "isn't", "wasn't", "without"}
_STOP = {
    "about", "after", "also", "and", "are", "because", "been", "being", "but",
    "can", "could", "does", "each", "for", "from", "have", "into", "its",
    "more", "most", "not", "often", "only", "should", "some", "such", "than",
    "that", "the", "their", "them", "there", "these", "this", "those", "through",
    "was", "were", "what", "when", "where", "which", "while", "with", "would",
}


def _terms(text: str) -> set[str]:
    return {item.casefold() for item in _WORD.findall(text or "") if item.casefold() not in _STOP}


def _sentences(text: str) -> list[str]:
    output = []
    for paragraph in (text or "").splitlines():
        paragraph = paragraph.strip()
        if not paragraph or paragraph.startswith("#") or paragraph.startswith("|"):
            continue
        output.extend(part.strip(" •-*\t") for part in _SENTENCE.split(paragraph) if part.strip(" •-*\t"))
    return [item for item in output if len(_terms(item)) >= 3][:100]


def _contradiction_candidates(sentences: list[str]) -> list[dict]:
    """Flag close lexical matches with different negation signals for human review."""
    candidates = []
    for index, left in enumerate(sentences):
        left_terms = _terms(left)
        left_negated = bool({w.casefold() for w in _WORD.findall(left)} & _NEGATION)
        for right in sentences[index + 1:]:
            right_terms = _terms(right)
            right_negated = bool({w.casefold() for w in _WORD.findall(right)} & _NEGATION)
            shared = left_terms & right_terms
            similarity = len(shared) / max(1, min(len(left_terms), len(right_terms)))
            if left_negated != right_negated and similarity >= 0.72:
                candidates.append({
                    "status": "possible_internal_contradiction_needs_review",
                    "left_sentence": left[:500],
                    "right_sentence": right[:500],
                    "shared_terms": sorted(shared)[:12],
                    "lexical_similarity": round(similarity, 3),
                    "note": "Negation and lexical overlap are heuristic signals; inspect context before deciding these statements conflict.",
                })
                if len(candidates) >= 20:
                    return candidates
    return candidates


def analyze_answer_quality(question: str, answer: str, evidence_verification: dict | None = None) -> dict:
    """Return a transparent heuristic scorecard and review-only correction proposals."""
    question = question if isinstance(question, str) else ""
    answer = answer if isinstance(answer, str) else ""
    evidence_verification = evidence_verification if isinstance(evidence_verification, dict) else {}
    sentences = _sentences(answer)
    normalized = [re.sub(r"\W+", " ", item.casefold()).strip() for item in sentences]
    repeated = [
        {"sentence": sentence, "count": count}
        for sentence, count in Counter(normalized).items()
        if sentence and count > 1
    ]
    contradictions = _contradiction_candidates(sentences)
    claims = evidence_verification.get("claims") or []
    uncited = sum(1 for row in claims if row.get("status") in {"uncited_claim", "invalid_citation"})
    weak = sum(1 for row in claims if row.get("status") in {"weak_citation_alignment", "numeric_support_incomplete"})
    numeric_conflicts = evidence_verification.get("possible_numeric_disagreements") or []
    question_terms = _terms(question)
    answer_terms = _terms(answer)
    lexical_coverage = len(question_terms & answer_terms) / max(1, len(question_terms))
    flags = []
    proposals = []

    if not answer.strip():
        flags.append({"code": "empty_answer", "severity": "high", "detail": "The generated answer is empty."})
        proposals.append({"action": "regenerate", "reason": "No answer text was produced.", "evidence_required": True})
    elif len(answer.strip()) < 40:
        flags.append({"code": "very_short_answer", "severity": "review", "detail": "The response is unusually short; check whether it answers the full request."})

    if repeated:
        flags.append({"code": "repeated_sentences", "severity": "review", "count": len(repeated)})
        proposals.append({"action": "remove_or_reconcile_repetition", "reason": "Repeated sentences were detected.", "evidence_required": False})
    if contradictions:
        flags.append({"code": "possible_internal_contradiction", "severity": "high", "count": len(contradictions)})
        proposals.append({"action": "review_conflicting_statements", "reason": "Resolve the flagged statements using context and cited evidence.", "evidence_required": True})
    if uncited:
        flags.append({"code": "uncited_or_invalid_claims", "severity": "high", "count": uncited})
        proposals.append({"action": "add_valid_support_or_qualify", "reason": "Some factual claims lack valid citations.", "evidence_required": True})
    if weak:
        flags.append({"code": "weak_or_incomplete_evidence", "severity": "review", "count": weak})
        proposals.append({"action": "recheck_claim_support", "reason": "Some claims have weak lexical or incomplete numeric support.", "evidence_required": True})
    if numeric_conflicts:
        flags.append({"code": "possible_numeric_conflicts_in_sources", "severity": "review", "count": len(numeric_conflicts)})
        proposals.append({"action": "verify_units_dates_and_scope", "reason": "Retrieved sources contain possible numeric disagreements.", "evidence_required": True})

    # This is only a transparent lexical coverage diagnostic, not a completeness score.
    if question_terms and answer.strip() and lexical_coverage < 0.15:
        flags.append({"code": "low_question_term_coverage", "severity": "review", "coverage": round(lexical_coverage, 3)})

    deductions = (
        (20 if not answer.strip() else 0)
        + min(20, len(repeated) * 5)
        + min(25, len(contradictions) * 10)
        + min(20, uncited * 4)
        + min(10, weak * 3)
        + min(10, len(numeric_conflicts) * 2)
    )
    score = max(0, 100 - deductions)
    return {
        "schema": "nova-answer-quality-v1.6",
        "status": "completed",
        "quality_score": score,
        "score_type": "heuristic_diagnostic_not_accuracy_probability",
        "metrics": {
            "character_count": len(answer),
            "sentence_count": len(sentences),
            "unique_sentence_count": len(set(normalized)),
            "repeated_sentence_groups": len(repeated),
            "possible_internal_contradictions": len(contradictions),
            "uncited_or_invalid_claims": uncited,
            "weak_or_incomplete_evidence_claims": weak,
            "possible_source_numeric_conflicts": len(numeric_conflicts),
            "question_term_coverage": round(lexical_coverage, 3) if question_terms else None,
        },
        "flags": flags,
        "repeated_sentences": repeated[:20],
        "contradiction_candidates": contradictions,
        "correction_proposals": proposals,
        "limitations": [
            "The score is a heuristic triage signal, not a probability of correctness or a model-quality benchmark.",
            "Lexical coverage does not establish that every part of a question was answered.",
            "Negation-based contradiction detection can miss conflicts and produce false positives.",
            "Evidence alignment inherits the limitations of the evidence-verification layer.",
            "No answer is rewritten and no unsupported correction is generated automatically.",
        ],
    }
