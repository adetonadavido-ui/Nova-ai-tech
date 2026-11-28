# NOVA v3.2 — Specialist Review Pipeline

NOVA runs a deterministic sequence of bounded review roles after answer generation:
- Evidence scout: inventories retrieved evidence and source labels.
- Coverage analyst: reports lexical topic coverage and possible gaps.
- Entity auditor: flags named-entity candidates that need source checking.
- Skeptic: aggregates claim-verification warning counts.
- Quality auditor: records the visible-result audit status.

The output is attached to `research.specialist_review`.

These are software review functions over one model response, not independent
LLM agents, not parallel workers and not an autonomous research team. They do
not call additional model providers or create additional provider costs.
Every check is bounded and diagnostic. No result automatically upgrades a
claim, entity, source or model to verified status.

Focused tests:

```bash
python -m pytest -q backend/test_specialist_review.py backend/test_advanced_intelligence.py
```
