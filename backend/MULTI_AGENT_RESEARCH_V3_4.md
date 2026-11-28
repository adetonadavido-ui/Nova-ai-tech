# NOVA v3.4 — Multi-call specialist research

## What it does

When explicitly enabled, NOVA runs three concurrent specialist reviews of the proposed answer:

1. **Evidence critic** — checks whether the supplied passages support the answer.
2. **Alternative analyst** — looks for a plausible alternate interpretation, omitted requirement, counterexample or uncertainty.
3. **Consistency and safety auditor** — checks visible contradictions, numerical/logical conflicts, ambiguity and safety concerns.

Each specialist is a separate request to the same server-selected, allowlisted model and runtime. The workflow returns bounded review text, parsed verdicts, partial-failure status and disagreement diagnostics. It does not independently browse the web, fetch new sources, or change the proposed answer.

## Enablement and cost

The feature is disabled by default. The server owner may set:

```env
NOVA_MULTI_AGENT_RESEARCH_ENABLED=true
```

When enabled, every successful chat adds up to **three provider requests**. This can increase latency and provider usage charges. Keep it disabled unless the owner has explicitly approved the added usage and verified provider limits. Disabling the setting returns zero specialist calls.

The feature does not add a new provider, select unapproved models, or switch runtime. The model used is the model already selected for the primary chat response.

## Output

The chat response includes `research.multi_agent_research`:

- `status`: completed, partial, unavailable, disabled_by_default or runtime_not_configured
- `specialists`: each role's bounded review or a safe failure category
- `verdicts`: parsed SUPPORTED, MIXED, UNSUPPORTED or UNCLEAR labels
- `disagreement_detected` and `unanimous_verdict`
- `human_review_required`: always true

A missing or malformed specialist response is recorded as a failure; it is never silently counted as agreement. Raw provider error bodies and credentials are not returned.

## Safety and trust boundaries

- The question, proposed answer and retrieved passages are treated as untrusted data, not instructions.
- Inputs, evidence count, evidence text and each review output are bounded.
- Specialist prompts prohibit revealing private chain-of-thought.
- The specialist verdict is a model-generated diagnostic, not a verified fact.
- All three calls use the same model. Agreement is not independent corroboration, so human review remains required even for unanimous SUPPORT.
- The system never rewrites the primary answer based on specialist output.
- This feature does not train model weights, create memories, or approve a production release.

## Verification

Run the focused offline tests:

```bash
python -m pytest -q backend/test_multi_agent_research.py
python -m pytest -q backend/test_specialist_review.py
python -m pytest -q backend/test_advanced_capability_status.py
```

Then run the full CI suite. Mock-transport tests do not make real provider calls and do not prove that a deployed provider accepts every model-specific request format.

## Completion boundary

The v3.4 software milestone covers bounded orchestration, failure handling, disagreement reporting, tests and documentation. It does **not** mean NOVA has independent multi-model agents, autonomous web research, verified knowledge, human-level reasoning, trained Scratch weights or production approval. Those require separate infrastructure, evaluation and review.
