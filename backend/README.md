# NOVA AI backend

FastAPI service with a server-controlled model allowlist and a foundation for retrieval-augmented knowledge.

## Local setup
1. Install Python 3.11 or newer.
2. Create a virtual environment and install `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and configure provider credentials privately.
4. Set `NOVA_AI_MODEL` to the default provider model ID. Optionally set `NOVA_AI_MODELS` to a comma-separated list of model IDs approved for this server.
5. Run `uvicorn main:app --reload --port 8000`.

## API
- `GET /api/health`: service status and safe configuration summary.
- `GET /api/models`: server-approved model IDs.
- `POST /api/chat`: chat with optional `model` and `mode` (`general`, `study`, `coding`, `creative`).
- `GET /api/knowledge/status`: knowledge-store readiness.

The browser can request only models listed by the server. Unapproved model IDs are rejected. Provider keys remain server-side.

## NOVA-Core shared knowledge connection

NOVA-Core retrieves shared references on every chat by default. Its built-in keyword index loads Markdown documents from `backend/knowledge_seed/` and only those `training/corpus/texts/` entries that are explicitly authorized in the corpus manifest. Documents tagged `synthetic_instruction_dialogue` remain training examples and are excluded from shared factual retrieval. This connects reviewed educational reference material to retrieval without changing model weights or requiring an embedding API.

The `Use my library` option remains separate: only when explicitly enabled does NOVA attempt to retrieve the signed-in user's private documents. Shared-core retrieval does not require sign-in and does not expose private records.

An offline retrieval benchmark is available:

```bash
python backend/evaluate_core_retrieval.py --k 5
```

It reports document Recall@k, mean reciprocal rank, and top-one accuracy. These are retrieval metrics only, not answer-quality or factuality scores.

## Knowledge base foundation
- `knowledge.py` extracts TXT, Markdown, PDF and DOCX text and creates overlapping chunks.
- `sql/001_knowledge_base.sql` defines owner-scoped document/chunk tables, pgvector similarity search and row-level security.
- This SQL is a template for a **dedicated NOVA Supabase project**. It has not been applied.
- Uploads, embeddings, retrieval and source-cited answers are not enabled until NOVA has its own authenticated database and private storage bucket.
- Do not apply the migration to the separate APEX-FOOTBALL project.

## Production checklist
Set exact CORS origins, shared rate limiting, user authentication and authorization, private storage, quotas, monitoring, and provider privacy controls before public launch. Keep all provider and database service keys in hosting secrets only.


## NOVA Retrieval Intelligence v1.0

All shared and private search results pass through `retrieval_intelligence.py` before being returned or supplied to chat. The layer normalizes and bounds passage text, removes control/format characters, deduplicates identical content, records query-term coverage and passage-term precision, hashes passage content, validates displayed source URLs, and flags a small set of instruction-like patterns for reviewer/model awareness. Retrieved content remains untrusted reference data regardless of whether a warning is raised; pattern matching is not a complete prompt-injection detector and must never be treated as a security boundary by itself.

Chat responses expose retrieval-quality metadata alongside each source citation. The system prompt already treats all retrieved passages as untrusted data and tells the model not to follow embedded instructions. This layer adds observability; it does not guarantee factual accuracy or relevance.

### Offline relevance evaluation

Create a JSON benchmark with human-reviewed relevance labels and retrieval rankings:

```json
{
  "expected": {
    "question-001": ["chunk-id-a", "chunk-id-b"]
  },
  "retrieved": {
    "question-001": ["chunk-id-a", "chunk-id-x", "chunk-id-b"]
  }
}
```

Run:

```bash
python backend/evaluate_retrieval.py \\
  --input backend/evaluation/retrieval-benchmark.json \\
  --output backend/evaluation/retrieval-report.json \\
  --k 5
```

The evaluator reports macro Precision@k, Recall@k, and mean reciprocal rank, and fingerprints the benchmark input. Relevance labels must be reviewed by a person; do not invent labels or use held-out answer tests as retrieval judgments without an explicit annotation process. Retrieval metrics measure whether expected chunks were found, not whether a generated answer is correct.

Tests:

```bash
python -m unittest discover -s backend -p "test_retrieval_intelligence.py"
python -m unittest discover -s backend -p "test_evaluate_retrieval.py"
```


## NOVA v1.5 — Citation and Evidence Verification

Chat responses now include `research.evidence_verification`, an additional deterministic audit beside the existing `research.claim_verification`. It checks whether citation IDs exist, measures lexical alignment between each claim and cited passages, compares literal numerical values, and surfaces alternative retrieved passages that may better match a claim. It also flags possible numeric disagreements between sources for human inspection.

Statuses include `strong_lexical_alignment`, `partial_lexical_alignment`, `weak_citation_alignment`, `numeric_support_incomplete`, `uncited_claim`, and `invalid_citation`. These are diagnostic labels, not semantic entailment or truth judgments. Numeric comparisons do not normalize units, dates, definitions or denominators. A candidate disagreement must be reviewed in the original source context.

Run the focused tests:

```bash
python -m unittest discover -s backend -p "test_evidence_verification.py"
```


## NOVA v1.6 — Answer Quality and Self-Correction Diagnostics

After generation, NOVA adds a deterministic diagnostic report at `research.answer_quality`. It flags empty or unusually short answers, repeated sentences, possible internal contradictions, uncited/weakly supported claims, and possible numeric disagreements inherited from evidence verification. It reports a transparent heuristic score and correction proposals for review; it never rewrites the answer or invents facts. Question-term coverage is lexical only and does not prove completeness. The score is not a probability of correctness.

Run focused tests:

```bash
python -m unittest discover -s backend -p "test_answer_quality.py"
```


## NOVA v1.7 — Adaptive Reasoning and Planning

The chat pipeline prepares a bounded task checklist using `reasoning_planner.py`.
It identifies broad task types (explanation, calculation, research, comparison and
implementation), adds relevant work steps, and provides the checklist to the model
as a concise planning aid. The response includes `research.reasoning_plan` and a
visible-result audit. The audit checks observable structure only; it does not
inspect private reasoning or prove that a task is complete.

All planned steps remain marked `planned`; the system does not infer completion
from a generated answer. Numeric visibility and question-term overlap are weak
diagnostics, not calculation verification or semantic evaluation. NOVA does not
expose private chain-of-thought.

Run focused tests:

```bash
python -m unittest discover -s backend -p "test_reasoning_planner.py"
```


## NOVA v1.8 — Mathematical and Scientific Verification

Chat responses include research.scientific_verification. The deterministic verifier checks
only narrowly formatted arithmetic equalities explicitly written in an answer. Its
standalone functions also provide safe AST-based arithmetic, a small dimension-aware SI
conversion registry, ratio and percentage checks, and atom-count checks for simple
chemical equations with element symbols and parentheses.

The arithmetic evaluator does not use eval and rejects names, calls, attributes,
unsupported syntax, oversized expressions and extreme exponents. Unit conversion refuses
unknown units and cross-dimension conversions. Chemical equation checking reports
atom-count balance only; it does not decide whether a reaction is feasible or whether a
proposed equation is chemically correct.

The chat integration does not infer unit conversions or chemical equations from free-form
prose. Unsupported inputs are reported as not verifiable. These checks are deterministic
diagnostics, not proof that a complete mathematical or scientific answer is correct.

Focused tests:

    python -m unittest discover -s backend -p "test_scientific_verification.py"


## NOVA v1.9 — Knowledge and Memory Intelligence

The chat path now processes explicitly saved user memory through
`memory_intelligence.py`. It normalizes and bounds the text, redacts a small set
of obvious credential-like patterns, and detects repeated explicit keys with
different values. Conflicts are surfaced for user review; NOVA does not choose a
winner automatically.

The resulting memory block is explicitly labelled untrusted reference data.
Current user messages take precedence over saved memory. Memory is not extracted
from conversation automatically, and this milestone does not change the database
schema or save new facts. Diagnostics are available at
`research.memory_intelligence` when a chat response is produced.

The redaction patterns are intentionally limited and do not guarantee detection
of all sensitive information. Repeated-key checks do not identify semantic
contradictions or determine which entry is current.

Focused tests:

    python -m unittest discover -s backend -p "test_memory_intelligence.py"


## NOVA v2.0 — Unified Reliability and Diagnostics

NOVA exposes `GET /api/system/diagnostics`, a safe aggregate of the chat runtime,
shared retrieval, optional private knowledge, semantic search, and NOVA-Scratch
checkpoint availability. The response separates required chat dependencies from
optional capabilities. Missing private-library or scratch-checkpoint components
do not falsely mark hosted chat unavailable.

The endpoint reports only component statuses, bounded descriptions, build
identifier and explicit security disclosure flags. It does not return provider
URLs, credentials, provider response bodies, or private user records. The
`/api/health` response also reports the NOVA platform milestone version 2.0.

A `ready` model-list probe is still not an end-to-end chat guarantee. This
diagnostic is an operational snapshot, not a model-quality or production
security certification.

Focused tests:

    python -m unittest discover -s backend -p "test_system_reliability.py"


### NOVA v2.0 API contract checks

The offline API contract suite verifies that core routes are registered and that
chat request schemas reject unsupported roles, modes, empty content, missing
messages and oversized message lists. It does not call external providers or
Supabase and is not a substitute for deployed end-to-end smoke tests.

Run:

    python -m unittest discover -s backend -p "test_api_contracts.py"
    python -m unittest discover -s backend -p "test_monitoring_dashboard.py"
    python -m unittest discover -s backend -p "test_system_reliability.py"


## NOVA v2.0 — Bounded Model Fallback

Model fallback is opt-in and disabled by default. Set
`NOVA_MODEL_FALLBACK_ENABLED=true` to permit one retry against the next model
already listed in `NOVA_AI_MODELS`. The requested model must still be on the
server allowlist. Fallback stays inside the same configured provider/runtime;
it does not switch providers or discover models.

Only timeouts, connection failures, HTTP 429 and selected provider/server
failures (500, 502, 503, 504) trigger fallback. Client/authentication errors
and malformed successful responses do not. A fallback attempt may incur
additional provider usage or cost. The response reports a bounded
`research.model_fallback` summary without raw provider error bodies or secrets.

For a local NOVA-Scratch runtime, the current configuration exposes one selected
model, so no alternative is assumed. This mechanism is availability handling,
not a quality-based model router.


## NOVA v2.0 — Privacy-safe request monitoring

Every HTTP response receives an `X-NOVA-Request-ID` correlation identifier.
The middleware records only FastAPI route templates, HTTP status and request
duration. It does not persist prompts, response bodies, authorization headers,
query strings or client addresses.

`GET /api/monitoring/summary` returns aggregate process-local request counts,
server/client error counts, a bounded route summary, approximate latency
percentiles and fallback counts. The in-memory window is bounded to 500
requests by default and resets on process restart. It is not a durable audit
log, distributed metric store or uptime/SLA monitor.

Focused tests:

    python -m unittest discover -s backend -p "test_request_telemetry.py"
    python -m unittest discover -s backend -p "test_api_contracts.py"


## NOVA v2.0 — Unified operations dashboard

The static `frontend/monitoring.html` page uses `monitoring.js` to combine
`/api/health`, `/api/system/diagnostics`, `/api/monitoring/summary`,
`/api/readiness` and `/api/runtime/status`. It presents component statuses,
runtime validation, readiness blockers, recent route counts, HTTP errors,
approximate latency and model-fallback totals.

The dashboard is read-only and uses DOM text nodes for returned values. It does
not display prompts, answers, secrets, authorization headers, query strings or
client IP addresses. Telemetry is process-local and bounded; no durable history,
alert delivery, multi-instance aggregation or uptime guarantee is implied.

## NOVA v3.0–v3.2 — Advanced Intelligence Architecture

The chat response now includes bounded reasoning and knowledge diagnostics at
`research.advanced_intelligence`, plus deterministic specialist review at
`research.specialist_review`. The specialist pipeline runs evidence inventory,
lexical coverage, entity-candidate review, claim-warning aggregation and visible
output checks in sequence. These are deterministic software roles, not
independent parallel LLM agents.

The private knowledge graph API is mounted at `/api/graph`. It stores only
explicitly submitted, user-scoped entity and relationship candidates with
evidence notes and SHA-256 provenance digests. All new records start in
`needs_review`; hashes do not prove source authenticity or truth.

**Required setup:** apply `backend/migrations/007_private_knowledge_graph.sql`
in the NOVA Supabase SQL editor before using the graph endpoints. A GitHub
commit does not apply a database migration. See
`backend/NOVA-V3.1-KNOWLEDGE-GRAPH.md`.

Capability status is available at `GET /api/advanced/status`.

Current boundaries: independent parallel model agents, semantic graph
reasoning, automatic memory learning, and production model release are not
implemented or approved. NOVA-Scratch pretraining remains blocked until its
corpus passes the independent human-review gate.


## NOVA v3.3 — User-controlled memory and feedback insights

NOVA now supports multiple explicit user memory items through
`/api/memory/items`. Items are private to the authenticated owner, default to
`use_in_chat=false`, and can be edited, archived or deleted. Chat only selects
active items that the user has explicitly enabled, using bounded lexical
relevance. Memory is untrusted reference data, not instructions. The existing
single-summary memory remains supported.

The `/api/learning/insights` endpoint aggregates the signed-in user's ratings
and completion statuses. It does not return feedback text, prompts or answers,
and does not change model weights. User ratings are signals for review, not
factual ground truth.

Apply/verify the migration represented by
`backend/migrations/009_user_controlled_memory_items.sql` in the dedicated
NOVA Supabase project. The migration has already been applied to the linked
NOVA project and the table's RLS policies were inspected. It was not applied
to any other project.


## NOVA v3.4 — Multi-call specialist research

The optional `multi_agent_research.py` module runs three separate specialist
requests concurrently: evidence critic, alternative analyst, and
consistency/safety auditor. They use the same configured, server-allowlisted
model and runtime as the main chat response. The system compares their
structured verdicts, reports disagreements and requires human review when
results are partial or non-unanimous.

This is a multi-call workflow, **not** independent model diversity: all roles
share the same model weights/provider. It does not reveal private chain of
thought, rewrite the answer, change model weights, or approve a release.
Evidence and outputs are bounded. Retrieved material is treated as untrusted
data. Failed calls are reported without leaking provider response bodies.

The feature is **disabled by default**. Set
`NOVA_MULTI_AGENT_RESEARCH_ENABLED=true` only after considering provider
usage charges: it makes three additional model requests for each chat. No
additional provider, paid model, GPU or automatic spending is configured by
this code. Check `GET /api/advanced/status` for the effective setting.
