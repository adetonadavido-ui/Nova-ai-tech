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

NOVA-Core retrieves shared references on every chat by default. Its built-in keyword index loads Markdown documents from both `backend/knowledge_seed/` and `training/corpus/texts/`. This connects the original NOVA-Scratch corpus to retrieval without changing model weights or requiring an embedding API.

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
