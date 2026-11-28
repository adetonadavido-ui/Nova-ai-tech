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

## Knowledge base foundation
- `knowledge.py` extracts TXT, Markdown, PDF and DOCX text and creates overlapping chunks.
- `sql/001_knowledge_base.sql` defines owner-scoped document/chunk tables, pgvector similarity search and row-level security.
- This SQL is a template for a **dedicated NOVA Supabase project**. It has not been applied.
- Uploads, embeddings, retrieval and source-cited answers are not enabled until NOVA has its own authenticated database and private storage bucket.
- Do not apply the migration to the separate APEX-FOOTBALL project.

## Production checklist
Set exact CORS origins, shared rate limiting, user authentication and authorization, private storage, quotas, monitoring, and provider privacy controls before public launch. Keep all provider and database service keys in hosting secrets only.
