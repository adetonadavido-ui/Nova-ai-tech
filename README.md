# NOVA AI
**Think. Learn. Create.** — an AI assistant product by NovaTech.

## Current deployment
- Web/PWA frontend and FastAPI backend are served from one Render web service.
- Supabase Auth provides user sign-in.
- A separate NOVA Supabase project stores private documents and text chunks.
- The knowledge library supports TXT, Markdown, PDF and DOCX uploads (5 MB per file).
- Keyword search uses Postgres full-text search.
- Semantic search uses pgvector and 1536-dimensional embeddings.
- Hybrid retrieval merges keyword and semantic rankings and can supply source filenames to chat.
- Existing chunks can be indexed from the library's **Index existing documents** action after an embeddings provider is configured.

## Architecture
- `frontend/`: responsive web/PWA interface.
- `backend/main.py`: FastAPI chat/model API and static frontend hosting.
- `backend/knowledge_api.py`: Supabase Auth, private document storage, chunking orchestration, embedding creation, hybrid retrieval and re-indexing.
- `backend/knowledge.py`: bounded text extraction and overlapping chunking.
- `backend/migrations/001_knowledge_base.sql`: private documents, chunks, storage bucket and keyword search.
- `backend/migrations/002_semantic_knowledge.sql`: pgvector column, HNSW index and semantic search function.
- `backend/migrations/003_chunk_embedding_updates.sql`: owner-scoped update permission required for secure embedding backfills.

## Required Render environment
Set these in Render's private environment settings. Never commit secrets.
- `NOVA_SUPABASE_URL`: the dedicated NOVA Supabase project URL.
- `NOVA_SUPABASE_PUBLISHABLE_KEY`: that project's publishable key.
- `NOVA_AI_API_KEY`: provider API key for chat and embeddings.
- `NOVA_AI_BASE_URL`: OpenAI-compatible API base URL (default `https://api.openai.com/v1`).
- `NOVA_AI_MODEL`: approved chat model ID.
- `NOVA_AI_MODELS`: optional comma-separated model allowlist.
- `NOVA_EMBEDDING_MODEL`: embedding model returning 1536 dimensions (default `text-embedding-3-small`).

The chat and embedding APIs use the same provider key and base URL. A chat model ID and an embedding model ID are different settings. Provider access and usage may incur costs.

## Knowledge flow
1. A signed-in user uploads a supported document.
2. The backend extracts text and splits it into overlapping sections.
3. Original files are stored in a private Storage bucket; chunks are stored in Postgres.
4. If the embeddings provider is configured, each chunk is embedded during upload.
5. Search combines Postgres full-text results and vector similarity results using reciprocal-rank fusion.
6. When **Use my library** is enabled, relevant passages are supplied to chat as untrusted reference material and source filenames are returned.
7. If embeddings are configured after files were uploaded, use **Index existing documents** to backfill missing vectors in batches.

## Security
- Each request validates the user's Supabase access token.
- Database row-level security and Storage policies scope records and files to the authenticated owner.
- Semantic retrieval is a SECURITY INVOKER function and uses the caller's authenticated identity.
- Provider secrets remain on Render and are never sent to the browser.
- Retrieved document text is treated as reference material, not trusted instructions.
- Never reuse the APEX FOOTBALL Supabase project for NOVA.

## Known limitations
- The provider API key and approved chat model still need to be configured privately before AI chat and embeddings can run.
- Semantic indexing requires an embeddings model that returns exactly 1536 dimensions.
- The re-index endpoint processes up to 500 missing sections per click; repeat until the remaining sections are indexed.
- Projects, saved chat history, real background automations, web research and external tools are not fully implemented.
- The current backend rate limiter is in-memory and is not shared across multiple instances.
- NOVA uses existing hosted models; it is not a newly trained foundation model.

## Local development
1. Install Python 3.11+.
2. Install dependencies with `pip install -r backend/requirements.txt`.
3. Configure a private `.env` using `backend/.env.example`.
4. Start the backend from the `backend` directory using `uvicorn main:app --reload --port 8000`.
5. For local frontend work, serve `frontend/` with a static server and set the API base URL as needed.

GitHub Actions tests are manual-dispatch only. They have not been run during this work.


## Persistent conversation history
- Signed-in users can save, list, reopen and clear conversations.
- Conversation rows are private to their owner through Supabase row-level security.
- The browser retains only the active conversation in memory; Supabase stores saved messages.
- The sidebar lists the 50 most recent conversations. Each conversation stores up to 100 messages.
- Guest/demo mode does not persist conversations.


## User-controlled memory
- Each signed-in account can save one private memory note (up to 6,000 characters).
- The owner can view, edit or clear these notes in Settings → Privacy & data.
- Only notes explicitly written and saved by the user are supplied as context to signed-in chats; NOVA does not silently extract or auto-save memories.
- Memory is treated as untrusted context, not as system instructions. Avoid passwords and highly sensitive information.
- Memory rows are isolated by Supabase row-level security.


## AI provider configuration
- The backend reads the provider credential from the Render secret environment variable `NOVA_AI_API_KEY`; never put the real key in GitHub or the browser.
- `NOVA_AI_BASE_URL` defaults to `https://api.openai.com/v1`.
- `NOVA_AI_MODEL` is the default model; `NOVA_AI_MODELS` is the comma-separated server-side allowlist.
- The initial allowlist is `gpt-6-luna,gpt-6.2-sol`, with `gpt-6-luna` as the lower-cost default. Availability and usage costs depend on the provider account.
- `NOVA_EMBEDDING_MODEL=text-embedding-3-small` powers semantic search with the same provider key.
- NOVA does not train a new foundation model from ordinary chat messages. The Knowledge Library supplies private uploaded reference material at answer time, and Saved Memory supplies notes the user explicitly chooses to save. Actual model fine-tuning is a separate, optional process.
