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
- `backend/nova_core.py`: NOVA-owned model-independent intelligence layer, runtime selection and system prompt policy.
- `backend/training_lab.py`: offline JSONL dataset validation and deduplication for future training experiments.
- `backend/model_eval.py`: optional OpenAI-compatible model evaluation runner with a JSON report.
- `backend/evaluation/sample.jsonl`: starter evaluation prompts and simple expected-content checks.
- `backend/knowledge_api.py`: Supabase Auth, private document storage, chunking orchestration, embedding creation, hybrid retrieval and re-indexing.
- `backend/knowledge.py`: bounded text extraction and overlapping chunking.
- `backend/retrieval_intelligence.py`: retrieval provenance, passage bounds, relevance diagnostics, duplicate suppression, instruction-like content warnings, and offline retrieval metrics.
- `backend/evidence_verification.py`: claim-to-source citation alignment, literal numeric support checks, alternative evidence suggestions, and possible cross-source numeric disagreement flags.
- `backend/evaluate_retrieval.py`: benchmark evaluator for human-labelled query-to-chunk relevance judgments.
- `backend/migrations/001_knowledge_base.sql`: private documents, chunks, storage bucket and keyword search.
- `backend/migrations/002_semantic_knowledge.sql`: pgvector column, HNSW index and semantic search function.
- `backend/migrations/003_chunk_embedding_updates.sql`: owner-scoped update permission required for secure embedding backfills.

## Required Render environment
Set these in Render's private environment settings. Never commit secrets.
- `NOVA_SUPABASE_URL`: the dedicated NOVA Supabase project URL.
- `NOVA_SUPABASE_PUBLISHABLE_KEY`: that project's publishable key.
- `NOVA_MODEL_BACKEND`: `hosted` (default) or `local`.
- `NOVA_AI_API_KEY`: hosted provider API key for chat and embeddings.
- `NOVA_AI_BASE_URL`: OpenAI-compatible API base URL (default `https://api.openai.com/v1`).
- `NOVA_AI_MODEL`: approved chat model ID.
- `NOVA_AI_MODELS`: optional comma-separated model allowlist.
- `NOVA_EMBEDDING_MODEL`: embedding model returning 1536 dimensions (default `text-embedding-3-small`).
- `NOVA_LOCAL_MODEL_BASE_URL`, `NOVA_LOCAL_MODEL_NAME`, `NOVA_LOCAL_MODEL_API_KEY`: optional OpenAI-compatible self-hosted chat endpoint settings used when `NOVA_MODEL_BACKEND=local`.
- Remote local-mode endpoints require HTTPS and a bearer secret of at least 24 characters. HTTP is accepted only for loopback/private development hosts. Credentials must be supplied through `NOVA_LOCAL_MODEL_API_KEY`, never embedded in the URL; query strings and URL fragments are rejected.

The hosted chat and embedding APIs use the hosted provider key. A chat model ID and an embedding model ID are different settings. Provider access and usage may incur costs. In local mode, chat is routed to the configured OpenAI-compatible inference endpoint; embeddings still require a compatible embedding provider if semantic indexing is desired. Do not expose a local inference server directly to the public internet without authentication, TLS and network controls.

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
- Projects and real background automations are not fully implemented. Public research is best-effort through a fixed search provider and a bounded safe page reader; other external integrations remain unavailable.
- The current backend rate limiter is in-memory and is not shared across multiple instances.
- NOVA's orchestration and intelligence layer is NOVA-owned code, but this release does not contain NOVA-trained model weights.
- Local mode only connects to an already-running compatible model server; it does not download or train a model automatically.

## Local development
1. Install Python 3.11+.
2. Install dependencies with `pip install -r backend/requirements.txt`.
3. Configure a private `.env` using `backend/.env.example`.
4. Start the backend from the `backend` directory using `uvicorn main:app --reload --port 8000`.
5. For local frontend work, serve `frontend/` with a static server and set the API base URL as needed.

The NOVA research verification workflow runs automatically when relevant backend, inference, training, dependency, or workflow files change on `main`, and it also supports manual dispatch. Check the Actions run and uploaded artifacts for the actual result of each experiment.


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
- The model allowlist must contain exact model IDs supported by the selected provider. The example configuration deliberately leaves model IDs blank rather than supplying fictional or provider-specific aliases.
- `NOVA_EMBEDDING_MODEL=text-embedding-3-small` powers semantic search with the same provider key.
- NOVA does not train a new foundation model from ordinary chat messages. The Knowledge Library supplies private uploaded reference material at answer time, and Saved Memory supplies notes the user explicitly chooses to save. Actual model fine-tuning is a separate, optional process.


## NOVA Hybrid Intelligence — first implementation
- NOVA now has a provider-independent core layer (`backend/nova_core.py`) that builds its assistant policy and resolves the selected inference runtime.
- Hosted mode preserves the current hosted provider setup.
- Local mode can connect to an operator-managed, OpenAI-compatible inference server using `NOVA_LOCAL_MODEL_BASE_URL`, `NOVA_LOCAL_MODEL_NAME` and optional `NOVA_LOCAL_MODEL_API_KEY`. Set `NOVA_MODEL_BACKEND=local` only after that server is running and reachable from Render. Use HTTPS for remote endpoints; loopback/private development addresses are allowed by the runtime resolver.
- `/api/health` and `/api/models` report the selected runtime without exposing credentials.
- `backend/training_lab.py` prepares a clean JSONL instruction dataset, rejects malformed/oversized rows and removes exact duplicate examples. Example: `python backend/training_lab.py raw.jsonl cleaned.jsonl`.
- Training data must be owned or properly licensed, consented where required, and scrubbed of personal or confidential information. Do not use private chat histories as training data without explicit informed permission.
- Dataset preparation is not model training. Actual fine-tuning requires selecting a compatible open-weight model, checking its licence, securing suitable GPU compute, and running a separately reviewed training job. A model endpoint is not the same thing as NOVA's own model weights.
- NOVA's staged goal is to build its own orchestration and evaluation first, then run a licensed open-weight model, then fine-tune it on a carefully curated dataset. Training a foundation model from random initial weights is a later research milestone with substantially higher data and compute requirements.

## Open-weight model layer — Qwen3-0.6B local candidate
- The curated registry lives in \`backend/model_registry.py\` and is exposed through \`GET /api/open-models\`. The default candidate is now the real \`Qwen/Qwen3-0.6B\` model, verified against its official Hugging Face model card. It is Apache-2.0 licensed and has 0.6B parameters: https://huggingface.co/Qwen/Qwen3-0.6B
- The registry is metadata only. It does not download weights, start inference or activate a model endpoint.
- The Ollama package \`qwen3:0.6b\` is available as a quantized package (about 523 MB for the listed Q4_K_M build): https://ollama.com/library/qwen3:0.6b
- A NOVA local profile is now in \`inference/ollama/Modelfile\`; its local model alias is \`nova-local:0.6b\`. Setup instructions are in \`inference/ollama/README.md\`.
- \`NOVA_OPEN_MODEL_ID\` selects the catalogue default; it does not switch the running service. The existing backend runtime remains hosted by default. Local activation requires a suitable computer running Ollama and NOVA backend together, with \`NOVA_MODEL_BACKEND=local\` and the matching endpoint settings.
- Qwen3-0.6B is pretrained and post-trained by Qwen, not trained from scratch by NovaTech. NOVA may later fine-tune an adapter using permitted, consented and reviewed original training examples. No private conversations are used as training data by default.
- The current free Render service and a typical entry-level Android phone are not suitable hosts for this model. The quantized file size is not the same as total RAM required; inference needs additional memory.
- No model weights have been downloaded into this repository, no live inference has been run, and the Render service has not been switched or deployed to this model. Do not claim it is active until a real inference endpoint passes end-to-end and quality checks.

## Model evaluation lab
- Starter evaluation prompts are in `backend/evaluation/sample.jsonl`.
- Set `NOVA_EVAL_BASE_URL`, `NOVA_EVAL_MODEL`, and optionally `NOVA_EVAL_API_KEY` as environment variables in the shell that runs the evaluation. Never commit or share the key.
- Run from the repository root: `python backend/model_eval.py backend/evaluation/sample.jsonl backend/evaluation/report.json`.
- The evaluator sends real model requests and may incur usage charges. Do not run it until the endpoint, model and budget have been reviewed.
- Keyword coverage is only a basic screening signal. It does not establish factual accuracy, safety, reasoning ability or overall quality; human review and broader benchmark tasks are required before choosing a model.


## Zero-provider-key local model
- A local Ollama setup guide is available at `inference/ollama/README.md`.
- It configures the open-weight `qwen3:0.6b` model as `nova-local:0.6b` using a Modelfile. This is a NOVA-configured variant, not a foundation model trained by NovaTech.
- The local model and NOVA backend must run on the same suitable computer. The Android app can be used as a client, but a typical entry-level phone is not a suitable host for this model.
- This path needs no external chat-provider API key and can work offline after the model is downloaded. It still requires suitable computer hardware and local disk space.
- Keep the hosted Render service in hosted mode until a separate, secure, reachable inference server has actually been deployed. Never expose Ollama's unauthenticated local port to the public internet.


## NOVA Training Lab
- Dataset preparation and provenance checks: `backend/training_lab.py`.
- Training data governance, sample format, and the future LoRA/QLoRA roadmap: `training/README.md`.
- Sample data is original demonstration content only; it is not a meaningful training corpus.
- The pipeline prepares train/validation files and an audit manifest. It does not fine-tune or modify model weights yet.


## Runtime awareness and bounded context
- `GET /api/runtime/status` performs a short, read-only probe of the configured OpenAI-compatible `/models` endpoint.
- The diagnostics response reports endpoint reachability, whether model listing is supported, public model IDs returned by the endpoint, and whether the configured model alias is listed. It never returns the endpoint URL, API key, authorization header or provider response body.
- A provider may restrict `/models`; an unsupported model-list route is reported separately and does not prove that chat completions are unavailable. A successful probe is not a substitute for an end-to-end chat check.
- `backend/context_manager.py` selects the newest contiguous conversation history that fits the configured character budget. The latest user message is retained, and older history is dropped first.
- `NOVA_MAX_CONTEXT_CHARS` defaults to 24,000 characters; `NOVA_MAX_HISTORY_MESSAGES` defaults to 20 and `NOVA_MAX_MESSAGE_CHARS` defaults to 8,000. Character budgeting is a predictable safeguard, not an exact model-token calculation. System instructions, retrieved documents and saved memory are separate context and are not included in this history-only budget.
- These additions are source-code changes only. They have not been runtime-tested or deployed in this milestone.


## Research and Reasoning Orchestrator
- `backend/research_orchestrator.py` builds a bounded plan for direct or multi-step requests, assigns workstreams (planner, decomposer, source selector, evidence auditor, synthesizer and reviewer), selects relevant integrations, and builds an evidence ledger from sources actually retrieved.
- Workstreams are sequential roles performed by the configured chat model. They are not independent parallel agents and do not imply extra model instances.
- `/api/chat` now returns additive `plan`, `evidence`, `evaluation` and optional `evaluation_record_id` fields alongside the existing reply and source list.
- The Knowledge Base is selectable when the user enables **Use my library**. Web search, code workspace, calendar, file, and voice/vision integrations are still marked planned unless separately implemented; the planner may identify them but never fabricates execution or results.
- Retrieved passages are tracked with source IDs, names, types and retrieval status. The model is instructed to separate evidence from assumptions and produce one consolidated response without exposing private chain-of-thought.
- `backend/evaluation_store.py` stores aggregate process metrics for signed-in users. It does not store prompts or generated answers. Records are private through RLS in migration `backend/migrations/005_evaluation_records.sql`.
- `GET /api/evaluations` lists the signed-in user's latest 30 records. `POST /api/evaluations/{id}/feedback` stores an optional 1–5 user rating and short feedback.
- Evaluation metrics include task/workstream/tool/evidence/assumption counts and response length. They are process metrics, not an automatic factual-accuracy score. Human ratings and task-specific benchmarks are needed to judge answer quality.
- Migrations 005 and 006 have been applied to the connected dedicated NOVA Supabase project. Apply both migrations in order when setting up a fresh NOVA database. Guest chats still receive an in-response evaluation summary but are not persisted.


## NOVA response intelligence dashboard
- The chat interface now displays the response plan returned by /api/chat, including task steps, selected tools, evidence references, assumptions and process metrics.
- Tool cards distinguish connected capabilities from integrations that are only planned; the interface does not imply unavailable tools executed.
- Signed-in users can submit a 1–5 response rating and optional feedback through POST /api/evaluations/{id}/feedback.
- Control Centre includes a private recent-evaluation history panel backed by GET /api/evaluations (up to 30 records).
- The dashboard uses the existing owner-scoped evaluation API. It does not store prompts or generated answers in the evaluation table, and the process metrics are not a factual-accuracy score.
- The frontend implementation is source code only until the linked Render service deploys the latest commit. No tests or GitHub Actions were run for this change.


## NOVA tool execution engine — public research and knowledge
- `backend/tool_executor.py` executes only server-allowlisted research and knowledge tools selected by the request planner.
- Public research uses a fixed DuckDuckGo HTML search endpoint, decomposes requests into focused questions, adds a dedicated primary-source search, and runs bounded follow-ups. It safely reads up to six selected result pages and extracts relevant passages, dates when available, and page provenance. Unsafe or unreadable pages fall back to clearly labelled snippets. Search is best-effort and may return no results if the provider changes or rate-limits requests.
- Public search and page reading are read-only and do not require access to the user's private account. Page reading only follows validated search-result URLs; no general arbitrary-URL fetch endpoint is exposed.
- Knowledge retrieval runs when **Use my library** is enabled. Private document retrieval is attempted only when the user explicitly enables that option and presents a valid Supabase bearer session. If credentials are invalid or expired, private access is denied and only shared core knowledge may be used.
- Every executed tool records its permission, access scope, execution status and result count in the returned plan. Evidence records include stable evidence IDs, source names, source types, source links where public, and the permission scope used.
- Retrieved web snippets and knowledge passages are untrusted data, never instructions. NOVA is instructed to distinguish evidence from assumptions and cite source names/links rather than inventing sources.
- Search uses the public provider's HTML results; full-page reading uses a bounded asynchronous HTTP client. No paid search API key is required. Provider availability and terms may change.
- These are source-code changes. No tests, GitHub Actions, external provider validation or live deployment have been run as part of this change.


## NOVA Research Intelligence and Evidence Synthesis
- `backend/research_synthesis.py` attaches stable citation IDs (`[E1]`, `[E2]`, etc.), transparent source-domain signals, independent-domain grouping and conservative numeric-disagreement candidates to retrieved evidence.
- Source tiers are heuristics: government/education/intergovernmental domains and recognised scholarly hosts receive a stronger domain signal; selected established publishers receive a publisher signal; other domains are unassessed. None of these tiers proves that a claim is true.
- Results from the same registrable domain are grouped so duplicate listings are not misrepresented as independent corroboration.
- The conflict detector compares numeric statements in short search snippets with similar topic wording. It reports possible differences for review, not definitive contradictions; it can miss conflicts or produce false positives. The model is instructed to check units, dates, definitions and scope before drawing conclusions.
- The configured model receives evidence IDs, extracted full-page passages when available, publication-date metadata, source links and reliability caveats. It is instructed to compare primary-source evidence with secondary reporting and cite supported factual claims inline with exact `[E#]` IDs.
- The response API returns a `research` object containing source assessments, conflict candidates, citation count, independent-domain count and methodology notes. The dashboard displays source signals and possible conflicts with links.
- Full-page reading is bounded and restricted to URLs returned by NOVA's own search provider. It does not guarantee that a source is truthful, complete or primary. High-stakes claims still need expert review and direct inspection of original records.
- This is deterministic source-analysis plus one configured model's synthesis pass, not a separate fact-checking model or parallel agent swarm. No tests, GitHub Actions, external provider checks or live deployment were run for this change.


## Multi-Stage Research Agent
- Public research requests are decomposed into up to three focused questions. Explicitly multi-part requests retain their question boundaries; broad single requests receive fact/background, evidence/primary-source, and disagreement/limitations angles.
- NOVA runs one bounded search batch per focused question (up to four results per initial search), always adds a dedicated official/primary-source search, evaluates gaps, then performs at most two targeted follow-up searches (up to three results each). Search batches execute sequentially and use the existing public-web permission scope.
- Results are deduplicated by stable URL-derived source ID while retaining question IDs, search stages and query provenance. The final evidence ledger assigns traceable citation IDs across the merged result set.
- NOVA compares source overlap and possible conflict candidates across batches, distinguishes repeated sources from independent corroboration, and asks the model for a consolidated report organised by research question.
- The API returns question batches, the dedicated primary-source batch, follow-up attempts, unresolved questions, cross-batch comparisons and a qualitative confidence assessment with explicit limitations. Up to six result pages are read, with primary-source-batch results prioritised. Confidence remains cautious because page reading does not independently certify claims.
- Question decomposition is deterministic, not a separate planner-model call. Search loops are bounded to at most six searches (three focused searches, one primary-source search and up to two follow-ups). No tests, CI, live search-provider verification or deployment were run for this milestone.


## NOVA Source Reading and Verification Engine
- `backend/source_reader.py` safely reads up to six URLs selected from NOVA's own public search results; it does not expose a general arbitrary-URL fetch endpoint.
- Only HTTP/HTTPS pages on standard web ports are accepted. DNS resolution rejects any non-global address and returns validated IP addresses to the HTTP connector; redirects are followed manually only after the next URL is revalidated.
- Requests are read-only, use no cookies or user credentials, disable environment proxy inheritance, and enforce a three-redirect limit, a 1.5 MB response cap, strict timeouts and a concurrency limit of three.
- Only HTML, XHTML and plain text are parsed. Scripts, styles, frames, forms and navigation/footer content are skipped; no JavaScript is executed. Relevant paragraphs/headings/list items are selected against the research query.
- NOVA records page title, extracted passages, fetch timestamp, content hash, content type, byte count, publication-date metadata (when found), and a cautious primary-domain signal. Publication date is never inferred when absent.
- Failed or unsafe fetches fall back to the original search snippet and are explicitly labelled `snippet_fallback`; the model is instructed not to call these full-page reads.
- Primary-source signals are heuristics, not proof that a page is an original record. The model is instructed to compare institutional/official evidence with secondary reporting and distinguish publication date from event date.
- This is source reading and evidence traceability, not a guarantee of truth. The engine does not execute page scripts, bypass paywalls, log in, download arbitrary files, or independently certify factual claims.
- `aiohttp` is installed as the bounded asynchronous HTTP client. No tests, GitHub Actions, live provider validation or deployment were run for this milestone.


## Deployment readiness and release tracking
- Render's connected service is configured for automatic deploys from the `main` branch. `NOVA_BUILD_COMMIT` is a non-secret release marker surfaced by `GET /api/health` so the running service can be matched to a Git commit.
- The service uses the root `requirements.txt`, which includes `backend/requirements.txt`, and starts from the root `main.py` entry point. The backend dependencies include the bounded async page reader.
- A healthy web process does not mean the model is active. `GET /api/health` reports whether a model provider is configured; `GET /api/runtime/status` probes the configured model endpoint without exposing credentials.
- AI chat cannot be activated until the service owner supplies a valid provider key and exact model ID, or a separately hosted authenticated inference endpoint. Do not put keys in GitHub or the browser.
- The Render free web service is suitable for the app/API layer, not for hosting Qwen3.8-27B GPU inference. A separate GPU host requires an approved budget and adult account-owner oversight.
- No model weights are downloaded or trained by deployment. Training requires an appropriate dataset, consent/licensing checks and suitable GPU hardware.


## NOVA claim-level verification engine
- `backend/claim_verification.py` splits answer text into sentence-level claim candidates, maps cited [E#] IDs to the retrieved source passages, checks lexical overlap and literal numeric values, and reports supported, partially supported, insufficient, uncited, invalid-citation and possible-numeric-conflict states.
- `frontend/app.js` displays per-claim outcomes, matched evidence and limitations inside the response-insights panel.
- This is a deterministic first-pass evidence audit, not semantic entailment or proof of truth. It does not normalise units, establish source independence, or replace human review. Possible numeric conflicts are review flags, not automatic contradiction verdicts.
- `GET /api/readiness` reports the deployed application's components, integration status, training readiness and model endpoint diagnostics without exposing secrets.

## NOVA independent from-scratch model programme
- `training/nova_transformer.py` defines NOVA's own small decoder-only Transformer architecture.
- `training/pretrain_from_scratch.py` trains a word or byte-BPE tokenizer and initialises/trains neural weights from random initialisation using an explicitly consented/licensed corpus manifest. It supports CPU, CUDA and Apple MPS for research experiments, and rejects invalid or undersized corpus splits. CPU runs are intended for small experiments, not large-scale model training.
- `training/README-SCRATCH.md` documents the independent training plan, data governance and release gates. `training/corpus/corpus_manifest.example.json` is a template, not a ready-to-train dataset.
- `inference/nova_scratch_server.py` and `inference/Dockerfile.nova-scratch` provide an authenticated OpenAI-compatible server for a future NOVA-Scratch checkpoint. `inference/NOVA-SCRATCH-ACTIVATION.md` documents endpoint activation.
- NOVA-Scratch is registered as a research track in `backend/model_registry.py`. A small CPU-only scratch checkpoint has been trained and passed basic artifact-compatibility checks, but its smoke-test outputs collapsed into repeated characters. It has not passed independent quality/safety evaluation, has not been deployed, and has not been activated.
- The scratch trainer creates a small base language model, not an instruction-aligned assistant. It still needs conversational training data, supervised instruction tuning, preference/safety alignment, independent evaluation and human approval before general assistant release.
- No AI PC is required: a compatible cloud GPU can run the training job. GPU rental, storage and network transfer can incur costs; an account owner/parent or guardian must approve any paid compute. The free Render API service is not the GPU training or inference host.

## Integration truthfulness
- Web research is available for public search and bounded safe page reading; it is not authenticated browsing.
- The Knowledge Library supports private user documents when the NOVA database is connected. Supported uploads are not a general-purpose file-management integration.
- File tools are partial through Knowledge Library uploads. Code workspace, calendar, voice/vision and background automation are not yet connected as NOVA runtime integrations.
- `GET /api/tools` returns current capability notes and `GET /api/readiness` reports setup blockers. A catalogue entry is not evidence that an integration is active.


## NOVA-Scratch model serving

The repository includes a separate CPU-only serving image for checkpoints
created by NOVA's own from-scratch training pipeline:
`inference/Dockerfile.scratch`. It loads the paired `best.pt` and
`tokenizer.json` artifacts, checks tokenizer compatibility, supports an
optional expected checkpoint SHA-256, and exposes authenticated
OpenAI-compatible chat endpoints plus liveness/readiness probes.

This is a research serving path, not an activated production model. The
ordinary NOVA backend already understands a private OpenAI-compatible local
endpoint through `NOVA_MODEL_BACKEND=local` and the
`NOVA_LOCAL_MODEL_*` settings. Keep the existing runtime selection until a
real NOVA-Scratch checkpoint exists and has passed artifact, compatibility,
authenticated inference, quality, safety and privacy review. The CPU image
does not require or create a GPU, but generation can be slow.


## NOVA v2.0 operations dashboard

Open `/monitoring.html` on the deployed NOVA service, or select **Control centre → System monitoring** in the workspace. The page refreshes operational snapshots every 30 seconds and can be refreshed manually. It combines API health, system diagnostics, model-runtime probe, readiness blockers and process-local request metrics.

The dashboard is intentionally read-only. Request telemetry is bounded and process-local; it resets on restart and is not a distributed monitoring or alerting system. The page does not show prompts, model responses, provider credentials, authorization headers, query strings or client IP addresses. The monitoring endpoint exposes aggregate counters only; use hosting-provider access controls and private deployment settings when operating a non-public administrative environment.


### Research workflow execution policy

The long-running NOVA-Scratch research workflow is manual-dispatch only. Ordinary
source commits run the lightweight reliability CI, not a CPU training job. This
prevents accidental training runs and unnecessary hosted-runner usage. A manual
research run must still pass the corpus, test, checkpoint and human-review gates;
a completed training job alone does not approve a model for release.
