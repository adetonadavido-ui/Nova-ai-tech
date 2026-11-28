# NOVA AI
**Think. Learn. Create.** — an AI assistant product by NovaTech.

## Current product preview
The repository contains a responsive NOVA workspace with:
- Sign-in and create-account screens (visual preview only; authentication is not connected).
- Overview dashboard with quick actions and workspace status.
- AI assistant chat screen connected to the backend API when configured.
- Projects screen with session-only demo project creation.
- Knowledge library preview for planned document and retrieval features.
- Settings screen with profile preview, theme switch and product information.
- Responsive desktop/mobile navigation and accessible form labels.

**Important:** Demo login does not authenticate anyone, create an account, or store a password. The project and chat screens are not persistent. Real AI responses require a deployed backend and configured provider credentials.

## Architecture
- `index.html`, `styles.css`, `app.js`: complete responsive frontend workspace.
- `config.js`: optional API base URL for separately hosted frontend/backend.
- `backend/main.py`: FastAPI routes, validation, provider adapter, safe errors and starter rate limiting.
- `backend/requirements.txt`: Python dependencies.
- `backend/.env.example`: environment variable template without secrets.
- `backend/test_main.py`: initial API tests.
- `.github/workflows/backend-tests.yml`: CI test workflow.

## Run locally
1. Install Python 3.11+.
2. Open a terminal in `backend`, create and activate a virtual environment, then run `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and configure the AI provider key, base URL and model in that private file.
4. Start the API with `uvicorn main:app --reload --port 8000`.
5. Serve the repository root using a static web server. Set `window.NOVA_API_BASE_URL` in `config.js` to `http://localhost:8000` while developing locally.

## Security and production work still required
- Implement real authentication (managed auth is recommended) and server-side authorization.
- Store chat history and projects in a database with per-user access controls.
- Replace in-memory rate limiting with shared Redis/Valkey limiting.
- Add per-user quotas, monitoring, abuse detection, privacy disclosures and production deployment checks.
- Configure CORS to exact trusted origins and use HTTPS.
- Keep all provider keys in hosting-provider secrets; never place them in browser code or GitHub.

## Roadmap
1. Complete and deploy the backend.
2. Connect an AI model through server-side credentials.
3. Add real authentication and persistent conversations/projects.
4. Add document upload, retrieval-augmented knowledge and source citations.
5. Add image/file understanding, study and coding workflows.
6. Add voice and carefully permissioned tools.

NOVA initially uses existing AI models behind a modular adapter. Training a competitive foundation model from scratch requires substantial data, compute, research and funding; it is a later-stage research goal.


## Android-ready workspace update
The frontend now includes a single Control Centre grouping model selection, intelligence capability switches, tool/plugin roadmap, scheduling preview and the knowledge-engine workflow. It also includes a web-app manifest and a small offline app-shell service worker so the interface can be installed from a supported Android browser.

**Current limitations:** model selection and response modes are connected to the backend's server-approved model list; the provider key and available model IDs must still be configured privately on the server. Capability switches are saved preferences and do not activate tools yet. The plugin catalogue is informational, and schedule entries are local drafts rather than live automations. The knowledge engine has a private database schema template, but uploads, indexing, semantic retrieval and source citations are not enabled until NOVA has its own authenticated database. The service worker caches the app shell only; live AI still requires an internet connection and a configured backend.


## Intelligence and response modes
The API exposes a server-approved model list at /api/models. Configure NOVA_AI_MODEL and the optional comma-separated NOVA_AI_MODELS in the private backend environment. Chat requests support general, study, coding and creative response modes. The selected model is checked against the server allowlist; provider credentials are never sent to the browser.

## Knowledge-base foundation
- backend/knowledge.py provides bounded TXT, Markdown, PDF and DOCX text extraction and overlapping text chunking helpers.
- backend/migrations/001_knowledge_base.sql is a starting Supabase schema for user-owned documents, chunks, private Storage objects and row-level-security-protected full-text search.
- The migration is committed as a template only; it has not been applied to any database.
- Upload and retrieval endpoints remain disabled until NOVA has its own active Supabase project and verified authentication. The separate APEX FOOTBALL project must not be reused for NOVA.
- This first schema supports keyword/full-text retrieval. Semantic vector search and answer citations are later steps after selecting and testing an embedding model.


## GitHub Actions usage
The backend test workflow is set to manual dispatch only. Pushes to the main branch do not automatically run the test job; this helps preserve the repository's Actions allowance. Tests have not been run as part of this UI-building stage.

## Tool catalogue
`GET /api/tools` returns the server-owned list of planned integrations and their permission scopes. The catalogue is descriptive only: a tool remains unavailable until a secure provider adapter and explicit authorisation flow are implemented.


## Private knowledge base
NOVA includes Supabase Auth routes, verified-user document listing, private Storage uploads, TXT/Markdown/PDF/DOCX extraction, overlapping text chunking, full-text search, document deletion and optional source-grounded chat retrieval. The frontend receives only the Supabase publishable key. Database, Storage and search requests use the signed-in user's access token so row-level security remains active.

Configure NOVA_SUPABASE_URL and NOVA_SUPABASE_PUBLISHABLE_KEY in the backend environment after creating a separate NOVA Supabase project. Apply backend/migrations/001_knowledge_base.sql to that project. Never apply it to APEX FOOTBALL. Upload and account features remain disabled until those values are configured.

Each document is limited to 5 MB and 120 text chunks. Search uses Postgres full-text ranking. Semantic embeddings and vector search are a later upgrade. Chat can retrieve matching private sections and return source filenames for attribution.
