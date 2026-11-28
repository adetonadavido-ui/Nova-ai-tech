# NOVA AI
**Think. Learn. Create.** — an AI assistant product by NovaTech.

## Project status
NOVA now has a responsive chat frontend and the first secure backend foundation. The backend exposes a health endpoint and an OpenAI-compatible chat adapter. It can connect to a supported model when server-side credentials and a model name are configured.

**Important:** The application is not live-connected to a model until the backend is deployed and its environment variables are configured. No API key is included in this repository.

## Architecture
- `index.html`, `styles.css`, `app.js`: mobile-first chat interface.
- `config.js`: optional API base URL for separate frontend/backend hosting.
- `backend/main.py`: FastAPI routes, request validation, provider adapter, safe error handling and starter rate limiting.
- `backend/requirements.txt`: Python dependencies.
- `backend/.env.example`: environment variable template with no real secrets.
- `backend/test_main.py`: initial API tests.

## Run locally
1. Install Python 3.11+.
2. Open a terminal in `backend`, create/activate a virtual environment, and run `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set the AI provider key, base URL and model in that file.
4. Start the API with `uvicorn main:app --reload --port 8000`.
5. Serve the repository root with a local static server on port 5500, then open that page. The frontend calls the API at the same origin by default; if the API is hosted separately, set `window.NOVA_API_BASE_URL` in `config.js` to its base URL.

## Security foundations
- Provider credentials stay on the server; never put them in browser code or commit them.
- Request bodies are validated and message sizes/history are bounded.
- Basic in-memory rate limiting is included for development only.
- Provider errors are sanitized before being returned to the browser.
- CORS is configurable through an environment variable.

Before public launch, add real user authentication, persistent per-user chat storage, shared Redis/Valkey rate limiting, quotas, monitoring, abuse detection, privacy disclosures and production deployment checks.

## Long-term roadmap
1. Harden and deploy the backend.
2. Add authentication and persistent conversation history.
3. Add a retrieval-augmented knowledge layer for documents and learning resources.
4. Add file/image understanding and study/coding workflows.
5. Add voice and carefully permissioned tools.

NOVA will initially use existing AI models behind a modular adapter. Training a competitive foundation model from scratch requires substantial data, compute, research and funding; it is a later-stage research goal, not a shortcut to a reliable first product.
