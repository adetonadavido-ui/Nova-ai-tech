# NOVA AI backend

FastAPI service with a provider-agnostic, OpenAI-compatible chat adapter.

## Local setup
1. Install Python 3.11 or newer.
2. From this directory, create a virtual environment and install dependencies:
   `python -m venv .venv`, then activate it and run `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`.
4. Configure `NOVA_AI_API_KEY`, `NOVA_AI_BASE_URL`, and `NOVA_AI_MODEL` using credentials from a provider account that you are authorized to use. Never put secrets in frontend files or GitHub.
5. Start the API: `uvicorn main:app --reload --port 8000`.
6. Check `http://localhost:8000/api/health`.

## API
- `GET /api/health`: service health.
- `POST /api/chat`: accepts `{"messages":[{"role":"user","content":"Hello"}]}` and returns `{"reply":"...","model":"..."}`.

The API accepts the OpenAI-compatible `/chat/completions` request format. For another provider, add a dedicated adapter rather than leaking provider-specific logic into routes.

## Production checklist
- Configure secrets in the hosting provider's secret/environment settings.
- Set `NOVA_ALLOWED_ORIGINS` to the exact frontend origin(s).
- Replace the in-memory rate limiter with shared Redis/Valkey limiting.
- Add authentication, per-user quotas, billing controls, request IDs, structured monitoring, and abuse detection before public launch.
- Review the provider's data handling terms and configure appropriate privacy disclosures.
