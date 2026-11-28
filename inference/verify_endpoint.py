"""Verify a deployed NOVA OpenAI-compatible model endpoint.

Run manually only after a GPU host is provisioned and approved. The final
chat-completions probe sends one short request and may incur inference charges.
Secrets are read from environment variables and are never printed.
"""
import json
import os
import sys
import urllib.error
import urllib.request


def request_json(url: str, api_key: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Endpoint returned HTTP {exc.code}; check the server logs and model configuration.") from None
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError("Could not reach the model endpoint; check its HTTPS URL, network access and server status.") from None


def main() -> int:
    base = os.environ.get("NOVA_LOCAL_MODEL_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("NOVA_LOCAL_MODEL_NAME", "").strip()
    key = os.environ.get("NOVA_LOCAL_MODEL_API_KEY", "").strip()
    if not base.startswith("https://") or not model or not key:
        print("Set NOVA_LOCAL_MODEL_BASE_URL (HTTPS), NOVA_LOCAL_MODEL_NAME and NOVA_LOCAL_MODEL_API_KEY first.")
        return 2

    models = request_json(base + "/models", key)
    available = [item.get("id") for item in models.get("data", []) if isinstance(item, dict)]
    if model not in available:
        print("The endpoint is reachable, but the configured model ID was not found in its /models list.")
        print("Available model IDs:", ", ".join(str(item) for item in available) or "(none)")
        return 1

    result = request_json(base + "/chat/completions", key, {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: NOVA model connection verified."}],
        "max_tokens": 24,
        "temperature": 0,
    })
    choices = result.get("choices", [])
    reply = choices[0].get("message", {}).get("content", "") if choices else ""
    if not isinstance(reply, str) or not reply.strip():
        print("The endpoint responded, but did not return a readable assistant message.")
        return 1
    print("Connection verified for model:", model)
    print("Test reply:", reply.strip())
    print("This confirms basic text inference only; it is not a quality or safety evaluation.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
