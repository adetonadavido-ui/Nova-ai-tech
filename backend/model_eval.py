"""Evaluate a configured OpenAI-compatible NOVA model against a small JSONL test set.

Input JSONL rows:
{"prompt":"Explain photosynthesis simply","expected_contains":["sunlight","glucose"]}

Run from repository root:
  NOVA_EVAL_BASE_URL=http://127.0.0.1:11434/v1 NOVA_EVAL_MODEL=nova-local:4b \
    python backend/model_eval.py eval.jsonl report.json

This script makes model requests and may incur provider charges for remote endpoints.
Local Ollama evaluation does not need a provider API key. API keys are never printed.
"""
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx


def endpoint_is_allowed(base_url: str) -> bool:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    private_http = (
        host in {"localhost", "127.0.0.1", "::1"}
        or host.endswith(".local")
        or host.startswith("192.168.")
        or host.startswith("10.")
    )
    return parsed.scheme == "https" or (parsed.scheme == "http" and private_http)


def evaluate(source: Path, report: Path) -> dict:
    base_url = os.environ.get("NOVA_EVAL_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("NOVA_EVAL_MODEL", "").strip()
    api_key = os.environ.get("NOVA_EVAL_API_KEY", "").strip()
    if not base_url or not model or not endpoint_is_allowed(base_url):
        raise ValueError(
            "Set NOVA_EVAL_MODEL and an HTTPS endpoint, or a trusted local/private HTTP endpoint."
        )

    rows = []
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        prompt = item.get("prompt")
        expected = item.get("expected_contains", [])
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or not isinstance(expected, list)
            or not all(isinstance(x, str) for x in expected)
        ):
            raise ValueError(f"Invalid evaluation row at line {number}.")
        rows.append((prompt.strip(), expected))
    if not rows:
        raise ValueError("Evaluation dataset is empty.")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    results = []
    max_tokens = int(os.environ.get("NOVA_EVAL_MAX_TOKENS", "500"))
    if not 1 <= max_tokens <= 8192:
        raise ValueError("NOVA_EVAL_MAX_TOKENS must be between 1 and 8192.")

    with httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0)) as client:
        for prompt, expected in rows:
            response = client.post(
                base_url + "/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                },
            )
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
            if not isinstance(answer, str):
                raise ValueError("Model returned a non-text answer.")
            answer_lower = answer.casefold()
            hits = [term for term in expected if term.casefold() in answer_lower]
            results.append({
                "prompt": prompt,
                "answer": answer,
                "matched_checks": len(hits),
                "total_checks": len(expected),
                "keyword_coverage": (len(hits) / len(expected)) if expected else None,
            })

    checked = sum(item["total_checks"] for item in results)
    matched = sum(item["matched_checks"] for item in results)
    summary = {
        "model": model,
        "endpoint_type": "local_or_private_http" if urlparse(base_url).scheme == "http" else "https",
        "examples": len(results),
        "keyword_checks_passed": matched,
        "keyword_checks_total": checked,
        "keyword_coverage": (matched / checked) if checked else None,
        "results": results,
        "limitations": (
            "Keyword coverage is only a screening metric. It does not measure truth, "
            "safety, reasoning or overall model quality. Human review is required."
        ),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python backend/model_eval.py eval.jsonl report.json")
    result = evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Evaluated {result['examples']} examples for model {result['model']}.")
    print(f"Keyword coverage: {result['keyword_coverage']}")
    print(f"Report written to {sys.argv[2]}")
