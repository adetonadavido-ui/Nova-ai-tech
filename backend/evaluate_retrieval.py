"""Offline evaluator for human-labelled NOVA retrieval benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from retrieval_intelligence import evaluate_retrieval


def run(input_path: Path, output_path: Path, k: int = 5) -> dict:
    raw = Path(input_path).read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("expected"), dict) or not isinstance(payload.get("retrieved"), dict):
        raise ValueError("Input must contain expected and retrieved query-to-chunk-ID mappings.")
    result = evaluate_retrieval(payload["expected"], payload["retrieved"], k)
    result["benchmark_sha256"] = hashlib.sha256(raw).hexdigest()
    result["benchmark_path"] = Path(input_path).name
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NOVA retrieval against human-labelled relevance judgments.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    try:
        result = run(args.input, args.output, args.k)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": "evaluated",
        "query_count": result["query_count"],
        "precision_at_k": result["macro_precision_at_k"],
        "recall_at_k": result["macro_recall_at_k"],
        "mean_reciprocal_rank": result["mean_reciprocal_rank"],
        "benchmark_sha256": result["benchmark_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
