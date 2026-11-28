"""Offline retrieval benchmark for NOVA-Core's shared knowledge collection.

This evaluates document discovery only. It does not evaluate answer correctness
or language-model intelligence.
"""
import argparse
import json
from pathlib import Path
from builtin_knowledge import search_builtin


def evaluate(dataset: Path, report: Path, k: int = 5) -> dict:
    if not 1 <= k <= 10:
        raise ValueError("k must be between 1 and 10")
    rows = []
    reciprocal_ranks = []
    hits = 0
    top_one = 0
    for line_number, line in enumerate(dataset.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        query = item.get("query")
        expected = item.get("expected_files")
        if not isinstance(query, str) or not query.strip() or not isinstance(expected, list) or not expected:
            raise ValueError(f"Invalid retrieval case on line {line_number}")
        results = search_builtin(query, limit=k)
        filenames = [str(row.get("filename", "")).split("/")[-1] for row in results]
        ranks = [index + 1 for index, name in enumerate(filenames) if name in expected]
        hit = bool(ranks)
        hits += int(hit)
        top_one += int(bool(filenames) and filenames[0] in expected)
        reciprocal_ranks.append(1.0 / min(ranks) if ranks else 0.0)
        rows.append({
            "id": item.get("id", f"case-{line_number}"),
            "category": item.get("category", "unspecified"),
            "query": query,
            "expected_files": expected,
            "retrieved_files": filenames,
            "hit_at_k": hit,
            "reciprocal_rank": 1.0 / min(ranks) if ranks else 0.0,
        })
    if not rows:
        raise ValueError("Retrieval benchmark is empty")
    total = len(rows)
    summary = {
        "benchmark": dataset.name,
        "examples": total,
        "k": k,
        "recall_at_k": hits / total,
        "mean_reciprocal_rank": sum(reciprocal_ranks) / total,
        "top_one_accuracy": top_one / total,
        "metric_scope": "document-retrieval only; not a measure of answer truth, reasoning, or safety",
        "human_review_required": True,
        "results": rows,
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NOVA-Core built-in document retrieval.")
    parser.add_argument("--dataset", type=Path, default=Path("backend/evaluation/core_retrieval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("backend/evaluation/core_retrieval_report.json"))
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    result = evaluate(args.dataset, args.output, args.k)
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))
