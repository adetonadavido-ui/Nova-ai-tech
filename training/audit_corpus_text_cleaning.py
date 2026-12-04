"""Scan every manifest document for metadata that must not enter LM training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from corpus_text_cleaner import audit_corpus_text
from corpus_review_gate import validate_corpus_review


def run_audit(manifest_path: Path, corpus_root: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents = manifest.get("documents") if isinstance(manifest, dict) else None
    if not isinstance(documents, list) or len(documents) != 100:
        raise ValueError(f"Expected exactly 100 manifest documents, found {len(documents) if isinstance(documents, list) else 'invalid'}.")
    if manifest.get("document_count") != 100:
        raise ValueError("Manifest document_count must equal 100.")
    validate_corpus_review(documents)
    root = corpus_root.resolve()
    seen_paths, seen_hashes = set(), {}
    rows = []
    for item in documents:
        relative = str(item.get("path") or "").strip()
        path = (root / relative).resolve()
        if root not in path.parents or path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            raise ValueError(f"Missing, unsafe or unsupported corpus path: {relative}")
        if relative in seen_paths:
            raise ValueError(f"Duplicate manifest path: {relative}")
        seen_paths.add(relative)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate document content: {relative} duplicates {seen_hashes[digest]}")
        seen_hashes[digest] = relative
        text = raw.decode("utf-8", errors="strict")
        quality = audit_corpus_text(text)
        if not quality["has_training_content"]:
            raise ValueError(f"Document has no usable content after conservative metadata cleaning: {relative}")
        rows.append({
            "path": relative,
            "sha256": digest,
            **quality,
        })
    flagged = [row for row in rows if row["removed_line_count"]]
    return {
        "schema": "nova-corpus-text-audit-v1",
        "status": "automated_integrity_and_metadata_scan_passed",
        "human_review_status": "recorded_in_manifest; automated scan does not independently verify factual accuracy or reviewer actions",
        "document_count": len(rows),
        "documents_with_metadata_lines": len(flagged),
        "removed_metadata_line_count": sum(row["removed_line_count"] for row in rows),
        "documents_with_stale_pending_review_labels": sum(bool(row["pending_review_label_removed"]) for row in rows),
        "total_words_before": sum(row["words_before"] for row in rows),
        "total_words_after": sum(row["words_after"] for row in rows),
        "limitations": [
            "Explicit metadata labels, valid leading YAML frontmatter, and trailing administrative sections are removed.",
            "The scan cannot establish factual accuracy, pedagogical quality, originality or safety.",
            "Original corpus files are not modified.",
        ],
        "documents": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_audit(args.manifest, args.corpus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "documents"}, indent=2))


if __name__ == "__main__":
    main()
