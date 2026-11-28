"""Register reviewed, rights-documented documents from an import directory.
Each imported .md/.txt file needs a sibling <filename>.meta.json file.
This tool never downloads or scrapes sources and never treats an unknown
licence as permission.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

REQUIRED = ("source", "license", "license_url", "rights_basis", "domain", "review_status")

def load_and_validate(import_dir: Path, existing_manifest: Path):
    root = import_dir.resolve()
    manifest = json.loads(existing_manifest.read_text(encoding="utf-8"))
    documents = list(manifest.get("documents", []))
    known_paths = {str(row.get("path", "")) for row in documents}
    known_hashes = set()
    for row in documents:
        existing = existing_manifest.parent / row["path"]
        if existing.is_file():
            known_hashes.add(hashlib.sha256(existing.read_bytes()).hexdigest())
    added = []
    if not root.exists():
        return {**manifest, "documents": documents}, added
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        rel = path.relative_to(root).as_posix()
        meta_path = path.with_name(path.name + ".meta.json")
        if not meta_path.is_file():
            raise ValueError(f"Missing rights/review metadata sidecar: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        missing = [key for key in REQUIRED if not str(meta.get(key, "")).strip()]
        if missing:
            raise ValueError(f"{rel}: missing metadata fields: {', '.join(missing)}")
        if meta.get("consent") is not True or meta.get("review_status") != "approved":
            raise ValueError(f"{rel}: explicit permission and approved human review are required.")
        if meta.get("license", "").strip().lower() in {"unknown", "pending", "all rights reserved"}:
            raise ValueError(f"{rel}: licence does not establish permission to use this text.")
        if not meta.get("license_url", "").startswith(("https://", "http://")):
            raise ValueError(f"{rel}: license_url must point to actual licence terms.")
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="strict").strip()
        if len(text.split()) < 100:
            raise ValueError(f"{rel}: document is too short; require at least 100 words.")
        digest = hashlib.sha256(raw).hexdigest()
        if digest in known_hashes:
            raise ValueError(f"{rel}: duplicate document content.")
        target = f"imported/{rel}"
        if target in known_paths:
            raise ValueError(f"{rel}: path already exists in manifest.")
        record = {"path": target, "source": meta["source"], "license": meta["license"],
                  "license_url": meta["license_url"], "rights_basis": meta["rights_basis"],
                  "domain": meta["domain"], "consent": True, "review_status": "approved",
                  "sha256": digest}
        documents.append(record)
        known_paths.add(target); known_hashes.add(digest); added.append(record)
    return {**manifest, "documents": documents, "document_count": len(documents),
            "corpus_status": "expanded_reviewed_provenance_corpus"}, added

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-dir", type=Path, default=Path("training/corpus/imported"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/corpus_manifest.candidate.json"))
    args = parser.parse_args()
    updated, added = load_and_validate(args.import_dir, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps({"candidate_manifest": str(args.output),
                      "existing_documents": updated["document_count"] - len(added),
                      "new_documents": len(added), "total_documents": updated["document_count"],
                      "status": "candidate_only_human_reviewed"}, indent=2))
if __name__ == "__main__":
    main()
