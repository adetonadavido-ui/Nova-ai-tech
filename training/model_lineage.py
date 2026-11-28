"""NOVA model lineage index: manifests, provenance hashes, and comparable runs.

This tool reads JSON manifests and hashes files; it never deserializes model
checkpoints or changes production activation state.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

SCHEMA = "nova-model-lineage-v1"

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value

def build_record(manifest_path: Path) -> dict:
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    run_dir = manifest_path.parent
    stage = "sft" if manifest_path.name == "sft_manifest.json" else "scratch_pretraining"
    checkpoint_name = "best.pt"
    checkpoint = run_dir / checkpoint_name
    tokenizer = run_dir / "tokenizer.json"
    training_args = manifest.get("training_args") or {}
    config = manifest.get("config") or {}
    tokenizer_info = manifest.get("tokenizer") or {}
    return {
        "schema": SCHEMA,
        "recorded_at_unix": time.time(),
        "stage": stage,
        "run_dir": str(run_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": digest(manifest_path),
        "model_name": manifest.get("model_name", "NOVA"),
        "model_version": manifest.get("version", "unversioned"),
        "architecture": manifest.get("architecture", "inherited_or_unspecified"),
        "parameter_count": manifest.get("parameters"),
        "tokenizer_type": tokenizer_info.get("type", training_args.get("tokenizer_type", "unknown")),
        "tokenizer_format": tokenizer_info.get("format"),
        "tokenizer_sha256": digest(tokenizer) if tokenizer.is_file() else None,
        "checkpoint_name": checkpoint_name if checkpoint.is_file() else None,
        "checkpoint_sha256": digest(checkpoint) if checkpoint.is_file() else None,
        "parent_checkpoint_sha256": manifest.get("base_checkpoint_sha256"),
        "corpus_documents": len(manifest.get("train_documents", [])) + len(manifest.get("validation_documents", [])),
        "train_examples": manifest.get("train_examples"),
        "validation_examples": manifest.get("validation_examples"),
        "best_validation_loss": manifest.get("best_validation_loss"),
        "config": config,
        "training_args": training_args,
        "release_status": manifest.get("release_status", "unknown"),
        "training_status": manifest.get("training_status", manifest.get("status", "unknown")),
    }

def load_index(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: invalid JSON: {error}")
        if item.get("schema") != SCHEMA:
            raise ValueError(f"{path}:{number}: unsupported lineage schema")
        records.append(item)
    return records

def index_runs(root: Path, index_path: Path) -> dict:
    root = Path(root).resolve()
    index_path = Path(index_path)
    manifests = sorted(set(root.rglob("training_manifest.json")) | set(root.rglob("sft_manifest.json")))
    existing = load_index(index_path)
    known = {(x.get("manifest_path"), x.get("manifest_sha256")) for x in existing}
    added = []
    for manifest_path in manifests:
        record = build_record(manifest_path)
        identity = (record["manifest_path"], record["manifest_sha256"])
        if identity not in known:
            added.append(record)
            known.add(identity)
    if added:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("a", encoding="utf-8") as stream:
            for record in added:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
    return {"status": "indexed", "discovered_manifests": len(manifests),
            "new_records": len(added), "total_records": len(existing) + len(added),
            "index": str(index_path)}

def compare_records(records: list[dict]) -> dict:
    candidates = [x for x in records if isinstance(x.get("best_validation_loss"), (int, float))]
    groups: dict[str, list[dict]] = {}
    for item in candidates:
        key = json.dumps({"stage": item.get("stage"), "architecture": item.get("architecture"),
                          "tokenizer_type": item.get("tokenizer_type"),
                          "tokenizer_format": item.get("tokenizer_format"),
                          "parent_checkpoint_sha256": item.get("parent_checkpoint_sha256") if item.get("stage") == "sft" else None,
                          "config": item.get("config")}, sort_keys=True)
        groups.setdefault(key, []).append(item)
    comparisons = []
    for key, items in groups.items():
        ordered = sorted(items, key=lambda x: x["best_validation_loss"])
        comparisons.append({
            "compatibility_group": json.loads(key),
            "comparable_runs": len(items),
            "ranking_by_validation_loss": [
                {"run_dir": x["run_dir"], "manifest_sha256": x["manifest_sha256"],
                 "best_validation_loss": x["best_validation_loss"],
                 "checkpoint_sha256": x["checkpoint_sha256"],
                 "release_status": x["release_status"]}
                for x in ordered
            ],
            "warning": "Validation loss is comparable only within this matching configuration group and is not a measure of factuality, safety, or production readiness.",
        })
    return {"schema": "nova-model-comparison-v1", "groups": comparisons,
            "unranked_records": len(records) - len(candidates),
            "selection_policy": "No automatic production selection or activation."}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("training/runs"))
    parser.add_argument("--index", type=Path, default=Path("training/runs/model-lineage.jsonl"))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("index")
    compare = sub.add_parser("compare")
    compare.add_argument("--output", type=Path, default=Path("training/runs/model-comparison.json"))
    args = parser.parse_args()
    if args.action == "index":
        result = index_runs(args.root, args.index)
    else:
        result = compare_records(load_index(args.index))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        result["output"] = str(args.output)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
