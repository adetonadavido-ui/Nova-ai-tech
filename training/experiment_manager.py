"""Append-only experiment tracking for NOVA research runs.

Tracks configuration, provenance fingerprints, lifecycle, and recovery metadata.
It never resumes training automatically or chooses/activates checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "nova-experiment-v1"


def canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_hash(path: Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_events(registry: Path) -> list[dict]:
    registry = Path(registry)
    if not registry.exists():
        return []
    events = []
    for number, line in enumerate(registry.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{registry}:{number}: invalid JSON: {exc}") from exc
        if event.get("schema") != SCHEMA:
            raise ValueError(f"{registry}:{number}: unsupported experiment schema")
        events.append(event)
    return events


def append_event(registry: Path, run_id: str, event: str, **fields) -> dict:
    registry = Path(registry)
    registry.parent.mkdir(parents=True, exist_ok=True)
    row = {"schema": SCHEMA, "run_id": run_id, "event": event,
           "timestamp_unix": time.time(), **fields}
    with registry.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return row


def latest_by_run(events: list[dict]) -> dict[str, dict]:
    latest = {}
    for event in events:
        latest[event["run_id"]] = event
    return latest


def create_experiment(run_dir: Path, registry: Path, config: dict,
                      source_paths: dict[str, Path | None] | None = None) -> dict:
    run_dir = Path(run_dir).resolve()
    registry = Path(registry).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "experiment.json").exists():
        raise FileExistsError(f"Experiment metadata already exists: {run_dir / 'experiment.json'}")
    sources = {name: file_hash(path) for name, path in (source_paths or {}).items()}
    run_id = uuid.uuid4().hex
    config_fingerprint = canonical_hash(config)
    record = {
        "schema": SCHEMA, "run_id": run_id, "status": "running",
        "created_at_unix": time.time(), "run_dir": str(run_dir),
        "registry": str(registry), "config": config,
        "config_sha256": config_fingerprint,
        "source_artifacts": sources,
        "source_artifacts_sha256": canonical_hash(sources),
        "compatibility_key": canonical_hash({
            "tokenizer": config.get("tokenizer"),
            "seed": config.get("seed"),
            "validation_fraction": config.get("validation_fraction"),
            "model": config.get("model"),
            "base_checkpoint_sha256": sources.get("base_checkpoint"),
        }),
        "stages": [], "failure": None,
        "limitations": ["Configuration compatibility does not guarantee equal data or model quality.",
                        "The registry records lifecycle events; it does not execute or resume training."],
    }
    target = run_dir / "experiment.json"
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    append_event(registry, run_id, "created", run_dir=str(run_dir),
                 config_sha256=config_fingerprint, compatibility_key=record["compatibility_key"],
                 source_artifacts_sha256=record["source_artifacts_sha256"])
    return record


def update_experiment(run_dir: Path, status: str, *, stage: str | None = None,
                      failure: dict | None = None) -> dict:
    run_dir = Path(run_dir).resolve()
    target = run_dir / "experiment.json"
    record = json.loads(target.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA:
        raise ValueError("Unsupported experiment metadata schema")
    allowed = {"running", "completed", "failed", "interrupted"}
    if status not in allowed:
        raise ValueError(f"Unsupported experiment status: {status}")
    if record["status"] in {"completed", "failed", "interrupted"}:
        raise ValueError("Terminal experiment status cannot be overwritten")
    now = time.time()
    if stage:
        record["stages"].append({"name": stage, "timestamp_unix": now})
    record["status"] = status
    if failure is not None:
        record["failure"] = failure
    if status != "running":
        record["finished_at_unix"] = now
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    append_event(Path(record["registry"]), record["run_id"], status,
                 stage=stage, failure=failure)
    return record


def recover_stale(registry: Path, older_than_seconds: int = 3600, now: float | None = None) -> dict:
    if older_than_seconds < 1:
        raise ValueError("older_than_seconds must be positive")
    now = time.time() if now is None else now
    events = load_events(registry)
    latest = latest_by_run(events)
    recovered = []
    for run_id, event in latest.items():
        if event.get("event") != "created":
            continue
        if now - float(event.get("timestamp_unix", now)) < older_than_seconds:
            continue
        run_dir = Path(event["run_dir"])
        metadata = run_dir / "experiment.json"
        if not metadata.is_file():
            continue
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record.get("status") != "running":
            continue
        update_experiment(run_dir, "interrupted", failure={
            "kind": "stale_running_record",
            "message": "Run was marked interrupted by recovery; inspect pipeline logs before resuming.",
        })
        recovered.append(run_id)
    return {"status": "recovery_checked", "marked_interrupted": recovered,
            "count": len(recovered), "automatic_resume": False}


def compare_experiments(registry: Path) -> dict:
    events = load_events(registry)
    created = {}
    status = {}
    for event in events:
        if event["event"] == "created":
            created[event["run_id"]] = event
        else:
            status[event["run_id"]] = event["event"]
    groups: dict[str, list[dict]] = {}
    for run_id, event in created.items():
        groups.setdefault(event["compatibility_key"], []).append({
            "run_id": run_id, "run_dir": event["run_dir"],
            "status": status.get(run_id, "running"),
            "config_sha256": event["config_sha256"],
            "source_artifacts_sha256": event["source_artifacts_sha256"],
        })
    return {
        "schema": "nova-experiment-comparison-v1",
        "total_experiments": len(created),
        "compatibility_groups": [
            {"compatibility_key": key, "experiment_count": len(rows), "experiments": rows,
             "warning": "Only matching declared configuration fields are grouped; inspect source hashes and manifests before comparing results."}
            for key, rows in sorted(groups.items())
        ],
        "selection_policy": "No automatic checkpoint ranking, resume, or production activation.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and recover NOVA experiment records.")
    parser.add_argument("--registry", type=Path, default=Path("training/runs/experiments.jsonl"))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    compare = sub.add_parser("compare")
    compare.add_argument("--output", type=Path, default=None)
    recover = sub.add_parser("recover-stale")
    recover.add_argument("--older-than-seconds", type=int, default=3600)
    args = parser.parse_args()
    if args.action == "list":
        result = {"events": load_events(args.registry)}
    elif args.action == "compare":
        result = compare_experiments(args.registry)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            result["output"] = str(args.output)
    else:
        result = recover_stale(args.registry, args.older_than_seconds)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
