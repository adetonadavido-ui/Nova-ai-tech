"""Append-only, dependency-free telemetry for local NOVA research runs."""
from __future__ import annotations
import hashlib
import json
import os
import platform
import time
from pathlib import Path

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def resource_snapshot() -> dict:
    result = {"platform": platform.platform(), "pid": os.getpid()}
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # Linux reports KiB; macOS reports bytes. Keep raw value and label.
        result["max_rss_raw"] = usage.ru_maxrss
        result["max_rss_unit"] = "platform_dependent"
        result["user_cpu_seconds"] = round(usage.ru_utime, 3)
        result["system_cpu_seconds"] = round(usage.ru_stime, 3)
    except (ImportError, AttributeError, OSError):
        result["resource_usage"] = "unavailable"
    try:
        result["system_load_average"] = list(os.getloadavg())
    except (AttributeError, OSError):
        result["system_load_average"] = None
    return result

def emit_event(run_dir: Path, stage: str, event: str, **fields) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "nova-run-event-v1",
        "timestamp_unix": time.time(),
        "stage": stage,
        "event": event,
        **fields,
        "resources": resource_snapshot(),
    }
    target = run_dir / "events.jsonl"
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    return record

def verify_artifacts(run_dir: Path, names=("best.pt", "last.pt", "tokenizer.json")) -> dict:
    results = {}
    for name in names:
        path = Path(run_dir) / name
        results[name] = {
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": sha256(path) if path.is_file() else None,
        }
    return results
