"""Integrity-first registry and safe recovery for NOVA checkpoint artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

SCHEMA = "nova-checkpoint-artifact-registry-v1"

def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_registry(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_no}: invalid registry JSON: {error}")
        if item.get("schema") != SCHEMA:
            raise ValueError(f"{path}:{line_no}: unsupported registry schema")
        records.append(item)
    return records

def register_checkpoint(checkpoint: Path, registry: Path, run_root: Path | None = None) -> dict:
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file() or checkpoint.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError("Checkpoint must be an existing .pt or .pth file.")
    root = Path(run_root).resolve() if run_root else checkpoint.parent
    try:
        relative = str(checkpoint.relative_to(root))
    except ValueError as error:
        raise ValueError("Checkpoint must be inside the declared run root.") from error
    digest = file_hash(checkpoint)
    records = load_registry(registry)
    for existing in records:
        if existing.get("sha256") == digest and existing.get("path") == relative and existing.get("run_root") == str(root):
            return existing
    record = {
        "schema": SCHEMA, "registered_at_unix": time.time(),
        "path": relative, "run_root": str(root), "sha256": digest,
        "size_bytes": checkpoint.stat().st_size, "checkpoint_name": checkpoint.name,
        "status": "registered",
    }
    registry = Path(registry)
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return record

def verify_record(record: dict) -> dict:
    path = Path(record["run_root"]) / record["path"]
    exists = path.is_file()
    actual_hash = file_hash(path) if exists else None
    return {"path": str(path), "exists": exists, "expected_sha256": record.get("sha256"),
            "actual_sha256": actual_hash, "verified": bool(exists and actual_hash == record.get("sha256")),
            "size_bytes": path.stat().st_size if exists else None}

def verify_all(registry: Path) -> dict:
    checks = [dict(record, verification=verify_record(record)) for record in load_registry(registry)]
    failed = sum(1 for item in checks if not item["verification"]["verified"])
    return {"status": "verified" if failed == 0 else "integrity_failure",
            "verified_count": len(checks) - failed, "failed_count": failed,
            "records": checks}

def recover_latest(registry: Path, destination: Path) -> dict:
    records = sorted(load_registry(registry), key=lambda item: item.get("registered_at_unix", 0), reverse=True)
    selected = None
    verification = None
    for record in records:
        check = verify_record(record)
        if check["verified"]:
            selected, verification = record, check
            break
    if selected is None:
        raise ValueError("No intact registered checkpoint is available for recovery.")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Recovery destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(verification["path"], destination)
    copied_hash = file_hash(destination)
    if copied_hash != selected["sha256"]:
        destination.unlink(missing_ok=True)
        raise IOError("Recovered checkpoint hash mismatch; copied file was removed.")
    return {"status": "recovered_verified_copy", "source": verification["path"],
            "destination": str(destination), "sha256": copied_hash,
            "warning": "Integrity is verified; compatibility and model quality require separate checks."}

def main() -> None:
    parser = argparse.ArgumentParser(description="Register, verify, and recover NOVA checkpoint artifacts.")
    parser.add_argument("--registry", type=Path, default=Path("training/runs/checkpoint-artifact-registry.jsonl"))
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("register")
    add.add_argument("--checkpoint", type=Path, required=True)
    add.add_argument("--run-root", type=Path, default=None)
    verify = sub.add_parser("verify")
    verify.add_argument("--all", action="store_true", help="Verify every registry entry (the default).")
    recover = sub.add_parser("recover-latest")
    recover.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "register":
        result = register_checkpoint(args.checkpoint, args.registry, args.run_root)
    elif args.action == "verify":
        result = verify_all(args.registry)
    else:
        result = recover_latest(args.registry, args.destination)
    print(json.dumps(result, indent=2))
    if args.action == "verify" and result["failed_count"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
