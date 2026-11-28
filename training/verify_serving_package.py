"""Verify a NOVA-Scratch serving package without loading model weights.

This checks package metadata, file layout, sizes, and SHA-256 hashes only.
It does not establish model quality, safety, compatibility, or production approval.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

EXPECTED_FILES = {"best.pt", "tokenizer.json", "serving-package.json"}
SUPPORTED_TOKENIZERS = {"nova-word-v1", "nova-byte-bpe-v1"}

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value

def verify(package_dir: Path) -> dict:
    root = Path(package_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Serving package directory does not exist: {root}")
    actual = {p.name for p in root.iterdir()}
    if actual != EXPECTED_FILES:
        raise ValueError(
            "Unexpected package contents; expected exactly "
            f"{sorted(EXPECTED_FILES)}, found {sorted(actual)}"
        )
    if any(p.is_symlink() or not p.is_file() for p in root.iterdir()):
        raise ValueError("Package entries must be regular files; symlinks and directories are blocked.")

    metadata = read_json(root / "serving-package.json")
    failures = []
    if metadata.get("schema") != "nova-serving-package-v1":
        failures.append("Unsupported package schema.")
    if metadata.get("status") != "verified_research_demo_package":
        failures.append("Package status is not a verified research demo.")
    if metadata.get("production_approval") is not False:
        failures.append("Package must explicitly deny production approval.")
    if metadata.get("activation_performed") is not False:
        failures.append("Package must explicitly state that activation was not performed.")

    tokenizer_format = metadata.get("tokenizer_format")
    if tokenizer_format not in SUPPORTED_TOKENIZERS:
        failures.append("Unsupported tokenizer format.")

    for key, filename in (("checkpoint", "best.pt"), ("tokenizer", "tokenizer.json")):
        record = metadata.get(key)
        if not isinstance(record, dict):
            failures.append(f"Missing {key} metadata.")
            continue
        if record.get("file") != filename:
            failures.append(f"{key} filename must be {filename}.")
            continue
        path = root / filename
        expected_hash = record.get("sha256")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            failures.append(f"{key} SHA-256 must be a lowercase 64-character hex digest.")
            continue
        if record.get("size_bytes") != path.stat().st_size:
            failures.append(f"{key} size does not match package metadata.")
        if sha256(path) != expected_hash:
            failures.append(f"{key} SHA-256 does not match package metadata.")

    try:
        tokenizer = read_json(root / "tokenizer.json")
        if tokenizer.get("format") != tokenizer_format:
            failures.append("Tokenizer file format does not match package metadata.")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        failures.append(f"Tokenizer metadata is invalid: {type(error).__name__}.")

    if failures:
        raise ValueError("Serving package verification failed:\n- " + "\n- ".join(failures))
    return {
        "status": "verified_research_demo_package",
        "package_dir": str(root),
        "checkpoint_sha256": metadata["checkpoint"]["sha256"],
        "tokenizer_sha256": metadata["tokenizer"]["sha256"],
        "tokenizer_format": tokenizer_format,
        "production_approval": False,
        "activation_performed": False,
        "note": "Integrity only; model quality, safety, and inference are not tested.",
    }

def main() -> int:
    parser = argparse.ArgumentParser(description="Verify NOVA research serving-package integrity.")
    parser.add_argument("--package-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify(args.package_dir)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"BLOCKED: {error}\n")
    print(json.dumps(result, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
