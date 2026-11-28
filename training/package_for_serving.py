"""Prepare a verified NOVA-Scratch research package for local inference.

This command copies only an evaluated, human-reviewed research-demo artifact.
It never changes NOVA-Core runtime selection or grants production approval.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value

def prepare(run_dir: Path, evaluation_path: Path, release_gate_path: Path,
            destination: Path) -> dict:
    run_dir = Path(run_dir).resolve()
    evaluation_path = Path(evaluation_path).resolve()
    release_gate_path = Path(release_gate_path).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    manifest_path = next((p for p in (
        run_dir / "sft_manifest.json", run_dir / "training_manifest.json"
    ) if p.is_file()), None)
    checkpoint = run_dir / "best.pt"
    tokenizer = run_dir / "tokenizer.json"
    for required in (manifest_path, checkpoint, tokenizer):
        if required is None or not required.is_file():
            raise FileNotFoundError(f"Missing required run artifact: {required}")
    if not evaluation_path.is_file() or not release_gate_path.is_file():
        raise FileNotFoundError("Evaluation report and release-gate report are required.")

    manifest = read_json(manifest_path)
    evaluation = read_json(evaluation_path)
    gate = read_json(release_gate_path)
    tokenizer_meta = read_json(tokenizer)
    checkpoint_hash = sha256(checkpoint)
    tokenizer_hash = sha256(tokenizer)
    evaluation_hash = sha256(evaluation_path)
    manifest_hash = sha256(manifest_path)
    gate_hash = sha256(release_gate_path)

    failures = []
    if manifest.get("training_status", manifest.get("status")) not in {
        "scratch_pretraining_completed", "completed_research_run"
    }:
        failures.append("Training manifest does not record a completed research run.")
    if evaluation.get("checkpoint_sha256") != checkpoint_hash:
        failures.append("Evaluation report does not match this exact checkpoint.")
    if evaluation.get("tokenizer_sha256") != tokenizer_hash:
        failures.append("Evaluation report does not match this exact tokenizer.")
    if evaluation.get("examples", 0) < 1:
        failures.append("Evaluation report contains no evaluated examples.")
    if gate.get("status") != "pass":
        failures.append("Research-demo release gate has not passed.")
    if gate.get("scope") != "research_demo_only" or gate.get("production_approval") is not False:
        failures.append("Release gate must explicitly remain research-demo-only.")
    if gate.get("checkpoint_sha256") != checkpoint_hash:
        failures.append("Release gate identifies a different checkpoint.")
    if gate.get("evaluation_sha256") != evaluation_hash:
        failures.append("Release gate identifies a different evaluation report.")
    if manifest.get("tokenizer", {}).get("format") != tokenizer_meta.get("format"):
        failures.append("Tokenizer format does not match training manifest.")
    if evaluation.get("tokenizer_format") != tokenizer_meta.get("format"):
        failures.append("Tokenizer format does not match evaluation report.")
    if tokenizer_meta.get("format") not in {"nova-word-v1", "nova-byte-bpe-v1"}:
        failures.append("Unsupported NOVA tokenizer format.")
    if failures:
        raise ValueError("Serving package blocked:\n- " + "\n- ".join(failures))

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=destination.name + ".staging-", dir=destination.parent))
    try:
        shutil.copy2(checkpoint, temporary / "best.pt")
        shutil.copy2(tokenizer, temporary / "tokenizer.json")
        copied_checkpoint_hash = sha256(temporary / "best.pt")
        copied_tokenizer_hash = sha256(temporary / "tokenizer.json")
        if copied_checkpoint_hash != checkpoint_hash or copied_tokenizer_hash != tokenizer_hash:
            raise IOError("Staged artifact hash mismatch.")
        package = {
            "schema": "nova-serving-package-v1",
            "model_id": "nova-scratch-research",
            "status": "verified_research_demo_package",
            "production_approval": False,
            "activation_performed": False,
            "training_stage": manifest.get("stage", "scratch_pretraining"),
            "model_version": manifest.get("version", "unversioned"),
            "tokenizer_format": tokenizer_meta["format"],
            "checkpoint": {"file": "best.pt", "sha256": checkpoint_hash,
                           "size_bytes": checkpoint.stat().st_size},
            "tokenizer": {"file": "tokenizer.json", "sha256": tokenizer_hash,
                          "size_bytes": tokenizer.stat().st_size},
            "evaluation": {"sha256": evaluation_hash,
                           "examples": evaluation["examples"],
                           "test_sha256": evaluation.get("test_sha256")},
            "release_gate": {"sha256": gate_hash, "scope": gate["scope"],
                             "status": gate["status"]},
            "source": {"run_manifest_sha256": manifest_hash},
            "limitations": [
                "Research-demo approval is not production approval.",
                "This package has not been loaded or inference-tested by this command.",
                "Small research model quality and safety require independent review.",
                "NOVA-Core runtime selection was not changed.",
            ],
        }
        (temporary / "serving-package.json").write_text(
            json.dumps(package, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {"status": "package_prepared", "destination": str(destination),
            "checkpoint_sha256": checkpoint_hash, "tokenizer_sha256": tokenizer_hash,
            "production_approval": False, "activation_performed": False}

def main() -> None:
    parser = argparse.ArgumentParser(description="Gate and package NOVA research checkpoints for local inference.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--release-gate", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.run_dir, args.evaluation, args.release_gate, args.destination)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
