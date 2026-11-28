"""Compare completed NOVA scratch runs across tokenizer formats.

Only compares runs with identical source corpus, document split, non-tokenizer
training settings and architecture dimensions. Uses approximate held-out
bits-per-byte rather than raw token loss because token vocabularies differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run(run_dir: Path) -> dict:
    root = Path(run_dir).resolve()
    manifest_path = root / "training_manifest.json"
    checkpoint_path = root / "best.pt"
    if not manifest_path.is_file() or not checkpoint_path.is_file():
        raise ValueError(f"{root} must contain training_manifest.json and best.pt")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprints = manifest.get("run_fingerprints")
    performance = manifest.get("training_performance")
    if not isinstance(fingerprints, dict) or fingerprints.get("schema") != "nova-run-fingerprints-v1":
        raise ValueError(f"{root} has no supported reproducibility fingerprints.")
    if not isinstance(performance, dict):
        raise ValueError(f"{root} has no training_performance metrics.")
    bpb = performance.get("best_validation_bits_per_byte")
    if not isinstance(bpb, (int, float)) or not math.isfinite(bpb) or bpb <= 0:
        raise ValueError(f"{root} has no valid best_validation_bits_per_byte.")
    for field in ("source_manifest_sha256", "corpus_split_sha256"):
        value = fingerprints.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{root} has an invalid {field} fingerprint.")
    settings = fingerprints.get("training_settings")
    config = manifest.get("config")
    args = manifest.get("training_args")
    if not isinstance(settings, dict) or not isinstance(config, dict) or not isinstance(args, dict):
        raise ValueError(f"{root} is missing configuration metadata.")
    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict) or not all(
        isinstance(tokenizer.get(field), str) and tokenizer[field]
        for field in ("type", "format")
    ):
        raise ValueError(f"{root} has incomplete tokenizer metadata.")
    return {
        "run_dir": str(root),
        "model_version": manifest.get("version"),
        "tokenizer_type": tokenizer["type"],
        "tokenizer_format": tokenizer["format"],
        "source_manifest_sha256": fingerprints.get("source_manifest_sha256"),
        "corpus_split_sha256": fingerprints.get("corpus_split_sha256"),
        "training_settings": settings,
        "config": config,
        "target_steps": args.get("steps"),
        "best_validation_bits_per_byte": float(bpb),
        "validation_loss_per_token": manifest.get("best_validation_loss"),
        "training_performance": performance,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "release_status": manifest.get("release_status", "unspecified"),
    }


def compatibility_signature(record: dict) -> dict:
    settings = {
        key: value for key, value in record["training_settings"].items()
        if key not in {"tokenizer_type", "vocab_size"}
    }
    config = {key: value for key, value in record["config"].items() if key != "vocab_size"}
    return {
        "source_manifest_sha256": record["source_manifest_sha256"],
        "corpus_split_sha256": record["corpus_split_sha256"],
        "training_settings": settings,
        "architecture_config": config,
        "target_steps": record["target_steps"],
    }


def compare_runs(run_dirs: list[Path]) -> dict:
    if len(run_dirs) < 2:
        raise ValueError("Supply at least two completed run directories.")
    records = [load_run(path) for path in run_dirs]
    signatures = [compatibility_signature(record) for record in records]
    first = signatures[0]
    if any(signature != first for signature in signatures[1:]):
        raise ValueError(
            "Runs are not comparable: source corpus, document split, architecture, "
            "target steps or non-tokenizer training settings differ."
        )
    formats = {record["tokenizer_format"] for record in records}
    if len(formats) < 2:
        raise ValueError("At least two distinct tokenizer formats are required.")
    ordered = sorted(records, key=lambda record: record["best_validation_bits_per_byte"])
    return {
        "schema": "nova-cross-tokenizer-run-comparison-v1",
        "comparison_basis": first,
        "ranking_by_approx_validation_bits_per_byte": [
            {
                "run_dir": record["run_dir"],
                "tokenizer_type": record["tokenizer_type"],
                "tokenizer_format": record["tokenizer_format"],
                "approx_validation_bits_per_byte": record["best_validation_bits_per_byte"],
                "validation_loss_per_token": record["validation_loss_per_token"],
                "training_tokens_per_second": record["training_performance"].get("estimated_training_tokens_per_second"),
                "steps_per_second": record["training_performance"].get("steps_per_second"),
                "peak_cuda_memory_allocated_bytes": record["training_performance"].get("peak_cuda_memory_allocated_bytes"),
                "checkpoint_sha256": record["checkpoint_sha256"],
                "release_status": record["release_status"],
            }
            for record in ordered
        ],
        "interpretation": [
            "Lower approximate held-out bits-per-byte is better only within this strictly matched experiment set.",
            "Bits-per-byte is derived from token-average validation loss and held-out UTF-8 byte count; it is an approximation, not a benchmark standard.",
            "Training throughput and memory depend on hardware and software; compare only runs on the same environment.",
            "This report does not certify factuality, safety, instruction following or production readiness.",
            "No checkpoint is automatically selected, activated or deployed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare matched NOVA runs across tokenizer formats.")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("training/runs/cross-tokenizer-comparison.json"))
    args = parser.parse_args()
    try:
        report = compare_runs(args.run_dirs)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "comparison_created", "runs": len(report["ranking_by_approx_validation_bits_per_byte"]),
                      "output": str(args.output), "automatic_selection": False}, indent=2))


if __name__ == "__main__":
    main()
