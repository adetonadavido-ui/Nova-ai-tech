"""Local, approval-gated registry for NOVA fine-tuned model checkpoints.

This tool manages metadata and active-model pointers only. It does not train,
download, copy, serve, or modify model weights.
"""
import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_registry(path: Path) -> dict:
    if not path.exists():
        return {"schema_version": 1, "active": None, "previous_active": None, "models": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("models"), dict):
        raise ValueError("Unsupported or invalid model registry.")
    return data


def save_registry(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def register(args) -> None:
    registry = load_registry(args.registry)
    if args.name in registry["models"]:
        raise ValueError("That model name is already registered; choose a new version name.")
    checkpoint = Path(args.checkpoint_dir).expanduser().resolve()
    manifest = Path(args.dataset_manifest).expanduser().resolve()
    report = Path(args.eval_report).expanduser().resolve()
    if not checkpoint.is_dir():
        raise ValueError("Checkpoint directory does not exist.")
    if not manifest.is_file() or not report.is_file():
        raise ValueError("Dataset manifest and evaluation report must both exist.")
    evaluation = json.loads(report.read_text(encoding="utf-8"))
    if not isinstance(evaluation.get("examples"), int) or evaluation["examples"] < 1:
        raise ValueError("Evaluation report must contain at least one evaluated example.")
    coverage = evaluation.get("keyword_coverage")
    if coverage is not None and (not isinstance(coverage, (int, float)) or not 0 <= coverage <= 1):
        raise ValueError("Evaluation keyword_coverage must be between 0 and 1 or null.")

    registry["models"][args.name] = {
        "name": args.name,
        "checkpoint_dir": str(checkpoint),
        "base_model": args.base_model,
        "dataset_manifest": str(manifest),
        "evaluation_report": str(report),
        "evaluation_examples": evaluation["examples"],
        "keyword_coverage": coverage,
        "license": args.license,
        "human_reviewed_at_registration": bool(args.human_reviewed),
        "notes": args.notes,
        "status": "candidate",
        "registered_at": now(),
    }
    save_registry(args.registry, registry)
    print(f"Registered {args.name} as a candidate. It is not active.")


def promote(args) -> None:
    if not args.approve or not args.human_reviewed:
        raise ValueError("Promotion requires both --approve and --human-reviewed.")
    registry = load_registry(args.registry)
    item = registry["models"].get(args.name)
    if item is None:
        raise ValueError("Model version is not registered.")
    if not Path(item["checkpoint_dir"]).is_dir():
        raise ValueError("Checkpoint directory is missing; refusing promotion.")
    if not Path(item["evaluation_report"]).is_file():
        raise ValueError("Evaluation report is missing; refusing promotion.")
    if registry.get("active") == args.name:
        print(f"{args.name} is already active.")
        return
    old = registry.get("active")
    if old and old in registry["models"]:
        registry["models"][old]["status"] = "previous"
    item["status"] = "active"
    item["promoted_at"] = now()
    item["promotion_human_reviewed"] = True
    registry["previous_active"] = old
    registry["active"] = args.name
    save_registry(args.registry, registry)
    print(f"Promoted {args.name}. Previous active version: {old or 'none'}.")


def rollback(args) -> None:
    if not args.approve or not args.human_reviewed:
        raise ValueError("Rollback requires both --approve and --human-reviewed.")
    registry = load_registry(args.registry)
    target = registry.get("previous_active")
    if not target or target not in registry["models"]:
        raise ValueError("There is no previous model version to roll back to.")
    item = registry["models"][target]
    if not Path(item["checkpoint_dir"]).is_dir():
        raise ValueError("Previous checkpoint directory is missing; refusing rollback.")
    current = registry.get("active")
    if current and current in registry["models"]:
        registry["models"][current]["status"] = "candidate"
    item["status"] = "active"
    item["promoted_at"] = now()
    registry["active"] = target
    registry["previous_active"] = current
    save_registry(args.registry, registry)
    print(f"Rolled back to {target}.")


def export_serving(args) -> None:
    """Export a minimal serving manifest for the currently approved active adapter."""
    registry = load_registry(args.registry)
    active_name = registry.get("active")
    item = registry["models"].get(active_name) if active_name else None
    if not item or item.get("status") != "active" or item.get("promotion_human_reviewed") is not True:
        raise ValueError("No human-reviewed active adapter is available to export.")
    checkpoint = Path(item["checkpoint_dir"]).resolve()
    if not checkpoint.is_dir() or not (checkpoint / "adapter_config.json").is_file():
        raise ValueError("The active adapter checkpoint or adapter_config.json is missing.")
    manifest = {
        "schema_version": 1,
        "name": item["name"],
        "base_model": item["base_model"],
        "adapter_path": str(checkpoint),
        "status": "active",
        "human_reviewed": True,
        "exported_at": now(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(f"Exported approved serving manifest for {item['name']} to {args.output}")


def show(args) -> None:
    registry = load_registry(args.registry)
    print(json.dumps({
        "active": registry.get("active"),
        "previous_active": registry.get("previous_active"),
        "models": registry["models"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage local NOVA model checkpoint releases.")
    parser.add_argument("--registry", type=Path, default=Path("training/model_registry.json"))
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("register", help="Register a checkpoint as an inactive candidate.")
    add.add_argument("--name", required=True)
    add.add_argument("--checkpoint-dir", required=True)
    add.add_argument("--base-model", required=True)
    add.add_argument("--dataset-manifest", required=True)
    add.add_argument("--eval-report", required=True)
    add.add_argument("--license", required=True)
    add.add_argument("--notes", default="")
    add.add_argument("--human-reviewed", action="store_true")
    add.set_defaults(func=register)

    activate = commands.add_parser("promote", help="Activate a reviewed candidate.")
    activate.add_argument("--name", required=True)
    activate.add_argument("--approve", action="store_true")
    activate.add_argument("--human-reviewed", action="store_true")
    activate.set_defaults(func=promote)

    undo = commands.add_parser("rollback", help="Restore the previous active version.")
    undo.add_argument("--approve", action="store_true")
    undo.add_argument("--human-reviewed", action="store_true")
    undo.set_defaults(func=rollback)

    export = commands.add_parser("export-serving", help="Export the approved active adapter for a GPU inference host.")
    export.add_argument("--output", type=Path, required=True)
    export.set_defaults(func=export_serving)

    listing = commands.add_parser("list", help="Show registered model versions.")
    listing.set_defaults(func=show)

    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"Registry error: {error}") from error


if __name__ == "__main__":
    main()
