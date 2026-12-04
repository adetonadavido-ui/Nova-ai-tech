"""Central NOVA-Scratch research pipeline controller.

Dry-run is the default. Pass --execute to run local Python stages.
The controller never uploads data, starts paid services, or grants production approval.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from runtime_telemetry import emit_event
from experiment_manager import create_experiment, update_experiment
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"

def command(script: str, *args: object) -> list[str]:
    return [sys.executable, str(TRAINING / script), *[str(x) for x in args]]

def build_plan(args) -> list[tuple[str, list[str]]]:
    out = args.output_dir.resolve()
    corpus = args.corpus.resolve()
    manifest = args.manifest.resolve()
    needs_torch = bool(args.pretrain or args.base_checkpoint or args.test or args.train or args.validation)
    plan = [
        ("environment_preflight", command("preflight.py", "--corpus", corpus, "--manifest", manifest,
             "--output", out / "preflight-report.json", *(["--needs-torch"] if needs_torch else []))),
        ("corpus_audit", command("audit_corpus.py", "--corpus", corpus, "--manifest", manifest,
             "--output", out / "corpus-audit.json", "--vocab-size", args.vocab_size, "--seed", args.seed,
             "--validation-fraction", args.validation_fraction)),
        ("corpus_text_cleaning_audit", command("audit_corpus_text_cleaning.py",
             "--corpus", corpus, "--manifest", manifest,
             "--output", out / "corpus-text-cleaning-audit.json")),
        ("dialogue_corpus_audit", command("audit_dialogue_corpus.py", "--corpus", corpus, "--manifest", manifest,
             "--output", out / "dialogue-corpus-audit.json")),
        ("tokenizer_comparison", command("compare_tokenizers.py", "--corpus", corpus,
             "--manifest", manifest, "--output", out / "tokenizer-comparison.json",
             "--vocab-size", args.bpe_vocab_size, "--seed", args.seed,
             "--validation-fraction", args.validation_fraction)),
    ]

    supplied_sft = [args.train, args.validation, args.test]
    # A standalone --test is valid for evaluation. SFT begins only when
    # --train or --validation is supplied, and then all three splits are required.
    has_sft_inputs = args.train is not None or args.validation is not None
    if has_sft_inputs and not all(supplied_sft):
        raise ValueError("SFT requires all three files: --train, --validation, and --test.")
    has_sft = all(supplied_sft)

    checkpoint = args.base_checkpoint.resolve() if args.base_checkpoint else None
    if args.pretrain:
        pretrain_dir = out / "pretraining"
        plan.append(("scratch_pretraining", command("pretrain_from_scratch.py",
            "--corpus", corpus, "--manifest", manifest, "--output", pretrain_dir,
            "--tokenizer", args.tokenizer,
            "--vocab-size", args.bpe_vocab_size if args.tokenizer == "bpe" else args.vocab_size,
            "--device", args.device, "--steps", args.pretrain_steps, "--seed", args.seed)))
        checkpoint = pretrain_dir / "best.pt"
        plan.append(("scratch_checkpoint_compatibility", command("validate_checkpoint.py",
            "--checkpoint", checkpoint, "--tokenizer", pretrain_dir / "tokenizer.json",
            "--output", out / "scratch_checkpoint_compatibility.json")))
        plan.append(("training_regression_monitor", command("regression_monitor.py",
            "--run-dir", pretrain_dir, "--output", out / "training-regression-report.json")))
    elif args.base_checkpoint:
        plan.append(("base_checkpoint_compatibility", command("validate_checkpoint.py",
            "--checkpoint", checkpoint, "--tokenizer", checkpoint.parent / "tokenizer.json",
            "--output", out / "base_checkpoint_compatibility.json")))

    final_checkpoint = checkpoint
    if has_sft:
        if checkpoint is None:
            raise ValueError("SFT data was supplied but no checkpoint is available; use --base-checkpoint or --pretrain.")
        dataset_manifest = out / "sft-dataset-manifest.json"
        plan.append(("sft_dataset_validation", command("prepare_sft_dataset.py",
            "--train", args.train.resolve(), "--validation", args.validation.resolve(),
            "--test", args.test.resolve(), "--output", dataset_manifest)))
        sft_dir = out / "instruction-tuning"
        plan.append(("instruction_finetuning", command("finetune_instructions.py",
            "--base-checkpoint", checkpoint, "--train", args.train.resolve(),
            "--validation", args.validation.resolve(), "--output", sft_dir,
            "--device", args.device, "--steps", args.sft_steps, "--seed", args.seed)))
        final_checkpoint = sft_dir / "best.pt"
        plan.append(("final_checkpoint_compatibility", command("validate_checkpoint.py",
            "--checkpoint", final_checkpoint, "--tokenizer", sft_dir / "tokenizer.json",
            "--output", out / "final_checkpoint_compatibility.json")))

    evaluation = None
    if args.test:
        if final_checkpoint is None:
            raise ValueError("--test requires --base-checkpoint or --pretrain.")
        evaluation = out / "evaluation.json"
        plan.append(("independent_heldout_evaluation", command("evaluate_nova.py",
            "--checkpoint", final_checkpoint, "--test", args.test.resolve(),
            "--output", evaluation, "--device", args.eval_device)))
        plan.append(("evaluation_category_scorecard", command("evaluation_suite.py",
            "--evaluation-report", evaluation, "--output", out / "evaluation-scorecard.json")))
        plan.append(("model_quality_intelligence", command("model_quality_intelligence.py",
            "--root", out, "--output", out / "model-quality-intelligence.json")))
        error_analysis = out / "error-analysis.json"
        plan.append(("evaluation_error_analysis", command("analyze_errors.py",
            "--evaluation-report", evaluation, "--output", error_analysis)))
        learning_args = ["--error-analysis", error_analysis, "--taxonomy", TRAINING / "skill_taxonomy.json",
                         "--output", out / "learning-intelligence-plan.json"]
        if has_sft:
            learning_args.extend(["--dataset-manifest", out / "sft-dataset-manifest.json"])
        plan.append(("learning_intelligence_plan", command("learning_intelligence.py", *learning_args)))
        plan.append(("research_cycle_proposal", command("research_cycle_planner.py",
            "--learning-plan", out / "learning-intelligence-plan.json",
            "--output", out / "research-cycle-proposal.json")))

    # Register every checkpoint participating in this run only after its
    # tokenizer/architecture compatibility gate has passed.
    registry = out / "checkpoint-artifact-registry.jsonl"
    checkpoints_to_register = []
    if args.pretrain:
        checkpoints_to_register.append(("scratch_checkpoint_register", out / "pretraining" / "best.pt"))
    elif args.base_checkpoint:
        checkpoints_to_register.append(("base_checkpoint_register", args.base_checkpoint.resolve()))
    if has_sft:
        checkpoints_to_register.append(("final_checkpoint_register", out / "instruction-tuning" / "best.pt"))
    seen_checkpoints = set()
    for stage_name, checkpoint_path in checkpoints_to_register:
        resolved = checkpoint_path.resolve()
        if resolved in seen_checkpoints:
            continue
        seen_checkpoints.add(resolved)
        plan.append((stage_name, command("checkpoint_artifact_registry.py",
            "--registry", registry, "register", "--checkpoint", resolved,
            "--run-root", resolved.parent)))
    plan.append(("checkpoint_registry_verify", command("checkpoint_artifact_registry.py",
        "--registry", registry, "verify", "--all")))

    plan.append(("model_lineage_index", command("model_lineage.py", "--root", out,
        "--index", out / "model-lineage.jsonl", "index")))
    plan.append(("model_version_comparison", command("model_lineage.py", "--root", out,
        "--index", out / "model-lineage.jsonl", "compare", "--output", out / "model-comparison.json")))
    plan.append(("run_dashboard", command("runtime_dashboard.py", "--run-dir", out,
        "--output", out / "dashboard.html")))

    if args.review:
        if final_checkpoint is None or evaluation is None:
            raise ValueError("--review requires a checkpoint and an evaluation report from this pipeline.")
        plan.append(("research_demo_release_gate", command("release_gate.py",
            "--checkpoint", final_checkpoint, "--evaluation", evaluation,
            "--review", args.review.resolve(), "--output", out / "release-gate.json")))
        plan.append(("serving_package_prepare", command("package_for_serving.py",
            "--run-dir", final_checkpoint.parent, "--evaluation", evaluation,
            "--release-gate", out / "release-gate.json",
            "--destination", out / "serving-package")))
    return plan

def main() -> int:
    parser = argparse.ArgumentParser(description="Coordinate the NOVA-Scratch research pipeline.")
    parser.add_argument("--execute", action="store_true", help="Actually execute stages; without this flag, only print the plan.")
    parser.add_argument("--output-dir", type=Path, default=Path("training/runs/orchestrated-v1"))
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--vocab-size", type=int, default=12000)
    parser.add_argument("--bpe-vocab-size", type=int, default=2000)
    parser.add_argument("--tokenizer", choices=("word", "bpe"), default="bpe")
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrain", action="store_true", help="Train a fresh randomly initialised NOVA-Scratch checkpoint.")
    parser.add_argument("--pretrain-steps", type=int, default=40)
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--validation", type=Path, default=None)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--review", type=Path, default=None, help="Human review JSON for research-demo gate; never generated automatically.")
    parser.add_argument("--sft-steps", type=int, default=100)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--eval-device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    if args.pretrain_steps < 1 or args.sft_steps < 1 or args.vocab_size < 7 or args.bpe_vocab_size < 263:
        parser.error("steps must be positive; word vocab >=7 and BPE vocab >=263.")
    if not 0.05 <= args.validation_fraction <= 0.4:
        parser.error("validation-fraction must be between 0.05 and 0.4.")
    try:
        plan = build_plan(args)
    except ValueError as error:
        parser.error(str(error))

    print(json.dumps({
        "controller": "nova-training-orchestrator-v1",
        "mode": "execute" if args.execute else "dry_run",
        "output_dir": str(args.output_dir.resolve()),
        "stages": [{"name": name, "command": cmd} for name, cmd in plan],
        "safety": [
            "No stage runs unless --execute is supplied.",
            "SFT is skipped unless train and validation are supplied with the complete train/validation/test set.",
            "The test split is used only by the independent evaluator, never the SFT trainer.",
            "Release gate requires a real human review record and cannot approve production.",
            "Training runs locally on the selected available device; no paid API or GPU service is invoked.",
        ],
    }, indent=2))
    if not args.execute:
        print("\nDry run only. Add --execute when you are ready to run these commands locally.")
        return 0

    args.output_dir.resolve().mkdir(parents=True, exist_ok=True)
    run_manifest = args.output_dir.resolve() / "pipeline-run-manifest.json"
    experiment_config = {
        "tokenizer": args.tokenizer, "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "model": {"vocab_size": args.bpe_vocab_size if args.tokenizer == "bpe" else args.vocab_size,
                  "pretrain_steps": args.pretrain_steps, "sft_steps": args.sft_steps,
                  "device": args.device, "eval_device": args.eval_device},
        "pretrain": args.pretrain, "has_sft": bool(args.train and args.validation and args.test),
        "has_evaluation": bool(args.test),
    }
    source_paths = {
        "corpus_manifest": args.manifest.resolve(),
        "sft_train": args.train.resolve() if args.train else None,
        "sft_validation": args.validation.resolve() if args.validation else None,
        "sft_test": args.test.resolve() if args.test else None,
        "base_checkpoint": args.base_checkpoint.resolve() if args.base_checkpoint else None,
    }
    experiment = create_experiment(args.output_dir.resolve(),
        args.output_dir.resolve().parent / "experiments.jsonl",
        experiment_config, source_paths)
    run_record = {"controller": "nova-training-orchestrator-v1", "status": "running",
                  "experiment_id": experiment["run_id"],
                  "started_at": datetime.now(timezone.utc).isoformat(),
                  "stages": [{"name": name, "command": cmd, "status": "pending"} for name, cmd in plan]}
    def save_manifest():
        run_manifest.write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")
    save_manifest()
    emit_event(args.output_dir.resolve(), "orchestrator", "run_started", stage_count=len(plan))
    for index, (name, cmd) in enumerate(plan, 1):
        run_record["stages"][index-1]["status"] = "running"
        run_record["stages"][index-1]["started_at"] = datetime.now(timezone.utc).isoformat()
        save_manifest()
        emit_event(args.output_dir.resolve(), "orchestrator", "stage_started", stage_name=name, command=cmd)
        print(f"\n[{index}/{len(plan)}] START {name}", flush=True)
        result = subprocess.run(cmd, cwd=ROOT, check=False)
        if result.returncode != 0:
            run_record["stages"][index-1]["status"] = "failed"
            run_record["stages"][index-1]["return_code"] = result.returncode
            run_record["status"] = "failed"
            run_record["failed_stage"] = name
            run_record["finished_at"] = datetime.now(timezone.utc).isoformat()
            save_manifest()
            emit_event(args.output_dir.resolve(), "orchestrator", "stage_failed", stage_name=name, return_code=result.returncode)
            update_experiment(args.output_dir.resolve(), "failed", stage=name,
                              failure={"return_code": result.returncode, "stage": name})
            print(json.dumps({"status": "stopped", "failed_stage": name,
                              "return_code": result.returncode,
                              "completed_stages": [entry["name"] for entry in run_record["stages"] if entry["status"] == "completed"],
                              "manifest": str(run_manifest)}, indent=2))
            return result.returncode or 1
        run_record["stages"][index-1]["status"] = "completed"
        run_record["stages"][index-1]["return_code"] = 0
        run_record["stages"][index-1]["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_manifest()
        emit_event(args.output_dir.resolve(), "orchestrator", "stage_completed", stage_name=name, return_code=0)
        update_experiment(args.output_dir.resolve(), "running", stage=name)
        print(f"[{index}/{len(plan)}] PASS {name}", flush=True)
    run_record["status"] = "commands_completed"
    run_record["finished_at"] = datetime.now(timezone.utc).isoformat()
    save_manifest()
    emit_event(args.output_dir.resolve(), "orchestrator", "run_completed", completed_stage_count=len(plan))
    update_experiment(args.output_dir.resolve(), "completed", stage="orchestrator_complete")
    print(json.dumps({"status": "pipeline_commands_completed",
                      "completed_stages": [name for name, _ in plan],
                      "manifest": str(run_manifest),
                      "note": "This records successful process exit codes, not model quality or production readiness."}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
