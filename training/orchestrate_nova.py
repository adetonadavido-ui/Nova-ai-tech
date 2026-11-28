"""Central NOVA-Scratch pipeline controller.

Default mode is a safe plan-only preview. Pass --execute to run stages locally.
No network calls, paid APIs, or cloud compute are used by this controller.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def command(script: str, *args: object) -> list[str]:
    return [sys.executable, str(TRAINING / script), *[str(x) for x in args]]


def build_plan(args) -> list[dict]:
    run_dir = (ROOT / args.run_dir).resolve()
    if ROOT not in run_dir.parents:
        raise ValueError("--run-dir must be a child directory of the repository.")
    corpus = (ROOT / args.corpus).resolve()
    manifest = (ROOT / args.manifest).resolve()
    audit_report = run_dir / "corpus-audit.json"
    comparison_report = run_dir / "tokenizer-comparison.json"
    pretrain_dir = run_dir / "pretraining"
    sft_manifest = run_dir / "sft-dataset-manifest.json"
    sft_dir = run_dir / "instruction-tuning"
    evaluation_report = run_dir / "evaluation.json"
    gate_report = run_dir / "release-gate.json"

    plan = [
        {"name": "corpus_audit", "required": True,
         "argv": command("audit_corpus.py", "--corpus", corpus, "--manifest", manifest,
                         "--output", audit_report, "--vocab-size", args.vocab_size,
                         "--validation-fraction", args.validation_fraction, "--seed", args.seed)},
        {"name": "tokenizer_comparison", "required": True,
         "argv": command("compare_tokenizers.py", "--corpus", corpus, "--manifest", manifest,
                         "--output", comparison_report, "--vocab-size", args.vocab_size,
                         "--validation-fraction", args.validation_fraction, "--seed", args.seed)},
        {"name": "scratch_pretraining", "required": True,
         "argv": command("pretrain_from_scratch.py", "--corpus", corpus, "--manifest", manifest,
                         "--output", pretrain_dir, "--vocab-size", args.vocab_size,
                         "--tokenizer", args.tokenizer, "--device", args.device,
                         "--context", args.context, "--width", args.width,
                         "--layers", args.layers, "--heads", args.heads,
                         "--batch-size", args.batch_size, "--steps", args.steps,
                         "--eval-interval", args.eval_interval, "--seed", args.seed,
                         "--validation-fraction", args.validation_fraction)},
    ]

    train = (ROOT / args.sft_train).resolve()
    validation = (ROOT / args.sft_validation).resolve()
    test = (ROOT / args.sft_test).resolve()
    if args.with_sft:
        plan.append({"name": "sft_dataset_validation", "required": True,
                     "argv": command("prepare_sft_dataset.py", "--train", train,
                                     "--validation", validation, "--test", test,
                                     "--output", sft_manifest)})
        plan.append({"name": "instruction_finetuning", "required": True,
                     "argv": command("finetune_instructions.py", "--base-checkpoint",
                                     pretrain_dir / "best.pt", "--tokenizer",
                                     pretrain_dir / "tokenizer.json", "--train", train,
                                     "--validation", validation, "--output", sft_dir,
                                     "--device", args.device, "--steps", args.sft_steps,
                                     "--seed", args.seed)})
        evaluation_checkpoint = sft_dir / "best.pt"
        evaluation_tokenizer = sft_dir / "tokenizer.json"
    else:
        evaluation_checkpoint = pretrain_dir / "best.pt"
        evaluation_tokenizer = pretrain_dir / "tokenizer.json"

    if args.with_evaluation:
        plan.append({"name": "independent_heldout_evaluation", "required": True,
                     "argv": command("evaluate_nova.py", "--checkpoint", evaluation_checkpoint,
                                     "--tokenizer", evaluation_tokenizer, "--test", test,
                                     "--output", evaluation_report, "--device",
                                     "cpu" if args.device == "auto" else args.device)})
        if args.review:
            plan.append({"name": "research_release_gate", "required": True,
                         "argv": command("release_gate.py", "--checkpoint", evaluation_checkpoint,
                                         "--evaluation", evaluation_report, "--review",
                                         (ROOT / args.review).resolve(), "--output", gate_report)})
    return plan


def run_plan(plan: list[dict], execute: bool, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "controller.log"
    state = {
        "controller": "nova-training-orchestrator-v1",
        "mode": "execute" if execute else "plan_only",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(ROOT),
        "stages": [],
        "status": "planned" if not execute else "running",
    }
    for stage in plan:
        argv = stage["argv"]
        row = {"name": stage["name"], "required": stage["required"],
               "command": shlex.join(argv), "status": "planned"}
        state["stages"].append(row)
        print(f"[{row['status'].upper()}] {row['name']}: {row['command']}", flush=True)
        if not execute:
            continue
        row["status"] = "running"
        started = time.time()
        try:
            result = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, check=False)
            row["return_code"] = result.returncode
            row["elapsed_seconds"] = round(time.time() - started, 3)
            row["stdout"] = result.stdout[-12000:]
            row["stderr"] = result.stderr[-12000:]
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n===== {stage['name']} =====\n$ {shlex.join(argv)}\n")
                log.write(result.stdout)
                log.write(result.stderr)
            row["status"] = "completed" if result.returncode == 0 else "failed"
        except OSError as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
        print(f"[{row['status'].upper()}] {stage['name']}", flush=True)
        if row["status"] != "completed":
            state["status"] = "blocked"
            state["blocked_at"] = stage["name"]
            break
    else:
        if execute:
            state["status"] = "completed"
        else:
            state["status"] = "plan_ready"
    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    state_path = run_dir / "orchestrator_manifest.json"
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": state["status"], "manifest": str(state_path),
                      "completed_stages": sum(s["status"] == "completed" for s in state["stages"]),
                      "planned_stages": len(state["stages"])}, indent=2))
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description="Coordinate the complete local NOVA-Scratch research pipeline.")
    parser.add_argument("--execute", action="store_true", help="Run commands. Without this flag, only print a plan.")
    parser.add_argument("--run-dir", default="training/runs/orchestrator-v1")
    parser.add_argument("--corpus", default="training/corpus")
    parser.add_argument("--manifest", default="training/corpus/corpus_manifest.json")
    parser.add_argument("--tokenizer", choices=("word", "bpe"), default="bpe")
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--sft-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--with-sft", action="store_true", help="Include SFT; requires approved train/validation/test JSONL files.")
    parser.add_argument("--sft-train", default="data/sft/train.jsonl")
    parser.add_argument("--sft-validation", default="data/sft/validation.jsonl")
    parser.add_argument("--sft-test", default="data/sft/test.jsonl")
    parser.add_argument("--with-evaluation", action="store_true", help="Include held-out evaluation; requires test JSONL.")
    parser.add_argument("--review", default=None, help="Optional completed human research-demo review JSON; never generated by the controller.")
    args = parser.parse_args()
    if args.vocab_size < 263 or args.context < 16 or args.width % args.heads:
        parser.error("Use vocab-size >= 263, context >= 16, and width divisible by heads.")
    if not 0.05 <= args.validation_fraction <= 0.4:
        parser.error("validation-fraction must be between 0.05 and 0.4.")
    if min(args.width, args.layers, args.heads, args.batch_size, args.steps,
           args.eval_interval, args.sft_steps) < 1:
        parser.error("Model dimensions and step counts must be positive.")
    if args.with_sft and not args.with_evaluation:
        parser.error("--with-sft requires --with-evaluation so the held-out test remains a separate final stage.")
    run_dir = (ROOT / args.run_dir).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        parser.error(f"Run directory is not empty: {run_dir}. Choose a new --run-dir.")
    try:
        plan = build_plan(args)
        state = run_plan(plan, args.execute, run_dir)
    except (ValueError, OSError) as exc:
        print(f"Controller configuration error: {exc}", file=sys.stderr)
        return 2
    return 0 if state["status"] in {"plan_ready", "completed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
