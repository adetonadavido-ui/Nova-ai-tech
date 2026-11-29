"""Analyse append-only NOVA training telemetry for loss regressions.

This is an advisory monitor: it never stops training, changes a checkpoint,
or approves a model. It needs at least two validation events to compare trends.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def load_evaluations(events_path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(Path(events_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{events_path}:{line_no}: invalid JSON: {error}") from error
        if event.get("schema") != "nova-run-event-v1":
            continue
        if event.get("stage") != "scratch_pretraining" or event.get("event") != "evaluation":
            continue
        step = event.get("step")
        loss = event.get("validation_loss")
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError(f"{events_path}:{line_no}: invalid evaluation step.")
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss <= 0:
            raise ValueError(f"{events_path}:{line_no}: invalid validation_loss.")
        rows.append({
            "step": step,
            "validation_loss": float(loss),
            "train_loss": event.get("train_loss"),
            "validation_bits_per_byte": event.get("validation_bits_per_byte"),
        })
    rows.sort(key=lambda item: item["step"])
    deduplicated = {}
    for row in rows:
        deduplicated[row["step"]] = row
    return list(deduplicated.values())


def analyse(evaluations: list[dict], window: int = 3,
            regression_threshold: float = 0.05,
            overfit_gap_threshold: float = 0.5) -> dict:
    if window < 1:
        raise ValueError("window must be positive.")
    if not 0 < regression_threshold <= 2:
        raise ValueError("regression_threshold must be between 0 and 2.")
    if not 0 <= overfit_gap_threshold <= 10:
        raise ValueError("overfit_gap_threshold must be between 0 and 10.")
    if not evaluations:
        raise ValueError("No valid scratch-pretraining evaluation events were found.")
    for index, item in enumerate(evaluations):
        if not isinstance(item, dict):
            raise ValueError(f"evaluation {index}: expected an object.")
        step = item.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError(f"evaluation {index}: invalid evaluation step.")
        loss = item.get("validation_loss")
        if (isinstance(loss, bool) or not isinstance(loss, (int, float))
                or not math.isfinite(loss) or loss <= 0):
            raise ValueError(f"evaluation {index}: invalid validation_loss.")
    losses = [float(item["validation_loss"]) for item in evaluations]
    warnings = []
    if len(losses) >= 2:
        prior = losses[-2]
        latest = losses[-1]
        if latest > prior * (1 + regression_threshold):
            warnings.append({
                "code": "latest_validation_regression",
                "message": "Latest validation loss rose beyond the configured threshold.",
                "previous_loss": prior, "latest_loss": latest,
            })
    if len(losses) >= window * 2:
        previous_window = statistics.mean(losses[-2 * window:-window])
        latest_window = statistics.mean(losses[-window:])
        if latest_window > previous_window * (1 + regression_threshold):
            warnings.append({
                "code": "sustained_validation_regression",
                "message": "Recent mean validation loss is worse than the preceding window.",
                "previous_window_mean": round(previous_window, 6),
                "latest_window_mean": round(latest_window, 6),
            })
    paired = [
        item for item in evaluations
        if isinstance(item.get("train_loss"), (int, float))
        and not isinstance(item.get("train_loss"), bool)
        and math.isfinite(item["train_loss"]) and item["train_loss"] > 0
    ]
    if paired:
        latest = paired[-1]
        gap = latest["validation_loss"] - latest["train_loss"]
        if gap > overfit_gap_threshold:
            warnings.append({
                "code": "possible_train_validation_gap",
                "message": "Latest validation loss is substantially above the sampled training loss; inspect for overfitting or batch noise.",
                "train_loss": latest["train_loss"],
                "validation_loss": latest["validation_loss"],
                "gap": round(gap, 6),
            })
    best = min(evaluations, key=lambda item: item["validation_loss"])
    latest = evaluations[-1]
    return {
        "schema": "nova-training-regression-report-v1",
        "status": "warning" if warnings else "no_regression_detected",
        "evaluation_count": len(evaluations),
        "first_step": evaluations[0]["step"],
        "latest_step": latest["step"],
        "latest_validation_loss": latest["validation_loss"],
        "best_validation_loss": best["validation_loss"],
        "best_step": best["step"],
        "validation_loss_change_from_best": round(
            (latest["validation_loss"] - best["validation_loss"]) / best["validation_loss"], 6
        ),
        "warnings": warnings,
        "policy": {
            "automatic_training_stop": False,
            "automatic_checkpoint_selection": False,
            "release_approval": False,
            "note": "A warning is advisory. Sparse validation samples, stochastic batches and short runs can produce noisy trends.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor NOVA scratch-training loss trends.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--regression-threshold", type=float, default=0.05)
    parser.add_argument("--overfit-gap-threshold", type=float, default=0.5)
    args = parser.parse_args()
    events_path = args.run_dir / "events.jsonl"
    try:
        report = analyse(load_evaluations(events_path), args.window,
                         args.regression_threshold, args.overfit_gap_threshold)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
