"""Build an offline NOVA dashboard from nested run telemetry and lineage reports."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
from runtime_telemetry import sha256

def _read_jsonl_tree(root: Path, filename: str) -> list[dict]:
    records = []
    for path in sorted(root.rglob(filename)):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid JSON: {error}")
            record["_source_file"] = str(path.relative_to(root))
            records.append(record)
    return records

def build(run_dir: Path) -> dict:
    root = Path(run_dir).resolve()
    events = _read_jsonl_tree(root, "events.jsonl")
    lineage = _read_jsonl_tree(root, "model-lineage.jsonl")
    artifacts = {}
    for name in ("best.pt", "last.pt", "tokenizer.json"):
        matches = sorted(root.rglob(name))
        artifacts[name] = [{
            "path": str(path.relative_to(root)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        } for path in matches]
    comparison_path = root / "model-comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8")) if comparison_path.is_file() else None
    tokenizer_path = root / "tokenizer-comparison.json"
    tokenizer_comparison = json.loads(tokenizer_path.read_text(encoding="utf-8")) if tokenizer_path.is_file() else None
    cross_path = root / "cross-tokenizer-comparison.json"
    cross_comparison = json.loads(cross_path.read_text(encoding="utf-8")) if cross_path.is_file() else None
    regression_path = root / "training-regression-report.json"
    regression_report = json.loads(regression_path.read_text(encoding="utf-8")) if regression_path.is_file() else None
    quality_path = root / "model-quality-intelligence.json"
    quality_report = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.is_file() else None
    metrics = [event for event in events if event.get("event") == "evaluation"]
    return {
        "dashboard": "nova-local-run-dashboard-v2",
        "run_directory": str(root),
        "event_count": len(events),
        "events": events,
        "evaluation_history": metrics,
        "artifacts": artifacts,
        "lineage_records": lineage,
        "model_comparison": comparison,
        "tokenizer_comparison": tokenizer_comparison,
        "cross_tokenizer_comparison": cross_comparison,
        "training_regression": regression_report,
        "model_quality_intelligence": quality_report,
        "status": "telemetry_found" if events else "no_telemetry_found",
        "limitations": [
            "The report contains recorded data only; missing events do not prove a stage did not run.",
            "Hashes verify artifact identity, not model quality, factuality, or safety.",
            "Validation loss ranks only matching configurations and is not production approval.",
            "Resource metrics are best-effort and platform-dependent.",
        ],
    }

def render(report: dict) -> str:
    rows = []
    for item in report["evaluation_history"]:
        rows.append("<tr>" + "".join(
            f"<td>{html.escape(str(item.get(key, '')))}</td>"
            for key in ("timestamp_unix", "stage", "step", "train_loss", "validation_loss")
        ) + "</tr>")
    if not rows:
        rows.append('<tr><td colspan="5">No evaluation events recorded yet.</td></tr>')
    artifact_rows = []
    for name, entries in report["artifacts"].items():
        if not entries:
            artifact_rows.append(f"<li><strong>{html.escape(name)}</strong>: not found</li>")
        for entry in entries:
            artifact_rows.append(
                f"<li><strong>{html.escape(name)}</strong> — {html.escape(entry['path'])}; "
                f"{entry['size_bytes']} bytes; <code>{html.escape(entry['sha256'])}</code></li>")
    lineage_rows = []
    for item in report["lineage_records"]:
        lineage_rows.append(
            "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                item.get("stage"), item.get("model_version"), item.get("tokenizer_type"),
                item.get("best_validation_loss"), item.get("release_status"))) + "</tr>")
    if not lineage_rows:
        lineage_rows.append('<tr><td colspan="5">No model manifests indexed yet.</td></tr>')
    groups = []
    comparison = report["model_comparison"] or {}
    for group in comparison.get("groups", []):
        entries = group.get("ranking_by_validation_loss", [])
        groups.append("<li><strong>" + html.escape(str(group.get("compatibility_group"))) +
                      "</strong>: " + html.escape(", ".join(
                          f"{entry.get('run_dir')} (loss {entry.get('best_validation_loss')})"
                          for entry in entries)) + "</li>")
    if not groups:
        groups.append("<li>No comparable model versions recorded yet.</li>")
    tokenizer_rows = []
    tokenizer_comparison = report.get("tokenizer_comparison") or {}
    for key, label in (("word_tokenizer", "Word tokenizer"), ("byte_bpe_tokenizer", "Byte-level BPE")):
        item = tokenizer_comparison.get(key)
        if not item:
            continue
        validation = item.get("validation", {})
        tokenizer_rows.append(
            "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                label, item.get("vocab_size"), validation.get("token_count_per_pass"),
                validation.get("tokens_per_second_median"), validation.get("unknown_rate"),
                item.get("fit_seconds"))) + "</tr>")
    if not tokenizer_rows:
        tokenizer_rows.append('<tr><td colspan="6">No tokenizer benchmark recorded yet.</td></tr>')
    quality = report.get("model_quality_intelligence") or {}
    quality_rows = []
    for group in quality.get("comparable_test_groups", []):
        for item in group.get("history", []):
            metrics = item.get("metrics", {})
            quality_rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                item.get("path"), metrics.get("nonempty_rate"), metrics.get("exact_match_rate"),
                metrics.get("keyword_hit_rate"), ", ".join(item.get("warnings", [])) or "none")) + "</tr>")
    if not quality_rows:
        quality_rows.append('<tr><td colspan="5">No comparable evaluation history recorded.</td></tr>')
    regression = report.get("training_regression") or {}
    warning_rows = []
    for warning in regression.get("warnings", []):
        warning_rows.append("<li><strong>" + html.escape(str(warning.get("code"))) +
                            "</strong>: " + html.escape(str(warning.get("message"))) + "</li>")
    if not warning_rows:
        warning_rows.append("<li>No recorded regression warnings.</li>")
    cross_rows = []
    cross_comparison = report.get("cross_tokenizer_comparison") or {}
    for item in cross_comparison.get("ranking_by_approx_validation_bits_per_byte", []):
        performance = item
        cross_rows.append(
            "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                item.get("tokenizer_type"), item.get("approx_validation_bits_per_byte"),
                item.get("training_tokens_per_second"), item.get("steps_per_second"),
                item.get("peak_cuda_memory_allocated_bytes"), item.get("checkpoint_sha256"))) + "</tr>")
    if not cross_rows:
        cross_rows.append('<tr><td colspan="6">No matched cross-tokenizer training comparison recorded yet.</td></tr>')
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NOVA Research Dashboard</title>
<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 16px;color:#172033}
table{border-collapse:collapse;width:100%;overflow-wrap:anywhere}td,th{border:1px solid #ccd2dc;padding:8px;text-align:left}
code{font-size:12px;overflow-wrap:anywhere}li{margin:12px 0}.muted{color:#596579}</style>
<h1>NOVA Research Dashboard</h1>
<p class="muted">Offline report · recorded telemetry and lineage only · not production approval</p>
<h2>Run summary</h2><p>Status: """ + html.escape(report["status"]) + """</p>
<p>Recorded events: """ + str(report["event_count"]) + """</p>
<h2>Evaluation history</h2><table><thead><tr><th>Unix time</th><th>Stage</th><th>Step</th><th>Train loss</th><th>Validation loss</th></tr></thead>
<tbody>""" + "".join(rows) + """</tbody></table>
<h2>Training regression monitor</h2><p>Status: """ + html.escape(str(regression.get("status", "not_run"))) + """</p>
<p>Evaluations analysed: """ + html.escape(str(regression.get("evaluation_count", 0))) + """</p><ul>""" + "".join(warning_rows) + """</ul>
<h2>Model quality intelligence</h2><p>Status: """ + html.escape(str(quality.get("status", "not_run"))) + """ · reports: """ + html.escape(str(quality.get("evaluation_report_count", 0))) + """</p><table><thead><tr><th>Evaluation report</th><th>Non-empty rate</th><th>Exact-match rate</th><th>Keyword-hit rate</th><th>Regression signals</th></tr></thead><tbody>""" + "".join(quality_rows) + """</tbody></table>
<h2>Model lineage</h2><table><thead><tr><th>Stage</th><th>Version</th><th>Tokenizer</th><th>Validation loss</th><th>Release status</th></tr></thead>
<tbody>""" + "".join(lineage_rows) + """</tbody></table>
<h2>Comparable version groups</h2><ul>""" + "".join(groups) + """</ul>
<h2>Tokenizer benchmark (held-out split)</h2><table><thead><tr><th>Tokenizer</th><th>Vocabulary</th><th>Validation tokens</th><th>Tokens/sec</th><th>Unknown rate</th><th>Fit seconds</th></tr></thead>
<tbody>""" + "".join(tokenizer_rows) + """</tbody></table>
<h2>Matched cross-tokenizer training runs</h2><table><thead><tr><th>Tokenizer</th><th>Approx. validation bits/byte</th><th>Training tokens/sec</th><th>Steps/sec</th><th>Peak CUDA allocated bytes</th><th>Checkpoint SHA-256</th></tr></thead>
<tbody>""" + "".join(cross_rows) + """</tbody></table>
<h2>Artifacts and SHA-256</h2><ul>""" + "".join(artifact_rows) + """</ul>
<h2>Limitations</h2><ul>""" + "".join(f"<li>{html.escape(x)}</li>" for x in report["limitations"]) + """</ul>
</html>"""

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = build(args.run_dir)
    output = args.output or args.run_dir / "dashboard.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(report), encoding="utf-8")
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "event_count": report["event_count"],
                      "lineage_records": len(report["lineage_records"]),
                      "html": str(output), "json": str(output.with_suffix(".json"))}, indent=2))

if __name__ == "__main__":
    main()
