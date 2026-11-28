"""Build a local, offline HTML/JSON dashboard from NOVA run telemetry."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
from runtime_telemetry import sha256

def build(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    events_path = run_dir / "events.jsonl"
    events = []
    if events_path.is_file():
        for line_no, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{events_path}:{line_no}: invalid JSON event: {error}")
    checkpoints = {}
    for name in ("best.pt", "last.pt", "tokenizer.json"):
        path = run_dir / name
        checkpoints[name] = {
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": sha256(path) if path.is_file() else None,
        }
    metrics = [e for e in events if e.get("event") == "evaluation"]
    return {
        "dashboard": "nova-local-run-dashboard-v1",
        "run_directory": str(run_dir.resolve()),
        "event_count": len(events),
        "events": events,
        "evaluation_history": metrics,
        "artifacts": checkpoints,
        "status": "telemetry_found" if events else "no_telemetry_found",
        "limitations": [
            "This report reflects recorded events only; missing events do not prove a stage did not run.",
            "Artifact hashes verify file identity, not model quality or safety.",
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
    artifacts = "".join(
        f"<li><strong>{html.escape(name)}</strong>: "
        f"{'present' if item['exists'] else 'missing'}; "
        f"{html.escape(str(item['size_bytes']))} bytes; "
        f"<code>{html.escape(str(item['sha256'] or 'not available'))}</code></li>"
        for name, item in report["artifacts"].items()
    )
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NOVA Research Run</title>
<style>body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 16px;color:#172033}
table{border-collapse:collapse;width:100%;overflow-wrap:anywhere}td,th{border:1px solid #ccd2dc;padding:8px;text-align:left}
code{font-size:12px;overflow-wrap:anywhere}li{margin:12px 0}.muted{color:#596579}</style>
<h1>NOVA Research Run Dashboard</h1>
<p class="muted">Offline report · recorded telemetry only · not a production approval</p>
<h2>Run summary</h2><p>Status: """ + html.escape(report["status"]) + """</p>
<p>Recorded events: """ + str(report["event_count"]) + """</p>
<h2>Evaluation history</h2><table><thead><tr><th>Unix time</th><th>Stage</th><th>Step</th><th>Train loss</th><th>Validation loss</th></tr></thead>
<tbody>""" + "".join(rows) + """</tbody></table>
<h2>Artifacts and SHA-256</h2><ul>""" + artifacts + """</ul>
<h2>Limitations</h2><ul>""" + "".join(f"<li>{html.escape(x)}</li>" for x in report["limitations"]) + """</ul>
</html>"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = build(args.run_dir)
    output = args.output or args.run_dir / "dashboard.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(report), encoding="utf-8")
    (output.with_suffix(".json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "event_count": report["event_count"],
                      "html": str(output), "json": str(output.with_suffix(".json"))}, indent=2))

if __name__ == "__main__":
    main()
