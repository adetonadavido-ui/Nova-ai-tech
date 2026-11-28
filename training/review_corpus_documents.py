"""Create/apply explicit human-review decisions for NOVA's 75 synthetic corpus documents.

No document is approved by this script automatically. A reviewer must inspect each
document and submit a decision packet containing evidence and completed checks.
"""
from __future__ import annotations
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "corpus"
MANIFEST = ROOT / "corpus_manifest.json"
CHECKS = ("factual_accuracy", "clarity", "nonduplication", "safety", "rights_and_provenance", "training_quality")
DECISIONS = {"approve", "reject", "revise"}

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build_template(manifest: dict) -> dict:
    reviews = []
    for item in manifest.get("documents", []):
        if item.get("data_type") != "synthetic_instruction_dialogue":
            continue
        path = (ROOT / item["path"]).resolve()
        if ROOT.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"Missing or unsafe corpus path: {item['path']}")
        reviews.append({
            "path": item["path"],
            "sha256": digest(path),
            "decision": "",
            "reviewer": "",
            "reviewed_at": "",
            "checks": {key: False for key in CHECKS},
            "notes": "",
        })
    return {
        "schema_version": "1.0",
        "instructions": "Inspect each exact file and hash before deciding. Set decision to approve/reject/revise. Approve only when every check is true. Add a concise evidence note. Do not claim review of a file you did not inspect.",
        "reviews": reviews,
    }

def apply_reviews(manifest: dict, packet: dict) -> dict:
    entries = {item["path"]: item for item in manifest.get("documents", [])}
    seen = set()
    for review in packet.get("reviews", []):
        rel = review.get("path", "")
        if rel in seen:
            raise ValueError(f"Duplicate review entry: {rel}")
        seen.add(rel)
        item = entries.get(rel)
        if item is None or item.get("data_type") != "synthetic_instruction_dialogue":
            raise ValueError(f"Not a registered synthetic dialogue document: {rel}")
        path = (ROOT / rel).resolve()
        if ROOT.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"Missing or unsafe corpus path: {rel}")
        if digest(path) != review.get("sha256"):
            raise ValueError(f"Document changed since review packet was generated: {rel}")
        decision = review.get("decision")
        if decision not in DECISIONS:
            raise ValueError(f"Invalid decision for {rel}; choose approve, reject, or revise")
        reviewer = str(review.get("reviewer", "")).strip()
        notes = str(review.get("notes", "")).strip()
        if not reviewer or not notes:
            raise ValueError(f"Reviewer and evidence notes are required: {rel}")
        timestamp = str(review.get("reviewed_at", ""))
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError(f"reviewed_at must include a timezone: {rel}")
        checks = review.get("checks", {})
        if any(not isinstance(checks.get(key), bool) for key in CHECKS):
            raise ValueError(f"Every review check must be explicitly true/false: {rel}")
        if decision == "approve" and not all(checks[key] for key in CHECKS):
            raise ValueError(f"Cannot approve with a failed or incomplete checklist: {rel}")
        item["reviewer"] = reviewer
        item["reviewed_at"] = timestamp
        item["review_checks"] = {key: checks[key] for key in CHECKS}
        item["review_notes"] = notes
        item["human_reviewed"] = True
        item["review_status"] = {
            "approve": "independently_human_reviewed",
            "reject": "human_review_rejected",
            "revise": "human_review_revision_required",
        }[decision]
    return manifest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, help="Write a fresh review packet without approving anything")
    parser.add_argument("--decisions", type=Path, help="Apply a completed reviewer packet to the manifest")
    args = parser.parse_args()
    if bool(args.template) == bool(args.decisions):
        parser.error("Supply exactly one of --template or --decisions")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.template:
        output = build_template(manifest)
        args.template.parent.mkdir(parents=True, exist_ok=True)
        args.template.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Created review packet for {len(output['reviews'])} synthetic documents; none approved.")
        return
    packet = json.loads(args.decisions.read_text(encoding="utf-8"))
    updated = apply_reviews(manifest, packet)
    MANIFEST.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {}
    for item in updated["documents"]:
        counts[item["review_status"]] = counts.get(item["review_status"], 0) + 1
    print(json.dumps({"review_status_counts": counts, "reviewed_entries_in_packet": len(packet.get("reviews", []))}, indent=2))

if __name__ == "__main__":
    main()
