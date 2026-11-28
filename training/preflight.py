"""Check NOVA pipeline prerequisites without training or changing model files."""
from __future__ import annotations
import argparse
import importlib.util
import json
import platform
from pathlib import Path
import sys

def inspect(corpus: Path, manifest: Path, output: Path, needs_torch: bool) -> dict:
    checks = []
    def add(name, ok, detail):
        checks.append({"name": name, "status": "pass" if ok else "fail", "detail": detail})
    add("python_version", sys.version_info >= (3, 10), platform.python_version())
    add("corpus_directory", corpus.is_dir(), str(corpus))
    add("manifest_file", manifest.is_file(), str(manifest))
    nearest = output.parent
    while not nearest.exists() and nearest != nearest.parent:
        nearest = nearest.parent
    add("output_parent", nearest.is_dir(), f"nearest existing directory: {nearest}")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        documents = data.get("documents", [])
        add("manifest_documents", isinstance(documents, list) and len(documents) >= 2,
            f"{len(documents) if isinstance(documents, list) else 'invalid'} entries")
        root = corpus.resolve()
        missing = []
        unsafe = []
        for item in documents if isinstance(documents, list) else []:
            if not isinstance(item, dict):
                unsafe.append("non-object manifest entry")
                continue
            path = (root / str(item.get("path", ""))).resolve()
            if root not in path.parents or path.suffix.lower() not in {".md", ".txt"}:
                unsafe.append(str(item.get("path", "")))
            elif not path.is_file():
                missing.append(str(item.get("path", "")))
        add("manifest_paths", not missing and not unsafe,
            {"missing": missing, "unsafe": unsafe})
    except Exception as error:
        add("manifest_parse", False, f"{type(error).__name__}: {error}")
    add("numpy_available", (not needs_torch) or importlib.util.find_spec("numpy") is not None,
        "required for training stages" if needs_torch else "not required for audit/comparison-only run")
    if needs_torch:
        add("pytorch_available", importlib.util.find_spec("torch") is not None,
            "required for scratch pretraining and instruction fine-tuning")
    else:
        add("pytorch_available", True, "not required for audit/comparison-only run")
    return {
        "preflight": "nova-pipeline-preflight-v1",
        "status": "pass" if all(row["status"] == "pass" for row in checks) else "blocked",
        "python": platform.python_version(),
        "checks": checks,
        "note": "Preflight checks prerequisites only. It does not execute corpus auditing, training, or evaluation.",
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("training/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("training/corpus/corpus_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("training/runs/preflight-report.json"))
    parser.add_argument("--needs-torch", action="store_true")
    args = parser.parse_args()
    report = inspect(args.corpus, args.manifest, args.output, args.needs_torch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "pass":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
