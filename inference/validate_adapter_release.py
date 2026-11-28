"""Fail-closed validation for an approved NOVA LoRA serving manifest."""
import json
import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: validate_adapter_release.py MANIFEST EXPECTED_BASE_MODEL", file=sys.stderr)
        return 2
    manifest_path = Path(sys.argv[1]).expanduser().resolve()
    expected_base = sys.argv[2].strip()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print("Could not read a valid adapter release manifest.", file=sys.stderr)
        return 1

    if not isinstance(data, dict) or data.get("schema_version") != 1:
        print("Unsupported adapter release manifest.", file=sys.stderr)
        return 1
    if data.get("status") != "active" or data.get("human_reviewed") is not True:
        print("Adapter is not explicitly approved and human-reviewed.", file=sys.stderr)
        return 1
    if data.get("base_model") != expected_base:
        print("Adapter base model does not match NOVA_OPEN_MODEL_ID.", file=sys.stderr)
        return 1

    name = data.get("name", "")
    raw_path = data.get("adapter_path", "")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", name):
        print("Adapter name contains unsupported characters.", file=sys.stderr)
        return 1
    if not isinstance(raw_path, str) or not raw_path or "|" in raw_path or "\n" in raw_path:
        print("Adapter path is invalid.", file=sys.stderr)
        return 1
    adapter = Path(raw_path).expanduser().resolve()
    if not adapter.is_dir() or not (adapter / "adapter_config.json").is_file():
        print("Adapter directory or adapter_config.json is missing.", file=sys.stderr)
        return 1
    try:
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print("Adapter configuration is invalid.", file=sys.stderr)
        return 1
    if config.get("peft_type") != "LORA":
        print("Only PEFT LoRA adapters are supported by this loader.", file=sys.stderr)
        return 1
    adapter_base = config.get("base_model_name_or_path")
    if adapter_base and adapter_base != expected_base:
        print("Adapter config base model does not match the configured inference model.", file=sys.stderr)
        return 1
    rank = config.get("r", 16)
    if not isinstance(rank, int) or rank < 1 or rank > 16:
        print("Adapter rank exceeds the configured safe serving limit of 16.", file=sys.stderr)
        return 1
    print(f"{name}|{adapter}")


if __name__ == "__main__":
    raise SystemExit(main())
