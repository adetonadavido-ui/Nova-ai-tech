"""Curated open-weight model catalogue for NOVA.

Metadata is descriptive only: adding a model here does not download weights,
provision GPU capacity, or enable an inference endpoint.
"""

OPEN_WEIGHT_MODELS = [
    {
        "id": "nova-scratch",
        "name": "NOVA-Scratch (independent research model)",
        "publisher": "NovaTech",
        "license": "NOVA project output; verify training-corpus rights before release",
        "parameters": "config-dependent",
        "modalities": ["text"],
        "context_window": 512,
        "role": "independent-research",
        "status": "expanded-corpus-connected-to-core-no-checkpoint",
        "recommended_for": "Future NOVA-owned scratch pretraining experiments after corpus and GPU preparation.",
        "serving_engines": ["NOVA scratch inference server"],
        "model_card_url": "",
        "notes": "The original 17-document training corpus is connected to NOVA-Core retrieval. Architecture and training/serving code are in this repository. No NOVA-Scratch weights have been trained or activated yet.",
    },
    {
        "id": "Qwen/Qwen3.8-27B",
        "name": "Qwen3.8-27B",
        "publisher": "Qwen",
        "license": "Apache-2.0",
        "parameters": "27B",
        "modalities": ["text", "image", "video"],
        "context_window": 262144,
        "role": "primary",
        "status": "candidate",
        "recommended_for": "Higher-capability hosted GPU inference and later NOVA adaptation.",
        "serving_engines": ["vLLM", "SGLang", "Transformers"],
        "model_card_url": "https://huggingface.co/Qwen/Qwen3.8-27B",
        "notes": "Requires substantial GPU memory. Do not attempt to run on a low-memory phone or the current free Render web service.",
    },
    {
        "id": "qwen3:4b",
        "name": "Qwen3 4B (Ollama local)",
        "publisher": "Qwen",
        "license": "Apache-2.0",
        "parameters": "4B",
        "modalities": ["text"],
        "context_window": 4096,
        "role": "local-development",
        "status": "download-required",
        "recommended_for": "No-provider-key local development on a suitable computer through Ollama.",
        "serving_engines": ["Ollama"],
        "model_card_url": "https://ollama.com/library/qwen3:4b",
        "notes": "NOVA's Modelfile creates a configured variant named nova-local:4b. The weights remain Qwen3 weights and are not trained from scratch by NovaTech.",
    },
    {
        "id": "Qwen/Qwen3-4B-Instruct-2507",
        "name": "Qwen3-4B-Instruct-2507",
        "publisher": "Qwen",
        "license": "Apache-2.0",
        "parameters": "4B",
        "modalities": ["text"],
        "context_window": 262144,
        "role": "development",
        "status": "candidate",
        "recommended_for": "Lower-resource prototype inference and adapter experiments.",
        "serving_engines": ["vLLM", "SGLang", "Transformers", "llama.cpp"],
        "model_card_url": "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
        "notes": "Smaller than the primary candidate, but still needs suitable memory and compute for responsive inference.",
    },
]


def list_open_models() -> list[dict]:
    """Return safe, public model metadata without credentials or runtime secrets."""
    return [dict(item, serving_engines=list(item["serving_engines"]), modalities=list(item["modalities"])) for item in OPEN_WEIGHT_MODELS]


def get_open_model(model_id: str) -> dict | None:
    for item in OPEN_WEIGHT_MODELS:
        if item["id"] == model_id:
            return dict(item)
    return None


def default_open_model() -> str:
    """Keep the established primary open-weight candidate as the fallback."""
    primary = next((item for item in OPEN_WEIGHT_MODELS if item.get("role") == "primary"), None)
    return primary["id"] if primary else OPEN_WEIGHT_MODELS[0]["id"]
