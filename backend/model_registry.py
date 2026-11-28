"""Curated open-weight model catalogue for NOVA.

Metadata is descriptive only: adding a model here does not download weights,
provision compute, or enable an inference endpoint.
"""

OPEN_WEIGHT_MODELS = [
    {
        "id": "Qwen/Qwen3-0.6B",
        "name": "Qwen3-0.6B",
        "publisher": "Qwen",
        "license": "Apache-2.0",
        "parameters": "0.6B",
        "modalities": ["text"],
        "context_window": 32768,
        "role": "primary",
        "status": "download-required",
        "recommended_for": "Smallest practical NOVA local-development candidate for CPU experiments and later adapter fine-tuning.",
        "serving_engines": ["Ollama", "llama.cpp", "Transformers"],
        "model_card_url": "https://huggingface.co/Qwen/Qwen3-0.6B",
        "notes": "Pretrained and instruction/post-trained by Qwen, not by NovaTech. The standard weights are about 1.5 GB; actual RAM needs are higher. Not suitable for the current free Render service or a typical entry-level Android phone as a host.",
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
        "recommended_for": "Higher-capability local development on a computer with sufficient RAM.",
        "serving_engines": ["Ollama"],
        "model_card_url": "https://ollama.com/library/qwen3:4b",
        "notes": "NOVA's Modelfile creates a configured variant. The underlying weights remain Qwen3 weights and are not trained from scratch by NovaTech.",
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
        "recommended_for": "A larger instruction-tuned model for later experiments when suitable compute is available.",
        "serving_engines": ["vLLM", "SGLang", "Transformers", "llama.cpp"],
        "model_card_url": "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
        "notes": "Requires substantially more memory and compute than the 0.6B option.",
    },
    {
        "id": "nova-scratch",
        "name": "NOVA-Scratch (independent research model)",
        "publisher": "NovaTech",
        "license": "NOVA project output; verify training-corpus rights before release",
        "parameters": "config-dependent",
        "modalities": ["text"],
        "context_window": 512,
        "role": "independent-research",
        "status": "research-only",
        "recommended_for": "Independent NOVA-owned model research, kept separate from the pretrained Qwen runtime.",
        "serving_engines": ["NOVA scratch inference server"],
        "model_card_url": "",
        "notes": "NOVA-Scratch is an experimental randomly initialized model. It is not the Qwen model and is not approved as the production assistant.",
    },
]


def list_open_models() -> list[dict]:
    """Return safe, public model metadata without credentials or runtime secrets."""
    return [
        dict(item, serving_engines=list(item["serving_engines"]), modalities=list(item["modalities"]))
        for item in OPEN_WEIGHT_MODELS
    ]


def get_open_model(model_id: str) -> dict | None:
    for item in OPEN_WEIGHT_MODELS:
        if item["id"] == model_id:
            return dict(item)
    return None


def default_open_model() -> str:
    """Return the smallest primary candidate; this does not activate inference."""
    primary = next((item for item in OPEN_WEIGHT_MODELS if item.get("role") == "primary"), None)
    return primary["id"] if primary else OPEN_WEIGHT_MODELS[0]["id"]
