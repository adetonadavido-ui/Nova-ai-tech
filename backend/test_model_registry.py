from model_registry import default_open_model, get_open_model, list_open_models


def test_qwen3_06b_is_the_default_open_weight_candidate():
    model = get_open_model("Qwen/Qwen3-0.6B")
    assert model is not None
    assert default_open_model() == "Qwen/Qwen3-0.6B"
    assert model["license"] == "Apache-2.0"
    assert model["parameters"] == "0.6B"
    assert model["status"] == "download-required"


def test_open_model_catalogue_does_not_claim_download_or_activation():
    models = list_open_models()
    qwen = next(item for item in models if item["id"] == "Qwen/Qwen3-0.6B")
    assert "Ollama" in qwen["serving_engines"]
    assert "not suitable" in qwen["notes"].lower()
