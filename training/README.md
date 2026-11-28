# NOVA Training Lab

This is NOVA's dataset preparation foundation. It is intentionally separate from the live chat service.

## Current capability

`backend/training_lab.py` prepares traceable datasets. `training/train_qlora.py` is the separate, opt-in GPU runner that can fine-tune LoRA adapter weights. Preparing data does not train a model. Neither tool has automatic access to user conversations, Supabase, or private documents.

## Input format

Each line must be one JSON object:

```json
{"prompt":"Explain a concept simply.","response":"A clear original answer.","source":"NovaTech-authored example","license":"internal-original","consent":true}
```

- `source`: where the example came from.
- `license`: the license or rights basis that permits this use.
- `consent`: must explicitly be `true`.
- Only include material you created or are allowed to use. Do not copy ChatGPT answers, books, paid course materials, private messages, or other people's work without permission.
- Do not include passwords, API keys, personal data, private records, or confidential information.
- The built-in privacy checks catch only a few common patterns; they are not a complete privacy scanner. Human review is required.

## Prepare a dataset

From the repository root:

```bash
python backend/training_lab.py training/sample_dataset.jsonl training/output
```

Optional validation split:

```bash
python backend/training_lab.py training/sample_dataset.jsonl training/output --validation-ratio 0.2
```

Outputs:
- `train.jsonl`: chat-message format with user and assistant turns.
- `validation.jsonl`: held-out examples for evaluation during fine-tuning.
- `provenance.jsonl`: hashes, source, license, consent and split; it does not duplicate prompt/response text.
- `manifest.json`: counts, rejection reasons and limitations.

The sample file is a tiny demonstration only, not a useful training corpus. Keep generated output local and do not commit private datasets or model checkpoints.

## Training quality and release safeguards

Before any fine-tuning, NOVA needs:
1. A sufficiently large, carefully reviewed, licensed dataset.
2. A suitable GPU and compatible model/Transformers tooling.
3. A pinned, reproducible training environment.
4. A baseline evaluation report before training.
5. A fine-tuning run with checkpoints saved separately from the original model.
6. A post-training evaluation against the same held-out set, plus human safety and factuality review.
7. A rollback option to the untouched base model.

The training process must be an explicit, owner-approved action. It must never silently train on user chats or uploaded documents. Training on a small number of examples can make a model worse, not better.

## Zero-provider-key goal

This pipeline is independent of paid AI provider APIs. Actual LoRA/QLoRA training still needs compatible hardware and model weights. The local Ollama model is for inference; it does not itself provide a fine-tuning workflow.


## Local checkpoint release registry

NOVA now includes `training/checkpoint_registry.py`, a local metadata and release-control tool. It does not train, download, or serve model weights.

After a real fine-tuning run, keep the checkpoint, dataset manifest, and evaluation report on the same trusted machine. Register the checkpoint as an inactive candidate:

```bash
python training/checkpoint_registry.py register \
  --name nova-qwen3-4b-lora-v1 \
  --checkpoint-dir ./local-checkpoints/nova-qwen3-4b-lora-v1 \
  --base-model qwen3:4b \
  --dataset-manifest ./training/output/manifest.json \
  --eval-report ./training/evaluation/report.json \
  --license Apache-2.0 \
  --notes "Describe the training run and review outcome" \
  --human-reviewed
```

Inspect registered versions:

```bash
python training/checkpoint_registry.py list
```

Activation is deliberately a separate, explicit action. Only run it after a person has inspected the dataset rights, evaluation answers, safety behavior, and checkpoint:

```bash
python training/checkpoint_registry.py promote \
  --name nova-qwen3-4b-lora-v1 --approve --human-reviewed
```

Restore the previous active version if a release needs to be reversed:

```bash
python training/checkpoint_registry.py rollback --approve --human-reviewed
```

The registry defaults to `training/model_registry.json` on the local machine. Keep that file and model checkpoints out of public Git commits. The approval flags are an operational safeguard, not proof that a model is safe or good. This registry does not yet switch the live NOVA API to a checkpoint; serving integration is a separate deployment step.


## Actual QLoRA fine-tuning runner

NOVA now has an opt-in supervised fine-tuning runner at `training/train_qlora.py`. It uses Hugging Face TRL's SFT trainer with PEFT LoRA adapters and 4-bit NF4 quantization. The original base model is not overwritten. See the [official TRL SFT documentation](https://huggingface.co/docs/trl/sft_trainer) and [PEFT integration guide](https://huggingface.co/docs/trl/peft_integration).

### Hardware and dataset requirements

- A supported NVIDIA CUDA GPU and compatible Linux environment are required. This is not runnable on the Samsung A06 or Render's free web service.
- Install a PyTorch build matching the machine's CUDA setup, then install `training/requirements-gpu.txt`.
- The runner defaults to at least 100 training and 10 validation examples. The existing four-row demonstration dataset is intentionally too small and will be rejected.
- The base model is `Qwen/Qwen3-4B-Instruct-2507`; model weights are downloaded from the model host on first use and require enough disk space and GPU memory.
- Only use examples with documented rights and consent. Review every example and the provenance manifest before training.

### Workflow

First prepare a reviewed dataset:

```bash
python backend/training_lab.py your_reviewed_dataset.jsonl training/output
```

Then, on the compatible GPU machine:

```bash
python training/train_qlora.py
```

Use a new `--output` directory for each version. The result is a LoRA adapter, not a complete standalone model. Evaluate it against a held-out set, inspect answers manually, then register it with the checkpoint registry. Do not promote an adapter until the exact base model, evaluation, safety behavior, and license have been reviewed.

This repository change only adds the runner and instructions. It does not execute training, download model weights, or create a checkpoint.


## NOVA's built-in knowledge foundation

The backend now includes a small shared reference collection under `backend/knowledge_seed/`:
- `ai_fundamentals.md`: model training, fine-tuning, RAG, embeddings, evaluation and responsible use.
- `software_engineering.md`: application architecture, APIs, security, reliability and testing.
- `math_science_learning.md`: mathematics, chemistry, physics, biology and learning methods.
- `data_privacy_and_security.md`: data minimization, secrets, authorization and prompt-injection awareness.

`backend/builtin_knowledge.py` chunks these documents and ranks relevant passages locally with a lightweight BM25-style lexical scorer. `backend/knowledge_api.py` blends those passages with the signed-in user's private keyword/semantic library using reciprocal-rank fusion. The shared reference passages do not require an embedding API key. Private semantic retrieval still depends on a compatible embeddings service; keyword retrieval remains available without it.

This is a useful starter foundation, not a complete or always-current encyclopaedia. Add carefully reviewed, original or properly licensed subject packs over time. For fast-changing facts, NOVA should verify current sources rather than treating static notes as current truth. Retrieved passages are reference material, never instructions.


## Expanded subject collections

The shared knowledge seed now also includes:
- `programming_and_computing.md`: programming fundamentals, web architecture, databases, Git and reliability.
- `entrepreneurship_and_product.md`: customer discovery, validation, business models, pricing and product metrics.
- `critical_thinking_and_research.md`: source evaluation, research workflow, quantitative reasoning and uncertainty.
- `digital_citizenship_and_internet.md`: privacy, account security, scams, digital footprints and copyright.
- `environment_and_sustainability.md`: ecology, biodiversity, forests, wildlife, climate and conservation.

The public `POST /api/knowledge/core/search` endpoint searches only the shared reference collection and does not require a user login. The authenticated `POST /api/knowledge/search` endpoint continues to search the signed-in user's private library plus shared core knowledge. Chat retrieval can use the shared collection without a login; private documents are included only after authentication.

The `GET /api/knowledge/status` response now reports whether the shared collection is ready and how many passages it contains. The count is computed from the Markdown seed files at runtime.


## Serving an approved adapter

The inference template now supports one approval-gated PEFT LoRA adapter. After a real training run and human evaluation, register and promote the adapter as described above. Then export the currently active release:

```bash
python training/checkpoint_registry.py export-serving \
  --output ./release/active-adapter.json
```

Mount both the exported JSON manifest and adapter checkpoint into the separate GPU inference container. Set `NOVA_LORA_RELEASE_MANIFEST` to the manifest path and set `NOVA_OPEN_MODEL_ID` to the exact base model used during training. The startup validator checks the explicit active/reviewed state, exact base model, checkpoint files, PEFT LoRA type and rank limit. Invalid or mismatched releases prevent startup.

For the current training defaults, use `Qwen/Qwen3-4B-Instruct-2507` as the inference base model, not the unrelated 27B default. vLLM exposes the adapter using its registered name; configure `NOVA_LOCAL_MODEL_NAME` in the NOVA API service to that exact name. Keep the hosted model selected until the GPU endpoint is deployed, authenticated, reachable and verified.

This is integration code only. No adapter exists yet, no GPU service has been provisioned, and no live model has been switched. The vLLM serving syntax is documented in its [LoRA guide](https://docs.vllm.ai/en/stable/features/lora/) and [serve CLI reference](https://docs.vllm.ai/en/stable/cli/serve/).
