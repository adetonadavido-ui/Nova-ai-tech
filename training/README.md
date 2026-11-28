# NOVA Training Lab

This is NOVA's dataset preparation foundation. It is intentionally separate from the live chat service.

## Current capability

`backend/training_lab.py` validates JSONL instruction examples, requires source/license/consent metadata, performs basic accidental-secret screening, removes exact duplicate pairs, creates deterministic train/validation splits, and writes a provenance audit file.

It does **not** fine-tune a model or change any model weights. It has no automatic access to user conversations, Supabase, or private documents.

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

## Planned next stage: supervised fine-tuning (LoRA/QLoRA)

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
