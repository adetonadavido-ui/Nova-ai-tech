# NOVA independent model research programme

NOVA aims to own its model architecture, tokenizer, training-data governance,
training recipes, checkpoints, evaluations and release decisions. The first
from-scratch runner is a **small research model**, not a claim that NOVA already
has a competitive foundation model.

## Three independent tracks

1. **NOVA-Scratch:** a decoder-only Transformer initialised randomly, with a
   tokenizer trained on an approved corpus. This is the independent-model track.
2. **NOVA-Adapt:** optional LoRA/QLoRA experiments on a licensed open-weight
   base model. This is useful for prototypes, but the base weights remain
   third-party weights.
3. **NOVA-Core:** NOVA-owned orchestration, retrieval, tools, memory policy,
   evaluation, claim verification and product APIs.

## Corpus governance

- Start with material NovaTech created or has clear permission/licensing to use.
- Record source, exact licence/ownership basis and consent in
  `corpus_manifest.json`.
- Do not ingest private conversations, personal records, copyrighted books,
  scraped websites, credentials or confidential documents by default.
- Keep a held-out validation set and document exclusions.
- The example manifest is a template only; it grants no rights to any data.

## Run the first scratch experiment

Prepare `training/corpus/texts/` with approved `.txt` or `.md` files, then
copy `corpus_manifest.example.json` to `corpus_manifest.json` and fill it
accurately. In a compatible Linux CUDA environment, run:

```bash
pip install -r training/requirements-scratch.txt
python training/pretrain_from_scratch.py \
  --corpus training/corpus \
  --manifest training/corpus/corpus_manifest.json \
  --output training/runs/nova-scratch-v0
```

Defaults create a small 6-layer, 384-wide research model with a 512-token
context. These are starting-experiment settings, not production scale. The
runner trains a BPE tokenizer, initialises neural weights randomly, tracks
validation loss, and saves best/last checkpoints plus provenance.

## Compute reality

No AI PC is required. A compatible cloud GPU can run training, but GPU time,
storage and data transfer may cost money and may require an adult-owned account.
This repository does not provision a GPU automatically. A free CPU web service
or a Samsung phone cannot realistically train a useful multi-billion-parameter
model. Do not start paid compute without an approved budget and shutdown plan.

## Release gates

A checkpoint is not a product release. Before deployment, add independent
held-out factuality, reasoning, instruction-following and safety evaluations;
memorisation/privacy checks; human review; reproducible training configuration;
source provenance and checkpoint hashes; a model card; and a rollback plan.
Never label a checkpoint production-ready solely because training completed.
