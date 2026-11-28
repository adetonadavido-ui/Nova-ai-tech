# NOVA independent model research programme

NOVA is being developed as an independently owned AI stack. Its independent
model track starts from randomly initialised NOVA architecture and tokenizer
weights; optional third-party open-weight adapters are a separate prototype
track and must never be described as NOVA-owned base weights.

## Three tracks

1. **NOVA-Scratch:** NOVA's decoder-only Transformer, tokenizer, approved
   training corpus, training recipe, checkpoints, and evaluation.
2. **NOVA-Adapt:** optional LoRA/QLoRA experiments on licensed third-party
   open-weight models. These do not create NOVA-owned base weights.
3. **NOVA-Core:** NOVA-owned orchestration, retrieval, tools, memory policy,
   claim verification, evaluation, and product APIs.

## Current scratch trainer

The scratch runner now:
- starts neural model weights randomly;
- assigns complete documents to train or validation, rather than splitting one
  concatenated token stream;
- fits NOVA's own lightweight word-level tokenizer on training documents only;
- records source, licence, consent assertion, file hash, and split membership;
- writes separate train and validation token files;
- saves best/last checkpoints with optimizer, scaler, and RNG state;
- binds resume checkpoints to the same corpus fingerprint and model config.

This reduces one source of validation leakage and supports interrupted runs.
It does not detect paraphrases, source-family overlap, or every form of
contamination. Human review and a final held-out test set remain necessary.

## Corpus preparation

Read [the corpus preparation guide](corpus/README.md). Copy
`corpus_manifest.example.json` to `corpus_manifest.json`, then include only
documents with verified rights and explicit consent. No real approved corpus
is currently supplied in this repository. Do not use private chats, personal
records, credentials, copyrighted books, or scraped websites without a valid
rights basis and appropriate consent.

## Run a first research experiment

On a compatible environment, the trainer automatically selects CUDA, Apple MPS,
or CPU. For the first local CPU smoke run, use small settings such as
`--device cpu --context 64 --width 32 --layers 1 --heads 2 --batch-size 2`.
For larger runs, use a compatible GPU and increase the model dimensions gradually.

```bash
pip install -r training/requirements-scratch.txt
python training/pretrain_from_scratch.py \
  --corpus training/corpus \
  --manifest training/corpus/corpus_manifest.json \
  --output training/runs/nova-scratch-v0.0.2 \
  --steps 2000
```

To resume an interrupted run, preserve the run directory and use a larger total
target step count with `--resume training/runs/nova-scratch-v0.0.2/last.pt`.
The script rejects a resume if the corpus fingerprint or architecture differs.

The defaults (6 layers, width 384, context 512) are a small research starting
point, not production scale. The minimum token check is only a technical
precondition; it is not a sufficient training corpus for a useful assistant.

## NOVA Portable Compute

`training/compute_engine.py` detects CPU, CUDA, and Apple MPS devices and
selects an available device. It is NOVA-owned compute orchestration software,
not a physical GPU. It cannot create GPU silicon or add compute capacity beyond
the host hardware.

## Compute reality

No AI PC or cloud GPU is required for a small CPU research experiment. A compatible GPU is strongly recommended for larger runs.
GPU time, storage, and data transfer may cost money and may require an adult-
owned account. The repository does not provision GPU compute. A phone or free
CPU web service cannot train a useful multi-billion-parameter model. Do not
start paid compute without an approved budget and shutdown plan. See the
[cloud GPU runbook](CLOUD-GPU-RUNBOOK.md).

## Adaptation, evaluation, and release

The current scratch trainer is next-token pretraining only. It does not
instruction-tune NOVA, align it for safe assistant behaviour, or establish
factuality. A separate supervised fine-tuning stage, held-out evaluations,
privacy/memorisation checks, human review, model card, and rollback plan are
required. Track each gate in [the release checklist](RELEASE-CHECKLIST.md).

A training script in GitHub is not a trained model. No NOVA-Scratch checkpoint,
completed training run, or production activation is claimed until those events
have actually occurred and their outputs have been verified.
