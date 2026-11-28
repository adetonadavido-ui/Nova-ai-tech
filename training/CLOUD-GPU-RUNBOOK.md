# NOVA-Scratch cloud GPU runbook

This runbook prepares a controlled cloud training session. It does not select a
provider, create an account, start a machine, or authorise spending.

## Before creating a GPU instance

- Confirm an adult account owner can review provider terms and billing.
- Compare GPU memory, hourly price, storage, region, and data deletion controls.
- Set a maximum budget and a shutdown deadline before launch.
- Prefer a temporary private instance with encrypted storage and restricted
  access. Do not upload private data or secrets.
- Verify that the chosen GPU supports the installed PyTorch CUDA build and has
  enough memory for the selected model, context, and batch size.
- Do not use a free CPU web host or a mobile phone as a substitute for CUDA
  training.

## Prepare the environment

Use a clean Linux environment. Install the exact compatible CUDA-enabled
PyTorch build first, then install the repository requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install a CUDA-enabled PyTorch build matching the provider's driver.
pip install -r training/requirements-scratch.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

Do not continue unless the final command reports CUDA availability and the
expected GPU.

## Stage the approved corpus

Transfer only the reviewed corpus and its completed manifest over a private,
access-controlled channel. Verify file checksums after transfer. Do not place
API keys or credentials in the manifest, command line, or Git repository.

## Start a controlled research run

```bash
python training/pretrain_from_scratch.py \
  --corpus training/corpus \
  --manifest training/corpus/corpus_manifest.json \
  --output training/runs/nova-scratch-v0.0.2 \
  --steps 2000
```

The first run writes the tokenizer, train/validation token files, checkpoints,
training manifest, and provenance. Keep the output directory intact for resume.

To resume after an interruption, use the same corpus, model arguments, and
output directory, and set a larger total target step count:

```bash
python training/pretrain_from_scratch.py \
  --corpus training/corpus \
  --manifest training/corpus/corpus_manifest.json \
  --output training/runs/nova-scratch-v0.0.2 \
  --steps 4000 \
  --resume training/runs/nova-scratch-v0.0.2/last.pt
```

The trainer checks that the corpus fingerprint and model configuration match.
A resume target must be greater than the checkpoint's current step.

## Finish safely

1. Wait for the process to finish and verify that best.pt, last.pt,
   tokenizer.json, training_manifest.json, and corpus_provenance.json exist.
2. Copy outputs to approved durable storage and verify their hashes.
3. Stop and delete the GPU instance and temporary volumes when finished.
4. Review losses and run the independent evaluation gates before any deployment.
5. Keep the checkpoint private until data rights, safety, and release review pass.

Training outputs may be large. Do not commit model weights or raw datasets to
GitHub unless the repository owner has explicitly approved storage, licensing,
and access controls.
