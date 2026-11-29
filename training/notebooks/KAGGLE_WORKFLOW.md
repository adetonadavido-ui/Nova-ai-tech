# NOVA Kaggle training workflow

This folder packages the existing NOVA five-hour restartable research notebook for the Kaggle CLI. It does not claim that training has run or that a checkpoint exists.

## Target Kaggle notebook

- Handle: `olatunjimoji/notebook681d1de58f`
- Notebook: `NOVA_5H_Training.ipynb`
- GPU and internet are requested in `kernel-metadata.json`; actual accelerator assignment and quota are controlled by Kaggle.

## One-time CLI setup

Install the official Kaggle CLI in the GitHub Codespace or computer where this repository is checked out:

```bash
python -m pip install --upgrade kaggle
```

Authenticate using Kaggle's supported credential setup. Do not paste an API token into a notebook, commit it to Git, or send it in chat. If using a Kaggle API token file, keep it outside the repository and restrict its file permissions.

## Sync the current Kaggle notebook into this folder

Pull into a temporary folder first so the checked-in training notebook is not overwritten accidentally:

```bash
mkdir -p /tmp/nova-kaggle-current
kaggle kernels pull olatunjimoji/notebook681d1de58f -p /tmp/nova-kaggle-current -m
```

Review the pulled notebook and metadata before copying any intended changes into this repository.

## Push this repository's notebook to Kaggle

Run from the repository root after reviewing the notebook changes:

```bash
kaggle kernels push -p training/notebooks --timeout 18000 --accelerator NvidiaTeslaT4
```

Kaggle decides whether the requested accelerator is available and enforces its own runtime and quota limits. The notebook itself also stops its research run at five hours. A CLI push starts a Kaggle run; it does not guarantee five hours of uninterrupted GPU access.

## Monitor a run

```bash
kaggle kernels status olatunjimoji/notebook681d1de58f
kaggle kernels logs olatunjimoji/notebook681d1de58f
```

## Retrieve run outputs

```bash
mkdir -p ./nova-kaggle-output
kaggle kernels output olatunjimoji/notebook681d1de58f -p ./nova-kaggle-output
```

Inspect the downloaded files and verify checkpoint hashes and the training manifest before treating a run as resumable. Keep large checkpoint files and private datasets out of Git history; store them in private durable storage. Kaggle working storage is not a substitute for an independently backed-up checkpoint.

## Important training gate

The current corpus manifest marks its documents as pending independent human review. The training notebook deliberately checks `training/corpus_review_gate.py` and stops if the review evidence is incomplete. Do not edit review flags, timestamps, or reviewer fields just to make training start. A real reviewer must inspect the corpus for accuracy, clarity, duplication, safety, rights/provenance, and training quality.

The five-hour notebook currently selects the `tiny` research preset (about 1.3 million parameters), not the approximately 1.3-billion-parameter `large` preset. This is a pipeline/checkpoint smoke-test scale, not a capable foundation model. Do not claim NOVA has been trained until a real Kaggle run completes and its logs, manifest, and checkpoint are verified.
