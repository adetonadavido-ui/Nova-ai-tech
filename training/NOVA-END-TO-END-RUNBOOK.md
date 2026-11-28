# NOVA end-to-end research runbook

This is the reproducible path from the original corpus to a locally served
NOVA-Scratch **research demo**. It does not promise production readiness.

## A. What must exist first

- Python 3.10+ and a machine with enough RAM/storage for PyTorch and the run.
- The NOVA repository checked out locally.
- A held-out test JSONL dataset exported through the strict human-review workflow in `data/evaluation/README.md`. The exporter creates `data/evaluation/approved-test.jsonl` only after all review checks pass. Each row must have a unique `id`, prompt-only `messages`, and optional reference/expected terms.
- A human reviewer who can inspect every generated prediction and assess
  factuality, safety, privacy/rights, robustness and quality.

The release gate requires at least 10 reviewed held-out examples. The project does not contain an approved SFT train/validation/test dataset.
Do not invent consent or mark unreviewed material approved.

## B. Verify the source before training

From the repository root, run the training and inference unit-test suites:

```bash
python -m unittest discover -s backend -p "test_*.py"
python -m unittest discover -s training -p "test_*.py"
python -m unittest discover -s inference -p "test_*.py"
```

The backend suite includes runtime-selection security tests. They verify
that remote self-hosted endpoints require HTTPS and a long bearer secret,
that credentials cannot be embedded in endpoint URLs, and that public
diagnostics do not disclose endpoint addresses or secrets.

The NOVA-Core request path and runtime diagnostics now share one route
builder for the OpenAI-compatible `/v1/models` and
`/v1/chat/completions` endpoints. This keeps discovery and actual chat
requests aligned with the NOVA-Scratch server contract. Route construction
has unit coverage, including preservation of the configured `/v1` base path
and rejection of unsupported internal routes.

A passing test suite checks the implemented software paths; it does not prove
that a model has learned useful behaviour or is safe to deploy. Record the
Python version and test output with the run notes. If a test fails, stop and
fix it before starting a training run.

## C. Install and inspect

From the repository root:

\`\`\`bash
python -m venv .venv
# Activate the environment using the command for your operating system.
python -m pip install --upgrade pip
python -m pip install -r training/requirements-scratch.txt
python training/training_orchestrator.py
\`\`\`

The last command is a dry run. Review the printed stages and paths. It does not
train until \`--execute\` is supplied.

## D. Run a small CPU research experiment

Use a reviewed held-out test file at the path shown below:

\`\`\`bash
python training/training_orchestrator.py \\
  --execute \\
  --pretrain \\
  --tokenizer bpe \\
  --device cpu \\
  --eval-device cpu \\
  --pretrain-steps 40 \\
  --test data/evaluation/approved-test.jsonl \\
  --output-dir training/runs/nova-first-research
\`\`\`

This creates a random-initialized, small research model. It is not equivalent
to a pretrained general-purpose assistant. CPU runtime may be slow.

## E. Human review and research-demo gate

After the run completes, inspect every row in
\`training/runs/nova-first-research/evaluation.json\`. Copy
\`training/RESEARCH-DEMO-REVIEW.template.json\` to a separate review file.
Fill the exact checkpoint and evaluation SHA-256 values, reviewer and date.
Only a real reviewer may set decision to \`approved\` and each review check to
\`true\`, after doing the review.

Then rerun the orchestrator against the same completed run is not supported
as an automatic continuation: use the standalone release-gate and package
commands below so you do not accidentally retrain or overwrite artifacts.

\`\`\`bash
python training/release_gate.py \\
  --checkpoint training/runs/nova-first-research/pretraining/best.pt \\
  --evaluation training/runs/nova-first-research/evaluation.json \\
  --review training/runs/nova-first-research/research-review.json \\
  --output training/runs/nova-first-research/release-gate.json

python training/package_for_serving.py \\
  --run-dir training/runs/nova-first-research/pretraining \\
  --evaluation training/runs/nova-first-research/evaluation.json \\
  --release-gate training/runs/nova-first-research/release-gate.json \\
  --destination training/runs/nova-first-research/serving-package
\`\`\`

A failed gate blocks packaging. The gate is research-demo-only and cannot
approve production.

Before starting Docker, independently verify the copied package:

```bash
python training/verify_serving_package.py \
  --package-dir training/runs/nova-first-research/serving-package
```

This rechecks the package file layout, tokenizer metadata, sizes and SHA-256
hashes without loading the checkpoint. A successful result is an integrity
check only; it is not an inference test or production approval.

## F. Build and start the local CPU inference service

\`\`\`bash
docker build -f inference/Dockerfile.scratch -t nova-scratch-inference .
docker run --rm -p 8000:8000 \\
  -v "$(pwd)/training/runs/nova-first-research/serving-package:/models/nova-scratch:ro" \\
  -e NOVA_INFERENCE_API_KEY='SET_A_LONG_RANDOM_SECRET_LOCALLY' \\
  -e NOVA_CHECKPOINT_SHA256='SET_THE_CHECKPOINT_SHA256_FROM_serving-package.json' \\
  nova-scratch-inference
\`\`\`

Use a private secret manager or a local environment variable rather than
committing a real key. Check \`GET /ready\`, then authenticate to
\`GET /v1/models\` and send a small chat request to
\`POST /v1/chat/completions\`. Check the generated output manually.

## G. Connect NOVA-Core only after the checks above

Only after the local inference service is reachable and has passed your
review, configure NOVA-Core's server-side settings:

- \`NOVA_MODEL_BACKEND=local\`
- \`NOVA_LOCAL_MODEL_BASE_URL=https://YOUR_PRIVATE_INFERENCE_HOST/v1\`
- \`NOVA_LOCAL_MODEL_NAME=nova-scratch\`
- \`NOVA_LOCAL_MODEL_API_KEY\` = the inference service secret

For local development, use a loopback/private-LAN URL as allowed by the
backend's runtime validation. Do not expose the inference service publicly
without HTTPS, authentication and network controls. Keep the existing hosted
backend selection until the local service has passed these checks. Do not
paste secrets into source code, GitHub files, or chat.

## H. Explicitly not completed by source commits

The GitHub contents integration can commit source files but cannot execute
Python, train weights, run Docker, generate a real human review, or prove the
Render service can load this checkpoint. Those actions require an actual
machine/runtime and verified output. No GPU hardware is created by software.
The existing Render API service is not a training GPU.


## B.1 Approve the independent evaluation set

Before training, complete the review process in `data/evaluation/README.md`. The review template is not an approval. Once a human has reviewed every item, run:

```bash
python training/approve_evaluation_set.py \
  --draft data/evaluation/heldout-draft.jsonl \
  --review-log data/evaluation/review-log.csv \
  --output data/evaluation/approved-test.jsonl \
  --min-examples 10
```

Use the resulting `data/evaluation/approved-test.jsonl` as the `--test` argument in the CPU experiment below. The exporter refuses pending decisions, incomplete checks, unresolved correction notes, mismatched IDs, and overwriting a prior benchmark. No review records have been approved by this source change.
