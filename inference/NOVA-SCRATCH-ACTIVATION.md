# Activate a NOVA-owned scratch checkpoint

This is the activation route for NOVA-Scratch. It is separate from the vLLM
route used for third-party open-weight models.

## 1. Train and review a checkpoint

Run the procedure in `training/README-SCRATCH.md` using an approved corpus and
compatible CUDA GPU. The run must produce at least:

- `best.pt`
- `tokenizer.json`
- `training_manifest.json`
- `corpus_provenance.json`

Do not deploy a checkpoint whose corpus rights, training provenance, privacy,
safety or evaluation have not been reviewed. The first small model is a research
prototype and is not expected to match a mature assistant model.

## 2. Deploy the inference container

Build `inference/Dockerfile.nova-scratch` on a GPU host that supports NVIDIA
container runtime. Mount the checkpoint directory read-only at
`/models/nova-scratch`. Set private environment variables:

- `NOVA_CHECKPOINT_DIR=/models/nova-scratch`
- `NOVA_MODEL_ID=nova-scratch` (or the exact release ID)
- `NOVA_INFERENCE_API_KEY` to a newly generated strong secret
- `PORT=8000` (or the host's required port)

Keep the endpoint private where possible. If remote, require HTTPS, a secret
bearer token, network restrictions and a budget/shutdown policy.

## 3. Verify before connecting NOVA

From a trusted machine, set:

- `NOVA_LOCAL_MODEL_BASE_URL=https://your-host/v1`
- `NOVA_LOCAL_MODEL_NAME=nova-scratch`
- `NOVA_LOCAL_MODEL_API_KEY` to the same private secret

Run `python inference/verify_endpoint.py`. It checks the model list and makes
one short chat-completion request. A successful result confirms basic protocol
compatibility, not model quality.

## NOVA-Core connection contract

NOVA-Core already routes chat through an OpenAI-compatible local endpoint when `NOVA_MODEL_BACKEND=local`. The NOVA-Scratch server exposes the required authenticated routes:

- `GET /v1/models`
- `POST /v1/chat/completions`

After a reviewed NOVA-Scratch checkpoint is available and the endpoint passes `inference/verify_endpoint.py`, set the local runtime variables below on the NOVA API service. NOVA-Core will then use that scratch model for generation while retaining its own shared knowledge retrieval, private-library permissions, orchestration and claim-verification layers.

The expanded training corpus is already connected to NOVA-Core retrieval independently of model activation. This means the Core can retrieve the new reference documents today when a model runtime is configured, but the current scratch weights are not yet trained or connected as the live generation model.

## 4. Connect the NOVA application

Only after endpoint verification and adult/account-owner approval, configure
the NOVA Render service privately:

- `NOVA_MODEL_BACKEND=local`
- `NOVA_LOCAL_MODEL_BASE_URL=https://your-host/v1`
- `NOVA_LOCAL_MODEL_NAME=nova-scratch`
- `NOVA_LOCAL_MODEL_API_KEY` with the private secret

Then deploy and verify `/api/runtime/status`, `/api/health`, and an actual
signed-in chat. Keep the prior configuration for rollback.

## Known limitation

The current scratch trainer creates a small base language model. It does not
yet perform supervised instruction tuning, preference optimisation, safety
alignment or production evaluation. Do not expose it as a general-purpose
assistant until those later training and release gates are completed.
