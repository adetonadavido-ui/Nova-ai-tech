# NOVA GPU hosting and model activation runbook

## Current state

The NOVA web/API service is separate from the GPU model server. The repository contains a vLLM container template and a model endpoint verifier, but no GPU instance has been created, no weights have been downloaded, and no live model endpoint is configured yet.

## Before spending anything

A parent/guardian or other account owner must choose and manage the hosting account, review the current GPU hourly rate, storage charges, startup/shutdown billing, bandwidth, taxes, and spending controls. Do not create a paid GPU instance until they approve the provider and a maximum budget. Stop the instance when it is not in use; detached disks and reserved resources may still incur charges.

## Deployment requirements

1. Select a GPU host whose current hardware and vLLM image support the chosen Qwen model. For Qwen3.8-27B, plan for a large accelerator: the model card describes 27B parameters, but actual VRAM also includes runtime overhead, vision components and KV cache. A 32K context cap reduces cache use but does not make the model a small-GPU workload.
2. Use the official model card and current vLLM recipe to pin a compatible vLLM release/image digest. The example Dockerfile currently uses a mutable image tag for illustration; do not treat that as a production pin.
3. Deploy the `inference/Dockerfile` on a GPU host that supports Docker with GPU access. Configure `NOVA_OPEN_MODEL_ID`, `MAX_MODEL_LEN=32768`, `PORT`, and a newly generated `NOVA_INFERENCE_API_KEY` as private environment values.
4. Keep the server private where possible. If it must be internet reachable, require HTTPS, a strong unique API key, provider network controls and rate limits. Never place the key in Git, browser code, a public issue, or a chat message.
5. Wait for the server to finish downloading/loading weights and become healthy. Then run `inference/verify_endpoint.py` from a trusted machine with:
   - `NOVA_LOCAL_MODEL_BASE_URL=https://your-private-host/v1`
   - `NOVA_LOCAL_MODEL_NAME=Qwen/Qwen3.8-27B`
   - `NOVA_LOCAL_MODEL_API_KEY=your-private-key`

   The verifier first checks `GET /models`, then sends one short chat request. That request may incur a small inference charge.
6. Only after the verification succeeds, configure the NOVA Render web service secrets:
   - `NOVA_MODEL_BACKEND=local`
   - `NOVA_LOCAL_MODEL_BASE_URL=https://your-private-host/v1`
   - `NOVA_LOCAL_MODEL_NAME=Qwen/Qwen3.8-27B`
   - `NOVA_LOCAL_MODEL_API_KEY=<same private key>`
   - `NOVA_OPEN_MODEL_ID=Qwen/Qwen3.8-27B`

   Save and deploy. The backend now requires an API key for remote HTTPS self-hosted endpoints. Keep the hosted credentials intact as a rollback option.
7. Check `/api/health` and `/api/models`, then sign in to NOVA and send a simple test message. Roll back by setting `NOVA_MODEL_BACKEND=hosted` if the GPU endpoint fails.

## Official model references

- Qwen3.8-27B: https://huggingface.co/Qwen/Qwen3.8-27B
- Qwen3-4B-Instruct-2507 (smaller text-only candidate): https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Qwen's official vLLM/SGLang serving instructions are linked from the model cards.

## Activation safety

The backend's remote-local runtime now refuses to report itself configured unless the remote HTTPS endpoint has a key. Local development over loopback/private HTTP remains possible without a key. This is a configuration check, not a live reachability test; use the verifier before switching production traffic.
