# NOVA open-weight inference service

This folder is a deployment template for a **separate GPU inference service**. It is not part of the ordinary NOVA web process.

## Included model presets

- Default: `Qwen/Qwen3.8-27B` — primary open-weight candidate, Apache-2.0 model card, multimodal model.
- Smaller alternative: `Qwen/Qwen3-4B-Instruct-2507` — text-only development candidate.

Check the official model cards before every deployment:
- https://huggingface.co/Qwen/Qwen3.8-27B
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507

## Required server environment

- `NOVA_OPEN_MODEL_ID`: exact model ID to serve; defaults to the 27B candidate.
- `NOVA_INFERENCE_API_KEY`: a long, unique secret generated for this inference service. Required by the entrypoint; the server refuses to start without it.
- `MAX_MODEL_LEN`: context window limit; defaults to 32768 to avoid blindly requesting the model's full advertised context.
- `PORT`: server port, defaults to 8000.

Never put the inference key in GitHub, frontend code, chat messages, or a public URL. Configure it only as a private secret on the GPU host. Put the service behind HTTPS and network access controls. Do not expose an unauthenticated model server.

## Deployment outline

1. Select a GPU host with enough accelerator memory for the chosen model, its context/KV cache, and concurrent requests. The 27B model is not suitable for the current free Render web service or a typical phone. Quantization may reduce memory needs but changes quality/performance and must be evaluated.
2. Build this Dockerfile on the GPU host and set the required secrets/environment variables.
3. Confirm the model server health and test a single request privately. Do not launch paid GPU capacity until the account owner/parent or guardian has reviewed the provider, price, storage, and expected usage.
4. Configure the NOVA web service with `NOVA_MODEL_BACKEND=local`, `NOVA_LOCAL_MODEL_BASE_URL=https://YOUR-PRIVATE-INFERENCE-HOST/v1`, `NOVA_LOCAL_MODEL_NAME` equal to the served model ID, and `NOVA_LOCAL_MODEL_API_KEY` equal to the same private API key.
5. Keep `NOVA_MODEL_BACKEND=hosted` until the GPU service is actually deployed, authenticated, reachable from Render, and reviewed. Switching early will make chat unavailable.
6. Roll out to a small allowlisted group first, monitor latency/errors/cost, and keep the hosted runtime as a rollback option.

## Limitations

- This template does not provision a GPU, download weights in this repository, or run inference during a GitHub commit.
- The Docker base image uses a mutable tag for illustration. Pin a tested vLLM image digest/version and verify model support before production.
- Model context length, throughput, memory use and multimodal support depend on the exact model revision, vLLM version, GPU and serving configuration.
- Fine-tuning is not performed by this service. It only serves an existing model checkpoint.


## Approval-gated LoRA adapter serving

The inference image can optionally load one PEFT LoRA adapter at startup. The adapter is not downloaded from GitHub and is not automatically activated by a code commit. Keep the checkpoint and exported manifest on trusted storage mounted into the GPU container.

### Release flow

1. Fine-tune the exact base model and evaluate the adapter.
2. Register the checkpoint in the local release registry and promote it only after human review.
3. On the machine holding the registry and checkpoint, export a serving manifest:

```bash
python training/checkpoint_registry.py export-serving \
  --output ./release/active-adapter.json
```

4. Copy/mount the checkpoint directory and manifest into the GPU host. Set:
   - `NOVA_OPEN_MODEL_ID` to the exact base model used for training.
   - `NOVA_LORA_RELEASE_MANIFEST` to the mounted manifest path.
   - `NOVA_INFERENCE_API_KEY` to a unique private API secret.
5. Start the inference container. The entrypoint checks the manifest's active status, human-review flag, exact base-model match, adapter directory and PEFT LoRA configuration. If any check fails, the server refuses to start. When valid, vLLM loads the adapter under the manifest's registered name.
6. Configure the NOVA API service to use that exact adapter name as `NOVA_LOCAL_MODEL_NAME`, with the private HTTPS endpoint and matching API key.

For the current QLoRA runner, the base model is `Qwen/Qwen3-4B-Instruct-2507`. The default inference base is `Qwen/Qwen3.8-27B`, so these do not match. Set the inference base to the exact 4B model before loading an adapter trained from it. Never try to attach a 4B adapter to the 27B model.

### Important operational notes

- The manifest contains a filesystem path, so the checkpoint must be mounted at that same path inside the inference container.
- The release registry and exported manifest are local deployment artifacts. Do not commit them, model weights, or private evaluation data to the public repository.
- Exporting a manifest does not copy weights, provision a GPU, start the server, or switch the live Render API.
- To roll back, promote the previous reviewed adapter in the registry, export a fresh manifest, and restart the inference service. Keep the untouched base model available as a fallback.
- Adapter serving support depends on the pinned vLLM version and model architecture. Pin and validate the production image version before deploying.


---

# NOVA-Scratch inference service

This is NOVA's own small decoder-only Transformer serving path. It is separate
from the vLLM/open-weight deployment template. It loads only a trusted NOVA
checkpoint plus its matching tokenizer from a mounted local directory.

## Build a CPU-only container

Run from the repository root:

\`\`\`bash
docker build -f inference/Dockerfile.scratch -t nova-scratch-inference .
\`\`\`

Prepare a trusted model directory containing exactly the paired artifacts
\`best.pt\` and \`tokenizer.json\`, then run:

\`\`\`bash
docker run --rm -p 8000:8000 \\
  -v /absolute/path/to/nova-run:/models/nova-scratch:ro \\
  -e NOVA_INFERENCE_API_KEY='use-a-long-random-secret-from-your-secret-manager' \\
  -e NOVA_MODEL_ID='nova-scratch' \\
  nova-scratch-inference
\`\`\`

The API key must be at least 24 characters. For an additional supply-chain
check, set \`NOVA_CHECKPOINT_SHA256\` to the expected SHA-256 of \`best.pt\`.
Never upload model checkpoints through the inference API. Checkpoints are
loaded with PyTorch's trusted-artifact deserialization path; only load files
created by this project or otherwise verified from a trusted source.

## Endpoints

- \`GET /health\`: non-secret liveness and device/checkpoint fingerprint.
- \`GET /ready\`: readiness plus checkpoint and tokenizer fingerprints.
- \`GET /v1/models\`: authenticated OpenAI-compatible model list.
- \`POST /v1/chat/completions\`: authenticated chat completion.

Example request:

\`\`\`bash
curl http://localhost:8000/v1/chat/completions \\
  -H 'Authorization: Bearer YOUR_SECRET' \\
  -H 'Content-Type: application/json' \\
  -d '{"model":"nova-scratch","messages":[{"role":"user","content":"Explain photosynthesis."}],"max_tokens":64,"temperature":0}'
\`\`\`

## NOVA-Core connection

NOVA-Core already supports an OpenAI-compatible local backend. Configure its
server-side settings only after this service is actually running and reachable:

- \`NOVA_MODEL_BACKEND=local\`
- \`NOVA_LOCAL_MODEL_BASE_URL=https://YOUR-PRIVATE-HOST/v1\`
- \`NOVA_LOCAL_MODEL_NAME=nova-scratch\`
- \`NOVA_LOCAL_MODEL_API_KEY\` equal to this service's private key

Keep the current backend selection unchanged until the scratch checkpoint is
trained, copied with its matching tokenizer, verified, and the endpoint passes
authenticated model-list and chat checks. Use HTTPS and network restrictions
for remote hosts. Do not expose this development server publicly without TLS
and access controls.

## Limits

This image uses CPU PyTorch and is intended for small research checkpoints.
It does not create GPU hardware, train model weights, download third-party
models, or make a small randomly initialized model a capable general assistant.
CPU generation may be slow. This service is not a production deployment
approval.


## Training-to-serving release bridge

Do not copy an arbitrary checkpoint into the inference directory. Prepare a
research-demo package only after held-out evaluation and the human review gate
have both passed for the exact same artifacts:

\`\`\`bash
python training/package_for_serving.py \\
  --run-dir training/runs/orchestrated-v1/pretraining \\
  --evaluation training/runs/orchestrated-v1/evaluation.json \\
  --release-gate training/runs/orchestrated-v1/release-gate.json \\
  --destination training/runs/orchestrated-v1/serving-package
\`\`\`

For an SFT model, set \`--run-dir\` to its \`instruction-tuning\` directory.
The evaluation report must refer to that SFT checkpoint and its copied
tokenizer. The bridge verifies the run manifest, checkpoint/tokenizer hashes,
evaluation report and release-gate hashes, then copies only \`best.pt\` and
\`tokenizer.json\` into a new destination with a package manifest.

The bridge refuses an existing destination, mismatched artifacts, missing
evaluation, or a blocked release gate. It never changes NOVA-Core backend
selection, never activates a model, and never converts research-demo approval
into production approval.

To run the packaged research model locally, mount the package directory
read-only at \`/models/nova-scratch\` in the CPU inference container described
above. Configure a long private \`NOVA_INFERENCE_API_KEY\`; optionally set
\`NOVA_CHECKPOINT_SHA256\` to the checkpoint hash from
\`serving-package.json\`. First verify \`/ready\`, then authenticated
\`/v1/models\` and a small \`/v1/chat/completions\` request. These runtime
checks must be performed on a machine with the required dependencies and
trusted artifacts; they have not been run by the GitHub file editor.


**NOVA-Core compatibility:** the serving API accepts up to 1,200 output tokens, matching the backend's current `NOVA_MAX_OUTPUT_TOKENS` default. A smaller checkpoint context window may still limit useful generated output.
