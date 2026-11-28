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
