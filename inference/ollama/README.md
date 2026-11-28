# NOVA local model — Qwen3-0.6B, no external AI API key

This is the smallest practical Qwen3 local-development profile currently listed for NOVA. It runs through Ollama on a computer you control and connects to NOVA's existing OpenAI-compatible local runtime.

## What this gives NOVA

- No third-party chat API key or per-token provider bill.
- Qwen3-0.6B weights, configured under the NOVA name \`nova-local:0.6b\`.
- NOVA's existing FastAPI orchestration, system policy, context and chat UI.
- Model files stay on the computer where Ollama is installed.
- Ollama's published quantized Q4_K_M download is about 523 MB; the model also needs additional RAM for runtime and context.

Qwen3-0.6B is pretrained and post-trained by Qwen and is licensed Apache-2.0. It is not a NOVA foundation model trained from scratch. The Modelfile creates a NOVA-configured variant; it does not create new neural-network knowledge or fine-tune the weights.

## Hardware and deployment limits

- Requires a supported Windows, macOS or Linux computer with enough free RAM and disk space. Quantized model file size is not the same as total RAM required.
- Internet is needed once to install Ollama and download the model. Inference can then run offline.
- A typical entry-level Android phone, including the Galaxy A06, is not a suitable host for this model.
- The current free Render web service is for the NOVA app/API layer and is not a suitable host for this model process.
- For this local setup, Ollama and the NOVA FastAPI backend must run on the same computer. Render cannot reach \`localhost\` on your computer. Do not switch the hosted Render service to local mode for this setup.
- The model is small and has limited capability compared with larger models. Test actual answers before choosing it for important tasks.

## Setup (when a suitable computer is available)

1. Install Ollama from https://ollama.com/download
2. Download the quantized Qwen3 model:

   \`\`\`bash
   ollama pull qwen3:0.6b
   \`\`\`

3. From this folder, create the NOVA-configured model:

   \`\`\`bash
   ollama create nova-local:0.6b -f Modelfile
   \`\`\`

4. Confirm the model is available:

   \`\`\`bash
   ollama list
   \`\`\`

5. Start the NOVA backend on the same computer with these environment settings:

   \`\`\`env
   NOVA_MODEL_BACKEND=local
   NOVA_LOCAL_MODEL_BASE_URL=http://127.0.0.1:11434/v1
   NOVA_LOCAL_MODEL_NAME=nova-local:0.6b
   NOVA_LOCAL_MODEL_API_KEY=
   NOVA_OPEN_MODEL_ID=Qwen/Qwen3-0.6B
   \`\`\`

6. Open the locally served NOVA frontend and test a range of prompts. Check \`/api/health\`, \`/api/models\` and \`/api/runtime/status\`. A successful status probe is not a quality evaluation.

## Security and limitations

- Keep Ollama bound to loopback (127.0.0.1). Do not expose its unauthenticated port to the public internet.
- Do not put private documents or personal information into a shared or untrusted model server.
- Keep the hosted Render environment unchanged until a separate inference host has been provisioned, secured and tested.
- This setup does not provide cloud access, GPU hosting, automatic learning or fine-tuning.
- No model download, live inference or Render activation is performed by this repository configuration alone.

## Official references

- Qwen3-0.6B model card and Apache-2.0 licence: https://huggingface.co/Qwen/Qwen3-0.6B
- Ollama Qwen3-0.6B package: https://ollama.com/library/qwen3:0.6b
- Ollama download: https://ollama.com/download
- Ollama OpenAI-compatible API: https://docs.ollama.com/api/openai-compatibility
