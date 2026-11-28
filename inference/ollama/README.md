# NOVA local model — no external AI API key

This is the zero-provider-key development path for NOVA. It runs an open-weight model through Ollama on a computer you control.

## What this gives NOVA

- No OpenAI/third-party chat API key or per-token provider bill.
- A local Qwen3 4B model, configured under the NOVA name `nova-local:4b`.
- NOVA's existing FastAPI orchestration, safety prompt, chat routing and conversation UI.
- Model files remain on the computer where Ollama is installed.

The Qwen weights are an existing open-weight model, not weights trained from scratch by NovaTech. The Modelfile creates a NOVA-configured model variant; it does not create new neural-network knowledge. NOVA's own training work can be developed separately.

## Requirements and limitations

- A supported Windows, macOS or Linux computer with enough RAM and free disk space for the model. Performance depends on the computer.
- Internet is needed once to download Ollama and the model; inference after download can run offline.
- A typical Android phone, including the Galaxy A06, is not a suitable host for this 4B model.
- For this local setup, run both Ollama and the NOVA FastAPI backend on the same computer. The existing Render service cannot reach `localhost` on your computer. Do not change Render to local mode for this setup.
- Ollama's local OpenAI-compatible endpoint ignores the placeholder API key used by some client libraries. NOVA's local runtime does not need a real provider key.

## Setup

1. Install Ollama from its official download page: https://ollama.com/download
2. Open a terminal and download the model:

   ```bash
   ollama pull qwen3:4b
   ```

3. From this folder, create the NOVA-configured local model:

   ```bash
   ollama create nova-local:4b -f Modelfile
   ```

4. Confirm the model is available:

   ```bash
   ollama list
   ```

5. Start the NOVA backend on the same computer. In the backend process environment, set:

   ```env
   NOVA_MODEL_BACKEND=local
   NOVA_LOCAL_MODEL_BASE_URL=http://127.0.0.1:11434/v1
   NOVA_LOCAL_MODEL_NAME=nova-local:4b
   NOVA_LOCAL_MODEL_API_KEY=
   NOVA_OPEN_MODEL_ID=nova-local:4b
   ```

   Keep the hosted Render environment unchanged. These settings are for a local development run only.

6. Open the locally served NOVA frontend and send a simple message. The backend's existing `/api/health` and `/api/models` endpoints report which runtime is selected.

## Security

- Keep Ollama bound to loopback (127.0.0.1). Do not expose port 11434 to the public internet.
- Do not put private documents or personal information into a shared or untrusted model server.
- The local model may be less capable and less reliable than larger hosted models. Review important answers.
- This setup does not enable web search, cloud access, GPU hosting, automatic learning or model fine-tuning.

## Official references

- Ollama download: https://ollama.com/download
- Ollama OpenAI-compatible API: https://docs.ollama.com/api/openai-compatibility
- Qwen3 model family: https://github.com/QwenLM/Qwen3
- Ollama Qwen3 4B model: https://ollama.com/library/qwen3:4b
