# GPT-OSS 20B as an optional QUEEN backend

This integration adds an **optional remote inference adapter**. It does not replace QUEEN's original C++ Transformer, tokenizer, trainer, checkpoints, or knowledge pipeline.

## Important: free weights do not mean free hosting

OpenAI publishes `openai/gpt-oss-20b` under Apache 2.0. The model card describes 21B total parameters (3.6B active) and says the MXFP4 model fits within about 16 GB of memory. A GPU/host is still required. GitHub Actions runners are build/test runners, not a free always-on GPU inference service. OpenAI does not serve this model through the OpenAI API.

**This repository must not create paid infrastructure or paid API usage.** The app adapter is dormant until the owner supplies an endpoint they are authorized to use. No provider account, API key, or paid deployment is created by this commit.

## Server setup (only on hardware or a genuinely free GPU allocation you control)

The official model card documents vLLM's OpenAI-compatible server. On a suitable Linux GPU host:

```bash
uv pip install --pre vllm==0.10.1+gptoss \
  --extra-index-url https://wheels.vllm.ai/gpt-oss/ \
  --extra-index-url https://download.pytorch.org/whl/nightly/cu128 \
  --index-strategy unsafe-best-match

vllm serve openai/gpt-oss-20b --host 0.0.0.0 --port 8000
```

Do not expose an unauthenticated inference server to the public internet. Put it behind HTTPS and authentication, and use a strong token. Never commit credentials or private endpoint URLs.

## Android adapter

`GptOssClient.kt` sends a standard chat-completions request to an OpenAI-compatible endpoint. The expected base URL ends in `/v1`, for example:

- `https://your-own-host.example/v1`

The client appends `/chat/completions`. The model defaults to `openai/gpt-oss-20b`. The adapter does not bundle weights and does not silently fall back to another provider.

KRONIX now includes a cloud-settings button (☁) in the model header. The owner can enter an HTTPS base URL, model name, and optional bearer token. Saving a URL explicitly enables remote requests; choosing Disable returns to the local QUEEN checkpoint. The bearer token is kept in app memory only and is cleared when the process exits. The default remains local/offline until the owner configures a server.

## Suggested acceptance checks before enabling it in KRONIX

1. Confirm the host is genuinely free for the intended usage and has enough memory/GPU.
2. Confirm HTTPS, authentication, rate limits, and privacy policy.
3. Test a health check and one short Russian chat request.
4. Verify error handling, cancellation, timeout, and no secret logging.
5. Keep local QUEEN available as a selectable offline engine.
6. Label the active engine clearly: `QUEEN local` or `QUEEN · GPT-OSS 20B remote`.

## Model and references

- Model: `openai/gpt-oss-20b`
- License: Apache 2.0 (also follow OpenAI's gpt-oss usage policy)
- Official model card: https://huggingface.co/openai/gpt-oss-20b
- OpenAI overview and cost clarification: https://help.openai.com/en/articles/11870455-openai-open-weight-models-gpt-oss
- Official vLLM instructions: https://github.com/openai/gpt-oss
