# Ideogram 4.6 Dev (`ideogram_4_6`)

OpenAI-compatible image generation and editing API for `ideogram-ai/Ideogram-4.6-dev` deployed on Modal (`Ideogram-4.6-Dev-API`).

## Configuration

- **Container defaults:** `A100-80GB` GPU, 64 GiB memory limit, `routing_region="eu-west"`, 60s scaledown, `max_containers=1`, `startup_timeout=900`, `hf-hub-cache` volume, `hf-token` secret, Proxy Auth enabled. The deployment location and container settings are standard defaults and can be changed in `app.py`.
- **Model access & resolution:** Requires accepting the gated license for `ideogram-ai/Ideogram-4.6-dev` on Hugging Face with the account behind `hf-token`. Supports native resolutions up to 4K (`4096x4096`, sides `256`–`8192` in multiples of 16, max `6:1` aspect ratio). On `/v1/images/edits`, omitting `size` (or passing `size="auto"`) preserves the input image's dimensions.

## Deploy

From the repository root:

```bash
uv run modal deploy ideogram_4_6/app.py
```

## Test

Set the following in the root `.env` (URL without trailing `/v1`):

```env
MODAL_API_TOKEN=<your_token>
MODAL_IDEOGRAM46_API_URL=https://<your-ideogram46-endpoint>.modal.run
```

Run the test script (generates an image, edits it, and saves PNGs locally):

```bash
uv run python ideogram_4_6/endpoint_test.py
```
