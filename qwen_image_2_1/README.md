# Qwen-Image-2.1 (`qwen_image_2_1`)

OpenAI-compatible image generation and editing API for `Qwen/Qwen-Image-2.1` deployed on Modal (`Qwen-Image-2.1-API`).

## Configuration

- **Container defaults:** `L40S` GPU, `routing_region="eu-west"`, 60s scaledown, `max_containers=1`, `hf-hub-cache` volume, `hf-token` secret, Proxy Auth enabled. The deployment location and container settings are standard defaults and can be changed in `app.py`.

## Deploy

From the repository root:

```bash
uv run modal deploy qwen_image_2_1/app.py
```

## Test

Set the following in the root `.env` (URL without trailing `/v1`):

```env
MODAL_API_TOKEN=<your_token>
MODAL_QWEN21_API_URL=https://<your-qwen21-endpoint>.modal.run
```

Run the test script (generates an image, edits it, and saves PNGs locally):

```bash
uv run python qwen_image_2_1/endpoint_test.py
```
