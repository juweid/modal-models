# FLUX.3 Image Klein (`flux_3_klein`)

OpenAI-compatible image generation and editing API for `black-forest-labs/flux-3-image-klein` deployed on Modal (`Flux-3-Klein-API`).

## Configuration

- **Container defaults:** `L40S` GPU, `routing_region="eu-west"`, 60s scaledown, `max_containers=1`, `hf-hub-cache` volume, `hf-token` secret, Proxy Auth enabled. The deployment location and container settings are standard defaults and can be changed in `app.py`.

## Deploy

From the repository root:

```bash
uv run modal deploy flux_3_klein/app.py
```

## Test

Set the following in the root `.env` (URL without trailing `/v1`):

```env
MODAL_API_TOKEN=<your_token>
MODAL_FLUX3_API_URL=https://<your-flux3-endpoint>.modal.run
```

Run the test script (generates an image, edits it, and saves PNGs locally):

```bash
uv run python flux_3_klein/endpoint_test.py
```
