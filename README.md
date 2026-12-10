# modal-models

OpenAI-compatible image generation and editing APIs served on [Modal](https://modal.com/) with FastAPI and Diffusers.

## Models

| Directory | Modal App | Default Model |
| --- | --- | --- |
| [`flux_3_klein/`](flux_3_klein/README.md) | `Flux-3-Klein-API` | `black-forest-labs/flux-3-image-klein` |
| [`qwen_image_2_1/`](qwen_image_2_1/README.md) | `Qwen-Image-2.1-API` | `Qwen/Qwen-Image-2.1` |
| [`ideogram_4_6/`](ideogram_4_6/README.md) | `Ideogram-4.6-Dev-API` | `ideogram-ai/Ideogram-4.6-dev` |

## Shared Endpoints

- `GET /` - Health check
- `POST /v1/images/generations` - Text-to-image
- `POST /v1/images/edits` - Image editing

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and a configured Modal account.

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Create the Hugging Face secret in Modal (named `hf-token` with `HF_TOKEN`):
   ```bash
   uv run modal secret create hf-token HF_TOKEN=<your_hf_token>
   ```
3. See each model's README for model-specific settings, deployment, and testing instructions.
