import modal

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional, List
from io import BytesIO
import base64
import inspect
import time
import threading

import torch
from PIL import Image

MIN_DIMENSION = 256
MAX_DIMENSION = 8192
MAX_TOTAL_PIXELS = 4096 * 4096  # 16,777,216 pixels (native 4K)
MAX_ASPECT_RATIO = 6.0
MAX_NUM_IMAGES = 4


class ImageGenerationRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    n: Optional[int] = 1
    size: Optional[str] = "512x512"
    response_format: Optional[str] = "b64_json"
    user: Optional[str] = None


class ImageResponseData(BaseModel):
    b64_json: Optional[str] = None
    url: Optional[str] = None


class OpenAIImageResponse(BaseModel):
    created: int
    data: list[ImageResponseData]


def parse_and_validate_size(
    size_str: Optional[str],
    *,
    allow_auto: bool = False,
) -> Optional[tuple[int, int]]:
    normalized = size_str.strip().lower() if isinstance(size_str, str) else None
    if not normalized or normalized == "auto":
        if allow_auto:
            return None
        return 512, 512

    try:
        parts = normalized.split("x")
        if len(parts) != 2:
            raise ValueError()
        width, height = int(parts[0]), int(parts[1])
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid size format '{size_str}'. Expected 'WIDTHxHEIGHT' (e.g. '1024x1024').",
        )

    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions ({width}x{height}) are too small. Minimum is {MIN_DIMENSION}x{MIN_DIMENSION}.",
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise HTTPException(
            status_code=400,
            detail=f"Image side length exceeds maximum allowed limit of {MAX_DIMENSION}px.",
        )
    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > MAX_ASPECT_RATIO:
        raise HTTPException(
            status_code=400,
            detail=f"Image aspect ratio ({width}:{height} = {aspect_ratio:.2f}:1) exceeds the maximum allowed {MAX_ASPECT_RATIO:g}:1.",
        )
    if (width * height) > MAX_TOTAL_PIXELS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Image resolution ({width}x{height} = {width * height:,} pixels) exceeds the "
                f"maximum pixel count of Ideogram 4.6 ({MAX_TOTAL_PIXELS:,} pixels)."
            ),
        )

    # Snap to nearest multiple of 16 (required by FLUX.2 VAE / patchification)
    width = max(MIN_DIMENSION, min(MAX_DIMENSION, round(width / 16) * 16))
    height = max(MIN_DIMENSION, min(MAX_DIMENSION, round(height / 16) * 16))

    adjusted_ratio = max(width / height, height / width)
    if adjusted_ratio > MAX_ASPECT_RATIO:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Adjusted image aspect ratio ({width}:{height} = {adjusted_ratio:.2f}:1) exceeds "
                f"the maximum allowed {MAX_ASPECT_RATIO:g}:1."
            ),
        )
    if (width * height) > MAX_TOTAL_PIXELS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Adjusted image resolution ({width}x{height} = {width * height:,} pixels) exceeds "
                f"the maximum pixel count of Ideogram 4.6 ({MAX_TOTAL_PIXELS:,} pixels)."
            ),
        )
    return width, height


def validate_n(n: Optional[int]) -> int:
    if n is None:
        return 1
    if n < 1 or n > MAX_NUM_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Parameter 'n' must be between 1 and {MAX_NUM_IMAGES}.",
        )
    return n


def validate_response_format(fmt: Optional[str]) -> str:
    fmt_normalized = (fmt or "b64_json").lower()
    if fmt_normalized not in ("b64_json", "url"):
        raise HTTPException(
            status_code=400,
            detail="Parameter 'response_format' must be either 'b64_json' or 'url'.",
        )
    return fmt_normalized


def container_creation_finalizer():
    print("Container is being created. This runs once per container creation.")


app = modal.App("Ideogram-4.6-Dev-API")

MODEL_NAME = "ideogram-ai/Ideogram-4.6-dev"

HF_CACHE_VOL = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
HF_CACHE_PATH = "/root/.cache/huggingface"

image = (
    modal.Image.debian_slim()
    .apt_install("git")
    .uv_pip_install(
        "torch",
        "torchvision",
        "transformers>=5.18.0",
        "accelerate",
        "ftfy",
        "opencv-python-headless",
        "fastapi",
        "pydantic",
        "huggingface_hub",
        "python-multipart",
        "git+https://github.com/huggingface/diffusers.git",
    )
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": HF_CACHE_PATH,
    })
    .run_function(container_creation_finalizer)
)

with image.imports():
    from diffusers import Ideogram46Pipeline


@app.cls(
    routing_region="eu-west",
    image=image,
    volumes={HF_CACHE_PATH: HF_CACHE_VOL},
    gpu="A100-80GB",
    cpu=(0.125, 8.0),
    memory=(512, 64 * 1024),
    secrets=[modal.Secret.from_name("hf-token")],
    scaledown_window=60,
    max_containers=1,
    timeout=600,
    startup_timeout=900,
)
@modal.concurrent(max_inputs=20)
class ModelAPI:

    model_id: str = modal.parameter(default=MODEL_NAME)
    inference_lock: threading.Lock

    @modal.enter()
    def load_model(self):
        self.inference_lock = threading.Lock()

        print(f"[*] Loading model '{self.model_id}'...")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.pipe = Ideogram46Pipeline.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(device)

        HF_CACHE_VOL.commit()

        # Enable VAE tiling & slicing for large / 4K resolutions if supported
        vae = getattr(self.pipe, "vae", None)
        if vae is not None:
            if hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
            if hasattr(vae, "enable_slicing"):
                vae.enable_slicing()

        call_params = inspect.signature(self.pipe.__call__).parameters
        self._edit_image_param = "reference_images" if "reference_images" in call_params else "image"

        print(
            f"[+] Model successfully loaded on engine: {device} "
            f"(VAE Tiling & Slicing active, edit param='{self._edit_image_param}')"
        )

    @modal.asgi_app(requires_proxy_auth=True)
    def api(self):
        api = FastAPI()

        @api.get("/")
        def health_check():
            return {"status": "online", "model": self.model_id}

        @api.post("/v1/images/generations", response_model=OpenAIImageResponse)
        def generate_image(request: ImageGenerationRequest):
            if getattr(self, "pipe", None) is None:
                raise HTTPException(status_code=503, detail="Model is not loaded yet. Please try again later.")

            try:
                clean_prompt = request.prompt.strip() if request.prompt else ""
                if not clean_prompt:
                    raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

                width, height = parse_and_validate_size(request.size, allow_auto=False)
                num_images = validate_n(request.n)
                resp_format = validate_response_format(request.response_format)

                print(f"[Inference] Generating {num_images}x ({width}x{height}) image(s) for: '{clean_prompt}'")

                generated_images = []
                pipe_kwargs = {
                    "prompt": clean_prompt,
                    "width": width,
                    "height": height,
                }

                # Serialize GPU access across worker threads and disable gradient tracking
                with self.inference_lock:
                    with torch.inference_mode():
                        for _ in range(num_images):
                            output = self.pipe(**pipe_kwargs)
                            generated_images.extend(output.images)
                            del output
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                response_data = []
                for generated_img in generated_images:
                    buffered = BytesIO()
                    generated_img.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                    if resp_format == "url":
                        response_data.append({"url": f"data:image/png;base64,{img_str}"})
                    else:
                        response_data.append({"b64_json": img_str})

                return {
                    "created": int(time.time()),
                    "data": response_data,
                }
            except HTTPException:
                raise
            except Exception as e:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise HTTPException(status_code=500, detail=str(e))

        @api.post("/v1/images/edits", response_model=OpenAIImageResponse)
        def edit_image(
            prompt: str = Form(...),
            image: Optional[List[UploadFile]] = File(None),
            image_brackets: Optional[List[UploadFile]] = File(None, alias="image[]"),
            mask: Optional[UploadFile] = File(None),
            model: Optional[str] = Form(None),
            n: Optional[int] = Form(1),
            size: Optional[str] = Form(None),
            response_format: Optional[str] = Form("b64_json"),
            user: Optional[str] = Form(None),
        ):
            if getattr(self, "pipe", None) is None:
                raise HTTPException(status_code=503, detail="Model is not loaded yet. Please try again later.")

            try:
                clean_prompt = prompt.strip() if prompt else ""
                if not clean_prompt:
                    raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

                uploaded_images = image or image_brackets
                if not uploaded_images:
                    raise HTTPException(status_code=422, detail="No image provided in 'image' or 'image[]'")

                parsed_size = parse_and_validate_size(size, allow_auto=True)
                num_images = validate_n(n)
                resp_format = validate_response_format(response_format)

                # Validate and load uploaded image(s) safely
                input_images = []
                for img_upload in uploaded_images:
                    try:
                        img_upload.file.seek(0)
                        pil_img = Image.open(img_upload.file)
                        pil_img.load()
                        input_images.append(pil_img.convert("RGB"))
                    except Exception as e:
                        filename = getattr(img_upload, "filename", "uploaded file")
                        raise HTTPException(
                            status_code=400,
                            detail=f"Invalid or corrupted image file '{filename}': {str(e)}",
                        )
                    finally:
                        try:
                            img_upload.file.close()
                        except Exception:
                            pass

                size_desc = f"{parsed_size[0]}x{parsed_size[1]}" if parsed_size else "auto"
                print(
                    f"[Inference] Editing {num_images}x ({size_desc}, {len(input_images)} ref image(s)) "
                    f"for: '{clean_prompt}'"
                )

                generated_images = []
                pipe_kwargs = {
                    "prompt": clean_prompt,
                }
                if self._edit_image_param == "reference_images":
                    pipe_kwargs["reference_images"] = [input_images]
                else:
                    pipe_kwargs["image"] = input_images if len(input_images) > 1 else input_images[0]

                if parsed_size is not None:
                    pipe_kwargs["width"], pipe_kwargs["height"] = parsed_size

                # Serialize GPU access across worker threads and disable gradient tracking
                with self.inference_lock:
                    with torch.inference_mode():
                        for _ in range(num_images):
                            output = self.pipe(**pipe_kwargs)
                            generated_images.extend(output.images)
                            del output
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                response_data = []
                for generated_img in generated_images:
                    buffered = BytesIO()
                    generated_img.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                    if resp_format == "url":
                        response_data.append({"url": f"data:image/png;base64,{img_str}"})
                    else:
                        response_data.append({"b64_json": img_str})

                return {
                    "created": int(time.time()),
                    "data": response_data,
                }
            except HTTPException:
                raise
            except Exception as e:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise HTTPException(status_code=500, detail=str(e))

        return api
