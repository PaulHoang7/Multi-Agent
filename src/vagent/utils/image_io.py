import io
import os
import base64
import tempfile
import requests
from typing import Optional
from PIL import Image

def fetch_image_from_url(url: str, timeout: int = 20) -> Image.Image:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")

def ensure_image(upload_img: Optional[Image.Image], ref: str) -> Image.Image:
    """
    Accepts:
    - upload_img: PIL Image (from Gradio upload)
    - ref: URL or local file path
    """
    ref = (ref or "").strip()
    if upload_img is not None:
        return upload_img.convert("RGB")

    if not ref:
        raise ValueError("Missing image reference (upload or URL/path).")

    if ref.startswith("http://") or ref.startswith("https://"):
        return fetch_image_from_url(ref)

    # local path
    if not os.path.exists(ref):
        raise FileNotFoundError(f"Local image not found: {ref}")
    return Image.open(ref).convert("RGB")

def pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def save_upload_to_temp(img: Image.Image, suffix: str = ".png") -> str:
    """
    Save an uploaded PIL image to a temp file and return the path.
    Useful so tools can open it by path.
    """
    fd, path = tempfile.mkstemp(prefix="vagent_", suffix=suffix)
    os.close(fd)
    img.convert("RGB").save(path, format="PNG")
    return path
