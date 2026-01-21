from __future__ import annotations

from typing import Optional
from PIL import Image

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from vagent.config import GEMINI_MODEL
from vagent.utils.image_io import pil_to_b64_png

_llm: Optional[ChatGoogleGenerativeAI] = None

def get_llm() -> ChatGoogleGenerativeAI:
    """
    Uses GOOGLE_API_KEY from environment.
    """
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
    return _llm

def describe_image(img: Image.Image) -> str:
    llm = get_llm()
    img_b64 = pil_to_b64_png(img)

    msgs = [
        SystemMessage(content=(
            "You are an expert image describer. Describe visible content accurately and objectively. "
            "Include objects, layout, actions, colors/lighting, and any readable text."
        )),
        HumanMessage(content=[
            {"type": "text", "text": "Describe this image in detail."},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
        ]),
    ]
    return llm.invoke(msgs).content

def answer_about_image(img: Image.Image, question: str) -> str:
    llm = get_llm()
    img_b64 = pil_to_b64_png(img)

    msgs = [
        SystemMessage(content=(
            "You are a helpful visual assistant. Answer the user's question about the image. "
            "If asked for counts, be precise. If uncertain, explain uncertainty."
        )),
        HumanMessage(content=[
            {"type": "text", "text": f"Question: {question}"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
        ]),
    ]
    return llm.invoke(msgs).content
