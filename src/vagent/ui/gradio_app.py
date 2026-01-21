from __future__ import annotations

import json
from typing import Optional, Generator, Tuple, Any

import gradio as gr
from PIL import Image

from vagent.agents.runner import build_supervisor_graph
from vagent.utils.image_io import save_upload_to_temp


def _extract_last_assistant_text(history_messages: list) -> str:
    """
    LangGraph supervisor returns a message history.
    We pick the last assistant message content if possible.
    """
    for m in reversed(history_messages or []):
        role = getattr(m, "type", None) or getattr(m, "role", None)
        content = getattr(m, "content", None)
        # langchain messages often: m.type == "ai"
        if role in ("ai", "assistant") and content:
            return str(content)
    # fallback: stringify last message
    if history_messages:
        last = history_messages[-1]
        return str(getattr(last, "content", last))
    return ""


def run_supervisor_stream(
    upload_img: Optional[Image.Image],
    img_url: str,
    question: str,
) -> Generator[Tuple[str, str], None, None]:
    """
    Gradio streaming generator:
    outputs: (live_log_md, final_answer_md)
    """
    logs = []
    def push(s: str):
        logs.append(s)
        return "\n\n".join(logs)

    # decide image reference
    img_ref = (img_url or "").strip()
    temp_path = None
    if upload_img is not None:
        temp_path = save_upload_to_temp(upload_img)
        img_ref = temp_path

    user_text = (question or "").strip()
    if img_ref:
        # Encourage the supervisor/vision_agent to use correct tool format for QA
        # The vision tool expects "question ||| image"
        user_text = f"{user_text}\n\nImage: {img_ref}\n\n(If answering about the image, use: 'question ||| {img_ref}')"

    supervisor = build_supervisor_graph()

    yield push("### 1) Starting supervisor..."), ""

    # Stream chunks from supervisor
    last_answer = ""
    for chunk in supervisor.stream({"messages": [{"role": "user", "content": user_text}]}):
        # chunk is a dict; supervisor node typically under key "supervisor"
        try:
            if "supervisor" in chunk and "messages" in chunk["supervisor"]:
                hist = chunk["supervisor"]["messages"]
                last_answer = _extract_last_assistant_text(hist) or last_answer
            # add a lightweight log line
            yield push("✅ update received"), last_answer
        except Exception as e:
            yield push(f"⚠️ parsing chunk error: {e}"), last_answer

    yield push("### ✅ Done"), last_answer


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Multi-Agentic (Gemini) — Gradio", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Multi-Agentic (Gemini) — Supervisor + Vision Agent + Research Agent\n"
            "- Upload ảnh hoặc dán URL\n"
            "- Hỏi câu hỏi (vision) hoặc hỏi paper (research)\n"
            "- Supervisor sẽ route qua agent phù hợp"
        )

        with gr.Row():
            with gr.Column(scale=1):
                upload_img = gr.Image(label="Upload image", type="pil")
                img_url = gr.Textbox(label="...or Image URL / local path", placeholder="https://...jpg / C:\\path\\img.png")
                question = gr.Textbox(label="Question", placeholder="How many dogs are in the image? / Find papers about RoPE...")

                run_btn = gr.Button("Run", variant="primary")

            with gr.Column(scale=1):
                live_log = gr.Markdown(label="Live logs")
                final_answer = gr.Markdown(label="Final answer")

        run_btn.click(
            fn=run_supervisor_stream,
            inputs=[upload_img, img_url, question],
            outputs=[live_log, final_answer],
            api_name="run",
        )

    return demo
