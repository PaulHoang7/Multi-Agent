from __future__ import annotations

import re
from typing import Dict, Any, Optional

from PIL import Image

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from vagent.config import GEMINI_MODEL, YOLO_CONF
from vagent.utils.image_io import ensure_image
from vagent.services.llm_gemini import describe_image, answer_about_image
from vagent.services.yolo_service import detect_with_yolo
from vagent.services.arxiv_service import arxiv_search


# ---------- model ----------
def get_agent_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)


# ---------- helpers ----------
_URL_RE = re.compile(r"(https?://\S+)", re.IGNORECASE)

def extract_image_ref(text: str) -> str:
    """
    If text contains an URL, return the first URL.
    Else, treat the whole text as local path.
    """
    text = (text or "").strip()
    m = _URL_RE.search(text)
    if m:
        return m.group(1)
    return text


# ---------- tools ----------
@tool("image_describer", description="Describe an image. Input: image URL or local path.")
def image_describer_tool(text: str) -> str:
    img_ref = extract_image_ref(text)
    img = ensure_image(None, img_ref)
    return describe_image(img)

@tool(
    "detect_and_count_objects",
    description=(
        "YOLO detect+count objects. Input: image URL or local path. "
        "Output: JSON {counting:{}, detections:[{class,confidence,bbox:[x1,y1,x2,y2]}]}."
    ),
)
def detect_and_count_objects_tool(text: str) -> Dict[str, Any]:
    img_ref = extract_image_ref(text)
    img = ensure_image(None, img_ref)
    return detect_with_yolo(img, conf=YOLO_CONF)

@tool(
    "answer_about_image",
    description=(
        "Answer a question about an image. Input format MUST be: 'question ||| image_url_or_path'. "
        "Example: 'How many dogs? ||| https://example.com/a.jpg'"
    ),
)
def answer_about_image_tool(text: str) -> str:
    parts = [p.strip() for p in (text or "").split("|||", 1)]
    if len(parts) != 2:
        return "Invalid input. Use: 'question ||| image_url_or_path'"

    question, img_ref = parts
    img = ensure_image(None, img_ref)
    return answer_about_image(img, question)

@tool("arxiv_search", description="Search arXiv for papers about a topic and return markdown list.")
def arxiv_search_tool(topic: str) -> str:
    return arxiv_search(topic, k=5)


# ---------- graph builder ----------
_supervisor_cached = None

def build_supervisor_graph():
    """
    Returns a compiled supervisor graph (cached).
    """
    global _supervisor_cached
    if _supervisor_cached is not None:
        return _supervisor_cached

    llm = get_agent_llm()

    research_agent = create_react_agent(
        model=llm,
        tools=[arxiv_search_tool],
        prompt=(
            "You are a research agent.\n"
            "- ONLY research tasks.\n"
            "- Use arxiv_search when needed.\n"
            "- Return results in a helpful markdown list.\n"
            "- Do not add extra commentary outside the results."
        ),
        name="research_agent",
    )

    vision_agent = create_react_agent(
        model=llm,
        tools=[image_describer_tool, detect_and_count_objects_tool, answer_about_image_tool],
        prompt=(
            "You are a vision agent.\n"
            "- ONLY visual tasks.\n"
            "- Use tools.\n\n"
            "CRITICAL FORMAT RULE:\n"
            "- If you call answer_about_image, you MUST pass: 'question ||| image_url_or_path'\n"
            "- If you call image_describer or detect_and_count_objects, pass ONLY the image URL/path.\n\n"
            "Return only the final results (no extra chat)."
        ),
        name="vision_agent",
    )

    supervisor = create_supervisor(
        model=llm,
        agents=[research_agent, vision_agent],
        prompt=(
            "You are a supervisor managing two agents:\n"
            "- research_agent: ONLY research tasks\n"
            "- vision_agent: ONLY visual tasks\n\n"
            "RULES:\n"
            "- Delegate to ONE agent at a time.\n"
            "- Do NOT do the work yourself.\n"
            "- When user includes an image, route to vision_agent.\n"
            "- When user asks about papers/research/latest, route to research_agent.\n"
        ),
        add_handoff_back_messages=True,
        output_mode="full_history",
    ).compile()

    _supervisor_cached = supervisor
    return supervisor
