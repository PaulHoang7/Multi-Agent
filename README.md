# Multi-Agentic (Gemini) — Vision + Research + Supervisor (LangGraph) + Gradio

## Features
- **vision_agent**: describe image, detect+count objects (YOLO), answer questions about images
- **research_agent**: arXiv paper search
- **supervisor** (LangGraph Supervisor): routes tasks to the correct agent (one at a time)
- **Gradio UI**: upload image or paste URL, ask questions, see streaming logs

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# put GOOGLE_API_KEY into .env

python app.py
