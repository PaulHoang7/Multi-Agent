import os

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo11x.pt")
YOLO_CONF = float(os.getenv("YOLO_CONF", "0.25"))

GRADIO_SHARE = os.getenv("GRADIO_SHARE", "true").lower() == "true"
GRADIO_SERVER_NAME = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
GRADIO_SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
