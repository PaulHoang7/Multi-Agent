from dotenv import load_dotenv
load_dotenv()

from vagent.ui.gradio_app import build_demo

if __name__ == "__main__":
    demo = build_demo()
    demo.launch(
        share=(__import__("os").environ.get("GRADIO_SHARE", "true").lower() == "true"),
        server_name=__import__("os").environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(__import__("os").environ.get("GRADIO_SERVER_PORT", "7860")),
    )
