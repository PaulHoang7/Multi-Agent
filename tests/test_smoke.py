def test_imports():
    from vagent.config import GEMINI_MODEL
    from vagent.ui.gradio_app import build_demo
    from vagent.agents.runner import build_supervisor_graph

    assert GEMINI_MODEL
    assert callable(build_demo)
    assert callable(build_supervisor_graph)
