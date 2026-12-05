from __future__ import annotations

import pytest

import rlm.repl as repl_module
from rlm.repl import PythonSession, REPLResult
from rlm.tool_output import PlotArtifact, ToolOutputHandler
from rlm.tools import CodeActToolSuite
from rlm.utils.utils import process_code_execution


class DummySubRLM:
    def __init__(self, model: str):
        self.model = model

    def completion(self, prompt):
        return "print('generated')"


class DummyLogger:
    def log_tool_execution(self, *args):
        pass

    def log_execution(self, *args, **kwargs):
        pass

    def display_last(self):
        pass


def test_tool_suite_runs_bash_in_mounted_dataset_and_generates_code(tmp_path):
    prompts = []
    suite = CodeActToolSuite(
        working_directory=tmp_path,
        code_generator=lambda prompt: prompts.append(prompt) or "print('ok')",
    )
    try:
        result = suite.execute_bash("pwd")
        suite.execute_bash("printf 'aGVsbG8=' | base64 -d > plot.png")
        images = suite.drain_images()
        generated = suite.generate_code("print a confirmation")
    finally:
        suite.close()

    assert str(tmp_path) in result
    assert "exit_code: 0" in result
    assert len(images) == 1
    assert images[0].name == "plot.png"
    assert images[0].data == b"hello"
    assert generated == "print('ok')"
    assert "Generate python code" in prompts[0]
    assert "Do not execute the code" in prompts[0]


def test_python_session_exposes_dataset_path_and_tool_suite(monkeypatch, tmp_path):
    monkeypatch.setattr(repl_module, "Sub_RLM", DummySubRLM)
    session = PythonSession(dataset_path=tmp_path)
    try:
        result = session.evaluate("print(dataset_path)\nexecute_bash('pwd')")
        assert str(tmp_path) in result.stdout
        assert "exit_code: 0" in result.stdout
        assert str(tmp_path) in result.stdout
    finally:
        session.close()


def test_tool_output_handler_replaces_plot_with_vlm_analysis():
    image = PlotArtifact(name="plot.png", data=b"png-bytes")
    calls = []

    class FakeVisionAnalyzer:
        def analyze(self, captured_image, tool_output):
            calls.append((captured_image, tool_output))
            return "A labeled line chart; increase label contrast."

    handler = ToolOutputHandler(FakeVisionAnalyzer())
    output = handler.process("Rows plotted: 12", [image])

    assert "Rows plotted: 12" in output
    assert "A labeled line chart" in output
    assert "increase label contrast" in output
    assert calls == [(image, "Rows plotted: 12")]


def test_plot_analysis_text_is_fed_back_into_repl_messages():
    image = PlotArtifact(name="map.png", data=b"private-image-data")

    class FakeVisionAnalyzer:
        def analyze(self, captured_image, tool_output):
            assert captured_image is image
            return "The map shows the requested values; add a scale bar."

    class FakeREPL:
        language = "python"

        def evaluate(self, code):
            return REPLResult(
                stdout="Map created.",
                stderr="",
                locals={},
                execution_time=0.1,
                images=(image,),
            )

    messages = [{"role": "system", "content": "system"}]
    result = process_code_execution(
        "```repl\nmake_map()\n```",
        messages,
        FakeREPL(),
        DummyLogger(),
        DummyLogger(),
        ToolOutputHandler(FakeVisionAnalyzer()),
    )

    assert "The map shows the requested values" in result[-1]["content"]
    assert "private-image-data" not in result[-1]["content"]


def test_unconfigured_vlm_is_reported_without_sending_image():
    output = ToolOutputHandler().process(
        "Plot complete.",
        [PlotArtifact(name="plot.png", data=b"png-bytes")],
    )

    assert "Vision analysis was not run" in output
    assert "not sent to any provider" in output


def test_python_session_captures_matplotlib_figures(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(repl_module, "Sub_RLM", DummySubRLM)
    session = PythonSession(dataset_path=tmp_path)
    try:
        result = session.evaluate(
            "import matplotlib.pyplot as plt\n"
            "plt.plot([1, 2, 3], [3, 1, 4])"
        )
    finally:
        session.close()

    assert result.images
    assert result.images[0].name.startswith("matplotlib-figure-")
    assert result.images[0].media_type == "image/png"
    assert result.images[0].data.startswith(b"\x89PNG")
