import os
import shutil
from pathlib import Path

import pytest

import rlm.repl as repl_module
import rlm.rlm_repl as rlm_repl_module
from rlm.julia_mcp import JuliaMCPSession
from rlm.repl import PythonSession
from rlm.rlm_repl import RLM_REPL


class DummySubRLM:
    def __init__(self, model: str):
        self.model = model

    def completion(self, prompt):
        return "unused"


@pytest.fixture
def python_session(monkeypatch):
    monkeypatch.setattr(repl_module, "Sub_RLM", DummySubRLM)
    session = PythonSession()
    yield session
    session.close()


def test_python_session_persists_values_and_refreshes_context(python_session):
    python_session.evaluate("count = 40")
    python_session.evaluate("count += 2")
    assert python_session.get_variable("count") == "42"

    python_session.set_context(None, "second request")
    assert python_session.get_variable("context") == "second request"
    assert python_session.get_variable("count") == "42"


def test_python_session_reset_clears_variables(python_session):
    python_session.evaluate("answer = 42")
    python_session.reset()

    with pytest.raises(KeyError):
        python_session.get_variable("answer")


def test_python_session_close_removes_temp_directory(python_session):
    temp_dir = python_session.temp_dir
    python_session.close()
    assert not os.path.exists(temp_dir)
    with pytest.raises(RuntimeError, match="closed"):
        python_session.evaluate("1 + 1")


def test_rlm_reuses_session_across_completions(
    python_session,
    monkeypatch,
):
    class DummyLLM:
        def __init__(self, *args):
            pass

    monkeypatch.setattr(rlm_repl_module, "OpenAIClient", DummyLLM)
    rlm = RLM_REPL(repl_session=python_session)
    rlm.setup_context("first context")
    python_session.evaluate("retained = 42")

    rlm.setup_context("second context")

    assert rlm.repl_env is python_session
    assert python_session.get_variable("context") == "second context"
    assert python_session.get_variable("retained") == "42"
    rlm.close()


def test_rlm_binds_root_model_for_sub_rlm_calls(python_session, monkeypatch):
    class DummyLLM:
        def __init__(self, *args):
            pass

        def completion(self, messages):
            return f"sub-answer:{messages[-1]['content']}"

    monkeypatch.setattr(rlm_repl_module, "OpenAIClient", DummyLLM)
    rlm = RLM_REPL(repl_session=python_session)
    try:
        assert python_session.evaluate(
            'print(llm_query("selected excerpt"))'
        ).stdout == "sub-answer:selected excerpt\n"
        rlm.reset()
        assert python_session.evaluate(
            'print(llm_query("after reset"))'
        ).stdout == "sub-answer:after reset\n"
    finally:
        rlm.close()


@pytest.mark.skipif(
    shutil.which("julia") is None or shutil.which("uv") is None,
    reason="Julia and uv are required for the Julia MCP integration test",
)
def test_julia_sub_rlm_callback_survives_reset(monkeypatch):
    mcp_root = Path(__file__).resolve().parents[2] / "julia-mcp"
    if not (mcp_root / "server.py").is_file():
        pytest.skip("julia-mcp checkout is unavailable")

    session = JuliaMCPSession(
        command=shutil.which("uv") or "uv",
        args=("run", "--directory", str(mcp_root), "python", "server.py"),
        cwd=str(mcp_root),
        timeout=90,
    )
    prompts = []

    class DummyLLM:
        def __init__(self, *args):
            pass

        def completion(self, messages):
            prompt = messages[-1]["content"]
            prompts.append(prompt)
            return f"sub-answer:{prompt}"

    monkeypatch.setattr(rlm_repl_module, "OpenAIClient", DummyLLM)
    rlm = None
    try:
        session.evaluate('llm_query(prompt) = "old:" * string(prompt)')
        rlm = RLM_REPL(repl_session=session)
        assert session.evaluate(
            'print(llm_query("selected excerpt"))'
        ).stdout == "sub-answer:selected excerpt"
        rlm.reset()
        assert session.evaluate(
            'print(llm_query("after reset"))'
        ).stdout == "sub-answer:after reset"
    finally:
        if rlm is None:
            session.close()
        else:
            rlm.close()

    assert prompts == ["selected excerpt", "after reset"]
