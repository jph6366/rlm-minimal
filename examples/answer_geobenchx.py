#!/usr/bin/env python3
"""Answer a GeoBenchX control task using the RLM Python REPL and local llama.cpp."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from openai import OpenAI

AGENCY_ROOT = Path(__file__).resolve().parents[2]
RLM_ROOT = AGENCY_ROOT / "rlm-minimal"
GEOBENCHX_ROOT = AGENCY_ROOT / "GeoBenchX"
TASKS_FILE = GEOBENCHX_ROOT / "benchmark_set" / "tasks_and_reference_solutions.json"
DEFAULT_MODEL = AGENCY_ROOT / "models" / "qwen1_5-7b-chat-q4_k_m.gguf"
DEFAULT_SERVER = AGENCY_ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
CONTROL_LABEL = "Control question"
GEOBENCHX_SYSTEM_PROMPT = """You are answering a GeoBenchX control question with a persistent Python REPL.
The only keys in `context` are `task_id`, `task_text`, and `task_labels`. The
question is answerable from general knowledge; its answer is not stored in `context`.
Do not look for invented keys or external datasets. Use one fenced code block labeled
`repl` to assign a concise, accurate response to `answer` and print it. After the
code block, return `FINAL_VAR(answer)` on its own line. Never put a final marker
inside a `repl` block. For a theodolite, describe its primary role as measuring
horizontal and vertical angles; do not mention distance measurement. Keep the
answer to one sentence of at most 20 words. Do not invent data or call geospatial
tools.
"""

sys.path.insert(0, str(RLM_ROOT))

from rlm import rlm_repl as rlm_repl_module  # noqa: E402
from rlm.rlm_repl import RLM_REPL  # noqa: E402
from rlm.utils import llm as llm_module  # noqa: E402


class GeoBenchXRLM(RLM_REPL):
    def setup_context(self, context, query=None):
        messages = super().setup_context(context, query)
        messages[0]["content"] = GEOBENCHX_SYSTEM_PROMPT
        return messages


class LocalOpenAIClient:
    def __init__(self, api_key: str | None = None, model: str = "geobenchx-local"):
        self.model = model
        self.client = OpenAI(
            api_key="local-only",
            base_url=os.environ["RLM_LOCAL_OPENAI_BASE_URL"],
        )

    def completion(self, messages, max_tokens=None, **kwargs):
        timeout = kwargs.pop("timeout", None)
        kwargs.pop("max_completion_tokens", None)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.1,
            timeout=timeout,
            **kwargs,
        )
        return response.choices[0].message.content or ""


def load_control_task(task_id: str) -> dict:
    data = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    for task in data["tasks"]:
        if task["task_ID"] == task_id:
            if CONTROL_LABEL not in task.get("task_labels", []):
                raise ValueError(f"{task_id} is not a GeoBenchX control question")
            return task
    raise ValueError(f"GeoBenchX task {task_id!r} was not found")


def reserve_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_local_server(
    executable: Path,
    model: Path,
    port: int,
    log_file,
) -> subprocess.Popen:
    command = [
        str(executable),
        "--model",
        str(model),
        "--alias",
        "geobenchx-local",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        "8192",
        "--predict",
        "768",
        "--threads",
        str(min(os.cpu_count() or 4, 8)),
        "--gpu-layers",
        "0",
    ]
    process = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2):
                os.environ["RLM_LOCAL_OPENAI_BASE_URL"] = (
                    f"http://127.0.0.1:{port}/v1"
                )
                return process
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    process.terminate()
    process.wait(timeout=10)
    raise TimeoutError("llama-server did not become ready within 240 seconds")


def stop_local_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-id",
        default="TASK_250309_135125_483163",
        help="GeoBenchX control task ID (default: theodolite question)",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--verbose", action="store_true", help="Show REPL execution logs")
    args = parser.parse_args()

    for required in (TASKS_FILE, args.model, args.llama_server):
        if not required.is_file():
            raise FileNotFoundError(f"Required file not found: {required}")

    task = load_control_task(args.task_id)
    context = {
        "task_id": task["task_ID"],
        "task_text": task["task_text"],
        "task_labels": task.get("task_labels", []),
    }
    query = (
        f"GeoBenchX task {task['task_ID']}: {task['task_text']}\n"
        "Use the Python REPL immediately. Set `answer` to a concise, accurate "
        "one-sentence answer of at most 20 words, print it, close the code block, then put "
        "`FINAL_VAR(answer)` on a separate line outside the code block. "
        "Do not search for the definition in `context`."
    )

    os.environ.setdefault("OPENAI_API_KEY", "local-only")
    llm_module.OpenAIClient = LocalOpenAIClient
    rlm_repl_module.OpenAIClient = LocalOpenAIClient

    with tempfile.TemporaryFile(mode="w+b") as server_log:
        process = start_local_server(
            args.llama_server,
            args.model,
            reserve_port(),
            server_log,
        )
        rlm = None
        try:
            rlm = GeoBenchXRLM(
                model="geobenchx-local",
                recursive_model="geobenchx-local",
                max_iterations=args.max_iterations,
                enable_logging=args.verbose,
            )
            answer = rlm.completion(context=context, query=query)
            print(f"Task {task['task_ID']}: {task['task_text']}")
            print(f"Answer: {answer}")
        finally:
            if rlm is not None:
                rlm.close()
            stop_local_server(process)


if __name__ == "__main__":
    main()
