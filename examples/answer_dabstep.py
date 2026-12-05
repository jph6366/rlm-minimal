#!/usr/bin/env python3
"""Answer one DABStep task with the RLM Python REPL and a local llama.cpp model."""

from __future__ import annotations

import argparse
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
GDS_ROOT = AGENCY_ROOT / "gds-harness"
DEFAULT_MODEL = AGENCY_ROOT / "models" / "qwen1_5-7b-chat-q4_k_m.gguf"
DEFAULT_SERVER = AGENCY_ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
CONTEXT_URL = "https://huggingface.co/datasets/adyen/DABstep/resolve/main/data/context"
DABSTEP_TASK_ID = "30"
DABSTEP_SYSTEM_PROMPT = """You are solving a DABStep data task with a persistent Python REPL.
The `context` variable is a dictionary containing `task`, `file_path`, `data_files`,
and `payments_data_dictionary`. Use those exact keys and the real data dictionary;
do not invent filenames, columns, or helper functions. Use fenced code blocks labeled
`repl`, print intermediate results, and return the final answer with `FINAL(...)` or
`FINAL_VAR(variable_name)` after the code block. Never put a final marker inside a
`repl` block. For task 30, assign the comparison result to `answer`, close the code
block, then write `FINAL_VAR(answer)` on a separate line. Do not recompute or rename
the result in a later turn.
For task 30, the CSV columns are `year`, `shopper_interaction`, and
`has_fraudulent_dispute`; in-store transactions are labeled `POS`.
"""

sys.path.insert(0, str(RLM_ROOT))
sys.path.insert(0, str(GDS_ROOT))

from tasks import DABstep  # noqa: E402
from rlm import rlm_repl as rlm_repl_module  # noqa: E402
from rlm.rlm_repl import RLM_REPL  # noqa: E402
from rlm.utils import llm as llm_module  # noqa: E402


class DABStepRLM(RLM_REPL):
    def setup_context(self, context, query=None):
        messages = super().setup_context(context, query)
        messages[0]["content"] = DABSTEP_SYSTEM_PROMPT
        return messages


class LocalOpenAIClient:
    def __init__(self, api_key: str | None = None, model: str = "dabstep-local"):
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


def load_task(task_id: str) -> dict:
    os.environ.setdefault("CACHE_DIR", str(GDS_ROOT / ".cache"))
    dataset = DABstep(split="tasks")
    for row in dataset:
        if str(row["task_id"]) == task_id:
            return row
    raise ValueError(f"DABStep task_id {task_id!r} was not found")


def cache_download(filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / filename
    if destination.is_file():
        return destination

    url = f"{CONTEXT_URL}/{filename}"
    request = urllib.request.Request(url, headers={"User-Agent": "rlm-dabstep-runner"})
    with urllib.request.urlopen(request, timeout=60) as response:
        with tempfile.NamedTemporaryFile(
            dir=cache_dir, prefix=f".{filename}.", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            while chunk := response.read(1024 * 1024):
                temporary.write(chunk)
    temporary_path.replace(destination)
    return destination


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
        "dabstep-local",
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
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--verbose", action="store_true", help="Show REPL execution logs")
    args = parser.parse_args()

    for required in (args.model, args.llama_server):
        if not required.is_file():
            raise FileNotFoundError(f"Required file not found: {required}")

    task = load_task(DABSTEP_TASK_ID)
    cache_dir = GDS_ROOT / ".cache" / "dabstep-context"
    payments_path = cache_download("payments.csv", cache_dir)
    readme_path = cache_download("payments-readme.md", cache_dir)
    context = {
        "task": {
            "task_id": task["task_id"],
            "question": task["question"],
            "guidelines": task["guidelines"],
        },
        "file_path": str(payments_path),
        "data_files": {"payments_csv": str(payments_path)},
        "payments_data_dictionary": readme_path.read_text(encoding="utf-8"),
    }
    query = (
        f"Answer DABStep task {task['task_id']}: {task['question']}\n\n"
        f"Output requirements: {task['guidelines']}\n\n"
        "Use the Python REPL to inspect the supplied data file and calculate the "
        "answer. Do not guess or fabricate values."
    )
    if str(task["task_id"]) == "30":
        query += (
            "\nIn the REPL, read `context['file_path']` with pandas. Filter rows to "
            "`year == 2023`, group by `shopper_interaction`, and compute the mean "
            "of `has_fraudulent_dispute`. Print the rates for `Ecommerce` and `POS`, "
            "set `answer` to `Yes` or `No` based on whether Ecommerce is higher, "
            "close the code block, then put `FINAL_VAR(answer)` on a separate line "
            "outside the code block."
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
            rlm = DABStepRLM(
                model="dabstep-local",
                recursive_model="dabstep-local",
                max_iterations=args.max_iterations,
                enable_logging=args.verbose,
            )
            answer = rlm.completion(context=context, query=query)
            print(f"\nTask {task['task_id']}: {task['question']}")
            print(f"Answer: {answer}")
        finally:
            if rlm is not None:
                rlm.close()
            stop_local_server(process)


if __name__ == "__main__":
    main()
