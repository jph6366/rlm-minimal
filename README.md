# Recursive Language Models (minimal version) 

[Link to the official RLM codebase](https://github.com/alexzhang13/rlm)

[Link to the paper](https://arxiv.org/abs/2512.24601v1)

[Link to the original blogpost 📝](https://alexzhang13.github.io/blog/2025/rlm/)

I received a lot of requests to put out a notebook or gist version of the codebase I've been using. Sadly it's a bit entangled with a bunch of random state, cost, and code execution tracking logic that I want to clean up while I run other experiments. In the meantime, I've re-written a simpler version of what I'm using so people can get started building on top and writing their own RLM implementations. Happy hacking!

![teaser](media/rlm.png)

I've provided a basic, minimal implementation of a recursive language model (RLM) with a REPL environment for OpenAI clients. Like the blogpost, we only implement recursive sub-calls with `depth=1` inside the RLM environment. Enabling further depths is as simple as replacing the `Sub_RLM` class with the `RLM_REPL` class, but you may need to finagle the `exec`-based REPL environments to work better here (because now your sub-RLMs have their own REPL environments!).

In this stripped implementation, we exclude a lot of the logging, cost tracking, prompting, and REPL execution details of the experiments run in the blogpost. It's relatively easy to modify and build on top of this code to reproduce those results, but it's currently harder to go from my full codebase to supporting any new functionality.

## Basic Example
We have all the basic dependencies in `requirements.txt`, although none are really necessary if you change your implementation (`openai` for LM API calls, `dotenv` for .env loading, and `rich` for logging).

In `main.py`, we have a basic needle-in-the-haystack (NIAH) example that embeds a random number inside ~1M lines of random words, and asks the model to go find it. It's a silly Hello World type example to emphasize that `RLM.completion()` calls are meant to replace `LM.completion()` calls.

## Code Structure
In the `rlm/` folder, the two main files are `rlm_repl.py` and `repl.py`. 
* `rlm_repl.py` offers a basic implementation of an RLM using a REPL environment in the `RLM_REPL` class. The `completion()` function gets called when we query an RLM.
* `repl.py` is a simple `exec`-based implementation of a REPL environment that adds an LM sub-call function. To make the system truly recursive beyond `depth=1`, you can replace the `Sub_RLM` class with `RLM_REPL` (they all inherit from the `RLM` base class).

## Persistent REPL Sessions

`RLM_REPL` keeps its Python REPL state across completion calls on the same instance. Each call updates the `context` variable while retaining other REPL variables. Call `reset()` to clear session state and `close()` to release the session resources.

An alternate Julia REPL can be supplied through the `JuliaMCPSession` adapter, which communicates with the `julia-mcp` stdio server:

```python
from rlm import JuliaMCPSession
from rlm.rlm_repl import RLM_REPL

session = JuliaMCPSession(
    command="uv",
    args=("--directory", "/path/to/julia-mcp", "run", "python", "server.py"),
    env_path="/path/to/julia-project",
)
rlm = RLM_REPL(repl_session=session)
try:
    print(rlm.completion(context="...", query="..."))
finally:
    rlm.close()
```

Julia sessions use Julia syntax in `repl` code blocks and do not currently provide the recursive `llm_query` helper. Both execution backends run code with the privileges of their host process; they are not security sandboxes.

## Dataset-mounted CodeAct workflow

The Python `RLM_REPL` exposes a mounted dataset path and two code-action helpers in
its persistent REPL: `execute_bash(command, timeout_seconds=30)` runs a shell
command with the dataset directory as its working directory, and
`generate_code(instruction, language="python")` asks the recursive model for code
without executing it. The model can call these helpers from ordinary `repl` code
blocks; the resulting stdout/stderr is returned to the next agent step.

Matplotlib figures left open at the end of a REPL cell and image files newly written
directly into the dataset directory by `execute_bash` are passed through a
`ToolOutputHandler`. To enable plot review with OpenAI explicitly:

```python
from rlm import OpenAIVisionAnalyzer, ToolOutputHandler
from rlm.rlm_repl import RLM_REPL

vision = OpenAIVisionAnalyzer(model="gpt-4o-mini")
rlm = RLM_REPL(
    dataset_path="/mnt/data/my-dataset",
    tool_output_handler=ToolOutputHandler(vision),
)
try:
    answer = rlm.completion(
        context={"request": "Compare the measured values."},
        query="Analyze the mounted dataset and summarize the result.",
    )
    print(answer)
finally:
    rlm.close()
```

The VLM receives plot images and a bounded excerpt of the tool output only when an
analyzer is explicitly configured. Without one, the agent receives a visible note
that plot analysis was skipped and that the image was not sent to a provider. A
custom local or hosted VLM can be supplied by implementing `VisionAnalyzer`.

The REPL and shell tools execute with the host process's privileges. A dataset path
sets the tools' working directory; it is not a security sandbox.

## Benchmark task examples

The GeoAnalystBench and GABench examples answer task 9, the Rondônia
deforestation-rate task. The KramaBench example answers
`environment-easy-1`, calculating the percentage of 2013 Massachusetts beach
samples marked with a bacterial `Violation`. The Python variants execute and
verify the analysis inside the RLM Python REPL, then use the RLM completion to
summarize the result; Julia versions run the corresponding analysis in the
Julia REPL. The geospatial examples assign WGS84 only when a source CRS is
missing, project to an estimated metric UTM CRS, and repair invalid polygon
geometry before calculating area and intersections.

Run the Python REPL versions:

```bash
python examples/answer_geoanalystbench.py
python examples/answer_gabench.py
python examples/answer_kramabench.py
python examples/answer_earthbench_v2.py --task-id 101
```

Run the Julia REPL versions (requires `uv`, Julia, and the `julia-mcp` checkout):

```bash
python examples/answer_geoanalystbench_julia.py
python examples/answer_gabench_julia.py
python examples/answer_kramabench_julia.py
```

The GeoAnalystBench, GABench, and KramaBench examples use the local `llama.cpp`
server and default GGUF model at
`../models/qwen1_5-7b-chat-q4_k_m.gguf` (relative to this checkout) by default;
they do not send requests to OpenAI. The OpenAI client library is used only for
the local server's compatible HTTP API. Select another local GGUF model with
`--model`, for example `--model ../models/your-model.gguf`, and select the
server executable with `--llama-server`. Set `--output-dir` to choose where
benchmark results are written. Benchmark files stored as Git LFS
pointers are downloaded on demand into `~/.cache/rlm-minimal-benchmark-assets`
and checked against their recorded size and SHA-256. The Julia variants use the
persistent project `~/.julia/environments/rlm-benchmark` by default; verified
Julia dependencies may be added to that project when needed. The KramaBench
Julia example uses `CSV.jl`, adding it to the project if it is not already
available. Each example writes its result CSV under a benchmark-specific
directory in `~/.cache/rlm-minimal-benchmark-results`; the Earth-Bench-V2
example writes `answer.json` there.

The Earth-Bench-V2 example downloads only the selected task's files from the
[Hugging Face dataset](https://huggingface.co/datasets/LvZTTTT/Earth-Bench-V2),
not the full 15.1 GB snapshot. It defaults to task 101, supports task IDs 1–248,
limits downloads to 512 MiB unless `--max-data-mb` is raised, and compares the
RLM's final choice to the published answer annotation after the model responds.
This text-model workflow does not support RGB-perception tasks; those require an
image-capable adapter and fail with an explicit message. GeoTIFF tasks require
`rasterio` or GDAL's `osgeo` bindings in the Python
environment running the REPL. The dataset is licensed CC BY-NC 4.0; this
example is for non-commercial research and prototyping and is not a full
Instruction Following / Autonomous Planning benchmark evaluation.

The other geospatial benchmarks test different capabilities. The
[showkeyjar/earth-bench](https://github.com/showkeyjar/earth-bench) project is
an environmental-risk decision benchmark, rather than a remote-sensing file
analysis suite. [GeoAgentEval](https://github.com/hsd2514/geoagenteval) is a
complementary PostGIS tool-use benchmark with Docker-managed sandboxes and
programmatic artifact verification; integrating it requires an adapter for its
`GeoAgentAdapter` contract, not just adding its tasks to this REPL example.

The functionality for parsing and handling base LLM clients are all in `rlm/utils/`. We also add example prompts here.

> The `rlm/logger/` folder mainly contains optional logging utilities used by the RLM REPL implementation. If you want to enable colorful or enhanced logging outputs, you may need to install the [`rich`](https://github.com/Textualize/rich) library as a dependency.
```
pip install rich
```

When you run your code, you'll see something like this:

![Example logging output using `rich`](media/rich.png)
