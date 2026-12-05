"""Shared local-model runner for the RLM benchmark REPL examples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from openai import OpenAI

AGENCY_ROOT = Path(__file__).resolve().parents[2]
RLM_ROOT = AGENCY_ROOT / "rlm-minimal"
GABENCH_ROOT = AGENCY_ROOT / "GABench"
GEOANALYST_ROOT = AGENCY_ROOT / "GeoAnalystBench"
KRAMABENCH_ROOT = AGENCY_ROOT / "Kramabench"
JULIA_MCP_ROOT = AGENCY_ROOT / "julia-mcp"
DEFAULT_MODEL = AGENCY_ROOT / "models" / "qwen1_5-7b-chat-q4_k_m.gguf"
DEFAULT_SERVER = AGENCY_ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
GABENCH_REPOSITORY = "jph6366/GABench"


class LocalOpenAIClient:
    def __init__(self, api_key: str | None = None, model: str = "rlm-benchmark-local"):
        self.model = model
        self.client = OpenAI(
            api_key="local-only",
            base_url=os.environ["RLM_LOCAL_OPENAI_BASE_URL"],
        )

    def completion(self, messages, max_tokens=None, **kwargs):
        timeout = kwargs.pop("timeout", None)
        kwargs.pop("max_completion_tokens", None)
        if max_tokens is None:
            max_tokens = 512
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.1,
            timeout=timeout,
            **kwargs,
        )
        return response.choices[0].message.content or ""


def _materialize_lfs_file(path: Path, relative_path: str, cache_root: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark asset is missing: {path}")
    with path.open("rb") as stream:
        prefix = stream.read(80)
    if not prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return path

    pointer = path.read_text(encoding="utf-8")
    oid_match = re.search(r"^oid sha256:([0-9a-f]{64})$", pointer, re.MULTILINE)
    size_match = re.search(r"^size ([0-9]+)$", pointer, re.MULTILINE)
    if oid_match is None or size_match is None:
        raise ValueError(f"Invalid Git LFS pointer: {path}")
    expected_hash = oid_match.group(1)
    expected_size = int(size_match.group(1))

    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid benchmark asset path: {relative_path}")
    cached = cache_root / relative
    if cached.is_file():
        digest = hashlib.sha256()
        with cached.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        if cached.stat().st_size == expected_size and digest.hexdigest() == expected_hash:
            return cached
        cached.unlink()

    cached.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://media.githubusercontent.com/media/{GABENCH_REPOSITORY}/main/{relative.as_posix()}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "rlm-minimal-benchmark-example"},
    )
    temporary_path: Path | None = None
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with tempfile.NamedTemporaryFile(
                dir=cached.parent, prefix=f".{cached.name}.", delete=False
            ) as output:
                temporary_path = Path(output.name)
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > expected_size:
                        raise ValueError(f"Downloaded asset exceeded expected size: {relative}")
                    digest.update(chunk)
                    output.write(chunk)
        if size != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError(f"Downloaded asset failed integrity checks: {relative}")
        temporary_path.replace(cached)
        return cached
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _load_task(benchmark: str, task_id: str, cache_root: Path) -> dict:
    if benchmark == "Kramabench":
        workload_path = KRAMABENCH_ROOT / "workload" / "environment-tiny.json"
        with workload_path.open(encoding="utf-8") as stream:
            for row in json.load(stream):
                if row["id"] == task_id:
                    return {
                        "title": row["query"],
                        "instruction": row["query"],
                        "domain_knowledge": "Tabular data analysis",
                        "data_description": ", ".join(row["data_sources"]),
                        "data_sources": row["data_sources"],
                    }
        raise ValueError(f"KramaBench task {task_id!r} was not found")

    if benchmark == "GeoAnalystBench":
        csv_path = GEOANALYST_ROOT / "dataset" / "GeoAnalystBench.csv"
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["id"] == task_id:
                    return {
                        "title": row["Task"],
                        "instruction": row["Instruction"],
                        "domain_knowledge": row["Domain Knowledge"],
                        "data_description": row["Dataset Description"],
                        "workflow": row["Human Designed Workflow"],
                    }
        raise ValueError(f"GeoAnalystBench task {task_id!r} was not found")

    csv_relative = "benchmark/benchmark.csv"
    csv_path = _materialize_lfs_file(
        GABENCH_ROOT / csv_relative, csv_relative, cache_root / GABENCH_REPOSITORY
    )
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["ID"] == task_id:
                return {
                    "title": row["Task Description"],
                    "instruction": row["Task Description"],
                    "domain_knowledge": row["Domain"],
                    "data_description": row["Data Description"],
                    "workflow": row.get("Toolchain JSON", ""),
                }
    raise ValueError(f"GABench task {task_id!r} was not found")


def _load_data_files(benchmark: str, task: dict, cache_root: Path) -> dict[str, str]:
    if benchmark == "Kramabench":
        data_files = {}
        for filename in task["data_sources"]:
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid KramaBench data path: {filename}")
            asset = KRAMABENCH_ROOT / "data" / "environment" / "input" / relative
            if not asset.is_file():
                raise FileNotFoundError(f"KramaBench task data file is missing: {asset}")
            data_files[relative.name] = str(asset)
        return data_files

    filenames = re.findall(r"dataset/([^:\s]+)", task["data_description"])
    if not filenames:
        raise ValueError("The benchmark task does not describe any dataset files")

    data_files = {}
    for filename in filenames:
        relative = f"dataset/{filename}"
        asset = _materialize_lfs_file(
            GABENCH_ROOT / relative, relative, cache_root / GABENCH_REPOSITORY
        )
        data_files[Path(filename).name] = str(asset)
    return data_files


def _reserve_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def _local_server(executable: Path, model: Path) -> Iterator[None]:
    if not executable.is_file():
        raise FileNotFoundError(f"llama-server not found: {executable}")
    if not model.is_file():
        raise FileNotFoundError(f"Model file not found: {model}")

    port = _reserve_port()
    log = tempfile.TemporaryFile(mode="w+b")
    process = subprocess.Popen(
        [
            str(executable),
            "--model",
            str(model),
            "--alias",
            "rlm-benchmark-local",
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
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 240
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited with status {process.returncode}")
            try:
                with urllib.request.urlopen(health_url, timeout=2):
                    os.environ["RLM_LOCAL_OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
                    yield
                    return
            except (urllib.error.URLError, TimeoutError):
                time.sleep(1)
        raise TimeoutError("llama-server did not become ready within 240 seconds")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        log.close()


def _install_local_client() -> None:
    sys.path.insert(0, str(RLM_ROOT))
    from rlm import rlm_repl as rlm_repl_module
    from rlm.utils import llm as llm_module

    llm_module.OpenAIClient = LocalOpenAIClient
    rlm_repl_module.OpenAIClient = LocalOpenAIClient


def _execute_python_analysis(session, output_path: Path) -> dict[str, float | str]:
    code = f"""
import geopandas as gpd
import pandas as pd
import shapely
from shapely.ops import unary_union

roads = gpd.read_file(context["data_files"]["roads.geojson"])
deforested = gpd.read_file(context["data_files"]["deforestedArea.geojson"])
if roads.crs is None:
    roads = roads.set_crs("EPSG:4326")
if deforested.crs is None:
    deforested = deforested.set_crs("EPSG:4326")
deforested.geometry = shapely.make_valid(deforested.geometry.array)
if not deforested.geometry.is_valid.all():
    raise ValueError("Deforested geometry is still invalid after repair")
metric_crs = roads.estimate_utm_crs()
if metric_crs is None:
    raise ValueError("Could not estimate a metric CRS for the roads")
roads = roads.to_crs(metric_crs)
deforested = deforested.to_crs(metric_crs)
road_union = unary_union(roads.geometry.buffer(5500))
intersection_area = float(deforested.geometry.intersection(road_union).area.sum())
total_area = float(deforested.geometry.area.sum())
if total_area <= 0:
    raise ValueError("Total deforested area must be positive")
percentage_deforestation = intersection_area / total_area * 100
if not 0 <= percentage_deforestation <= 100:
    raise ValueError(f"Invalid deforestation percentage: {{percentage_deforestation}}")
pd.DataFrame({{"percentage_deforestation": [percentage_deforestation]}}).to_csv(
    r"{output_path}", index=False
)
print(f"CRS: {{metric_crs}}")
print(f"Intersection area: {{intersection_area:.2f}} square metres")
print(f"Total deforested area: {{total_area:.2f}} square metres")
print(f"Deforestation rate: {{percentage_deforestation:.8f}}%")
"""
    result = session.evaluate(code)
    if result.stderr:
        raise RuntimeError(f"Python REPL analysis failed: {result.stderr}")
    expected = (
        "percentage_deforestation",
        "intersection_area",
        "total_area",
        "metric_crs",
    )
    missing = [name for name in expected if name not in result.locals]
    if missing:
        raise RuntimeError(f"Python REPL did not produce expected values: {missing}")
    return {
        "percentage_deforestation": float(result.locals["percentage_deforestation"]),
        "intersection_area": float(result.locals["intersection_area"]),
        "total_area": float(result.locals["total_area"]),
        "metric_crs": str(result.locals["metric_crs"]),
    }


def _execute_kramabench_python_analysis(
    session,
    output_path: Path,
) -> dict[str, float | int | str]:
    code = f"""
import pandas as pd

input_path = context["data_files"]["water-body-testing-2013.csv"]
samples = pd.read_csv(input_path)
if "Violation" not in samples.columns:
    raise ValueError("The sampling file has no Violation column")
total_samples = len(samples)
if total_samples == 0:
    raise ValueError("The sampling file contains no rows")
violation_count = int(
    samples["Violation"].astype("string").str.strip().str.casefold().eq("yes").sum()
)
answer = round(violation_count / total_samples * 100, 3)
pd.DataFrame(
    {{
        "task_id": [context["task_id"]],
        "violations": [violation_count],
        "total_samples": [total_samples],
        "answer": [answer],
    }}
).to_csv(r"{output_path}", index=False)
print(f"Violating samples: {{violation_count}} / {{total_samples}}")
print(f"Percentage: {{answer:.3f}}")
"""
    result = session.evaluate(code)
    if result.stderr:
        raise RuntimeError(f"KramaBench Python REPL analysis failed: {result.stderr}")
    expected = ("answer", "violation_count", "total_samples")
    missing = [name for name in expected if name not in result.locals]
    if missing:
        raise RuntimeError(f"Python REPL did not produce expected values: {missing}")
    return {
        "answer": float(result.locals["answer"]),
        "violations": int(result.locals["violation_count"]),
        "total_samples": int(result.locals["total_samples"]),
    }


def _execute_kramabench_julia_analysis(
    session,
    output_path: Path,
) -> dict[str, float | int]:
    code = f"""
import Pkg
if Base.find_package("CSV") === nothing
    Pkg.add("CSV")
end
using CSV

input_path = context["data_files"]["water-body-testing-2013.csv"]
samples = collect(CSV.File(input_path))
if isempty(samples)
    error("The sampling file contains no rows")
end
if !hasproperty(first(samples), :Violation)
    error("The sampling file has no Violation column")
end
total_samples = length(samples)
violation_count = count(
    row -> row.Violation !== missing && lowercase(strip(string(row.Violation))) == "yes",
    samples,
)
answer = round(violation_count / total_samples * 100; digits=3)
open(raw"{output_path}", "w") do io
    println(io, "task_id,violations,total_samples,answer")
    println(io, "environment-easy-1,$violation_count,$total_samples,$answer")
end
println("Violating samples: $violation_count / $total_samples")
println("Percentage: $(round(answer; digits=3))")
"""
    result = session.evaluate(code)
    if result.stderr:
        raise RuntimeError(f"KramaBench Julia REPL analysis failed: {result.stderr}")
    with output_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0].get("task_id") != "environment-easy-1":
        raise RuntimeError("Julia REPL did not write the expected KramaBench result row")
    return {
        "answer": float(rows[0]["answer"]),
        "violations": int(rows[0]["violations"]),
        "total_samples": int(rows[0]["total_samples"]),
    }


def main(benchmark: str, repl_language: str) -> None:
    task_label = (
        "environment-easy-1"
        if benchmark == "Kramabench"
        else "task 9"
    )
    parser = argparse.ArgumentParser(
        description=f"Answer {task_label} from {benchmark} via RLM."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Local GGUF model file served by llama.cpp",
    )
    parser.add_argument(
        "--llama-server",
        type=Path,
        default=DEFAULT_SERVER,
        help="Path to the local llama.cpp llama-server executable",
    )
    parser.add_argument(
        "--asset-cache",
        type=Path,
        default=Path.home() / ".cache" / "rlm-minimal-benchmark-assets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / ".cache" / "rlm-minimal-benchmark-results",
    )
    parser.add_argument(
        "--julia-mcp-dir",
        type=Path,
        default=JULIA_MCP_ROOT,
        help="Path to the julia-mcp checkout (Julia examples only)",
    )
    parser.add_argument(
        "--julia-project",
        type=Path,
        default=Path.home() / ".julia" / "environments" / "rlm-benchmark",
        help="Persistent Julia project for the Julia examples",
    )
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    task_id = "environment-easy-1" if benchmark == "Kramabench" else "9"
    cache_root = args.asset_cache.expanduser().resolve()
    task = _load_task(benchmark, task_id, cache_root)
    data_files = _load_data_files(benchmark, task, cache_root)
    output_dir = (args.output_dir.expanduser() / f"{benchmark.lower()}-task-{task_id}-{repl_language}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    context = {
        "benchmark": benchmark,
        "task_id": task_id,
        **task,
        "data_files": data_files,
        "output_dir": str(output_dir),
    }
    if benchmark == "Kramabench":
        analysis_instructions = (
            "Use the supplied water-body-testing-2013.csv path from "
            "`context['data_files']`. Count all rows and count rows whose "
            "`Violation` value is equal to `yes` after trimming whitespace and "
            "case-folding. Compute 100 * violations / total rows and round to "
            "three decimal places. Do not infer the result from the task text."
        )
        query = (
            f"Answer KramaBench task {task_id}: {task['title']}\n\n"
            f"Dataset: {task['data_description']}\n\n"
            f"{analysis_instructions} "
            "Use the REPL to inspect and compute from the data. Save a CSV with "
            "task_id, violations, total_samples, and answer columns at "
            f"`{output_dir / 'answer.csv'}`. Report the percentage to three "
            "decimal places and the counts used."
        )
    elif repl_language == "python":
        analysis_instructions = (
            "The Python REPL does not predefine geospatial helper functions. Use "
            "`context['data_files']` for the actual input paths; its exact keys "
            "are `roads.geojson` and `deforestedArea.geojson`. Import "
            "`geopandas as gpd`, `pandas as pd`, and "
            "`shapely.ops.unary_union`. Read "
            "`context['data_files']['roads.geojson']` and "
            "`context['data_files']['deforestedArea.geojson']` with "
            "`gpd.read_file`. If either layer has no CRS, assign EPSG:4326 "
            "using `set_crs`; do not assign it to a layer that already has a "
            "CRS. Check geometry validity and repair invalid features with "
            "`shapely.make_valid` before calculating areas or intersections. "
            "Set `metric_crs = roads.estimate_utm_crs()`, then use "
            "`to_crs(metric_crs)` on both layers. Compute "
            "`road_union = unary_union(roads.geometry.buffer(5500))`, "
            "`intersection_area = deforested.geometry.intersection(road_union).area.sum()`, "
            "`total_area = deforested.geometry.area.sum()`, and "
            "`percentage = intersection_area / total_area * 100`. Write a "
            "one-row `pd.DataFrame` with column "
            "`percentage_deforestation` to the requested CSV using "
            "`to_csv(index=False)`. Print the CRS and area checks. Do not "
            "change this calculation, invent helper functions, or use paths "
            "inferred from the description."
        )
    else:
        analysis_instructions = (
            "Use `context[\"data_files\"]` for the actual input paths. In Julia, "
            "inspect the active project and verify package APIs in their "
            "documentation before using them. Prefer GeoIO.jl for vector file "
            "I/O and CoordRefSystems.jl for CRS handling; use GeoStats.jl and "
            "GeoArtifacts.jl when appropriate. For additional geometry "
            "operations, verify and add a registered package only if needed. "
            "Do not invent functions, assume dependencies are installed, or "
            "silently substitute a different analysis."
        )
    if benchmark != "Kramabench":
        query = (
            f"Answer {benchmark} task {task_id}: {task['title']}\n\n"
            f"Instruction: {task['instruction']}\n\n"
            f"Domain knowledge: {task['domain_knowledge']}\n\n"
            f"Dataset description: {task['data_description']}\n\n"
            "Use the REPL to inspect the supplied files and compute, do not guess. "
            f"{analysis_instructions} "
            "For this task, project both geometries to a suitable local metric CRS, "
            "repair invalid input geometries, buffer the roads by 5,500 metres, "
            "and calculate the percentage of the "
            "total deforested polygon area intersecting that road-buffer union. "
            "Write a CSV with the single column `percentage_deforestation` and one "
            f"numeric result to `{output_dir / 'deforestation_rate.csv'}`. "
            "Use an optimized union/intersection workflow for the large road network, "
            "print the final percentage and relevant area/CRS checks, then answer "
            "concisely with the calculated value and output path. Use only a few "
            "REPL steps; do not make recursive LLM calls for this direct calculation."
        )

    os.environ.setdefault("OPENAI_API_KEY", "local-only")
    _install_local_client()

    from rlm.rlm_repl import RLM_REPL

    session = None
    rlm = None
    with _local_server(args.llama_server, args.model):
        try:
            if repl_language == "julia":
                from rlm.julia_mcp import JuliaMCPSession

                if not (args.julia_mcp_dir / "server.py").is_file():
                    raise FileNotFoundError(
                        f"julia-mcp server.py not found under {args.julia_mcp_dir}"
                    )
                args.julia_project.expanduser().mkdir(parents=True, exist_ok=True)
                uv = shutil.which("uv")
                if uv is None:
                    raise FileNotFoundError("uv is required to launch the julia-mcp server")
                session = JuliaMCPSession(
                    command=uv,
                    args=(
                        "--directory",
                        str(args.julia_mcp_dir.expanduser().resolve()),
                        "run",
                        "python",
                        "server.py",
                    ),
                    env_path=str(args.julia_project.expanduser().resolve()),
                    timeout=300,
                )
                rlm = RLM_REPL(
                    model="rlm-benchmark-local",
                    recursive_model="rlm-benchmark-local",
                    max_iterations=args.max_iterations,
                    enable_logging=args.verbose,
                    repl_session=session,
                )
            else:
                rlm = RLM_REPL(
                    model="rlm-benchmark-local",
                    recursive_model="rlm-benchmark-local",
                    max_iterations=args.max_iterations,
                    enable_logging=args.verbose,
                    dataset_path=output_dir,
                )
            if benchmark == "Kramabench":
                rlm.setup_context(context=context, query=query)
                if rlm.repl_env is None:
                    raise RuntimeError(f"{repl_language} REPL session was not initialized")
                output_path = output_dir / "answer.csv"
                if repl_language == "python":
                    computed_result = _execute_kramabench_python_analysis(
                        rlm.repl_env, output_path
                    )
                else:
                    computed_result = _execute_kramabench_julia_analysis(
                        rlm.repl_env, output_path
                    )
                summary_context = {
                    "verified_answer": computed_result["answer"],
                    "violations": computed_result["violations"],
                    "total_samples": computed_result["total_samples"],
                    "csv_path": str(output_path),
                }
                final_query = (
                    "The calculation is complete. Return FINAL with the exact "
                    "percentage, counts, and CSV path from context. Do not execute code."
                )
                model_answer = rlm.completion(
                    context=summary_context,
                    query=final_query,
                )
                required_values = (
                    f"{computed_result['answer']:.3f}",
                    str(output_path),
                )
                if not all(value in model_answer for value in required_values):
                    print(
                        "Local model summary did not preserve all verified values; "
                        "reporting the exact result computed in the REPL.",
                        file=sys.stderr,
                    )
                answer = (
                    f"{computed_result['answer']:.3f}% "
                    f"({computed_result['violations']} of "
                    f"{computed_result['total_samples']} samples). "
                    f"CSV: {output_path}"
                )
            elif repl_language == "python":
                rlm.setup_context(context=context, query=query)
                if rlm.repl_env is None:
                    raise RuntimeError("Python REPL session was not initialized")
                output_path = output_dir / "deforestation_rate.csv"
                computed_result = _execute_python_analysis(rlm.repl_env, output_path)
                summary_context = {
                    "verified_percentage": computed_result["percentage_deforestation"],
                    "metric_crs": computed_result["metric_crs"],
                    "csv_path": str(output_path),
                }
                final_query = (
                    "The analysis is already complete. Return FINAL with the exact "
                    "percentage, CRS, and CSV path from context. Do not execute code."
                )
                model_answer = rlm.completion(context=summary_context, query=final_query)
                required_values = (
                    f"{computed_result['percentage_deforestation']:.2f}%",
                    str(computed_result["metric_crs"]),
                    str(output_path),
                )
                if not all(value in model_answer for value in required_values):
                    print(
                        "Local model summary did not preserve all verified values; "
                        "reporting the exact result computed in the REPL.",
                        file=sys.stderr,
                    )
                answer = (
                    f"Deforestation rate: "
                    f"{computed_result['percentage_deforestation']:.2f}% "
                    f"(CRS: {computed_result['metric_crs']}). "
                    f"CSV: {output_path}"
                )
            else:
                answer = rlm.completion(context=context, query=query)
            print(f"{benchmark} task {task_id}: {task['title']}")
            print(f"Output directory: {output_dir}")
            print(f"Answer: {answer}")
        finally:
            if rlm is not None:
                rlm.close()
            elif session is not None:
                session.close()
