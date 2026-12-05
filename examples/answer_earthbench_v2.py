#!/usr/bin/env python3
"""Answer one Earth-Bench-V2 task with the RLM Python REPL and local llama.cpp."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import string
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

EARTH_BENCH_REPOSITORY = "LvZTTTT/Earth-Bench-V2"
EARTH_BENCH_REVISION = "5115836f47f19c15c79c8ee3ca6f10869bd6eaf2"
EARTH_BENCH_URL = f"https://huggingface.co/datasets/{EARTH_BENCH_REPOSITORY}"
USER_AGENT = "rlm-minimal-earth-bench-v2-example"
MAX_METADATA_BYTES = 16 * 1024 * 1024

EARTH_BENCH_SYSTEM_PROMPT = """You are an Earth-observation analyst using a persistent Python REPL.
Use only the supplied task and `context["data_files"]`. Inspect the actual files and
their metadata before selecting a calculation; account for nodata, CRS, units, and
scale factors when relevant. For GeoTIFFs, use an installed rasterio or GDAL Python
binding. Do not invent file names, measurements, or results, and do not use network
access from the REPL. Keep intermediate output concise. Return the selected answer
letter and a short evidence-based explanation with FINAL(...) or FINAL_VAR(...).
"""


def _validate_task_id(task_id: str) -> str:
    if not re.fullmatch(r"[0-9]{1,3}", task_id):
        raise ValueError("Earth-Bench-V2 task ID must be an integer from 1 to 248")
    task_number = int(task_id)
    if not 1 <= task_number <= 248:
        raise ValueError("Earth-Bench-V2 task ID must be an integer from 1 to 248")
    return str(task_number)


def _read_url(url: str, max_bytes: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        content = response.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError(f"Download exceeded the {max_bytes}-byte limit: {url}")
    return content


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    max_bytes: int,
) -> Path:
    if destination.is_file():
        size_matches = expected_size is None or destination.stat().st_size == expected_size
        hash_matches = (
            expected_sha256 is None or _sha256_file(destination) == expected_sha256
        )
        if size_matches and hash_matches:
            return destination
        destination.unlink()

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    digest = hashlib.sha256()
    size = 0
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"Download exceeded the {max_bytes}-byte limit: {url}")
                    if expected_size is not None and size > expected_size:
                        raise ValueError(f"Downloaded file exceeded its reported size: {url}")
                    digest.update(chunk)
                    output.write(chunk)

        if expected_size is not None and size != expected_size:
            raise ValueError(f"Downloaded file size did not match repository metadata: {url}")
        if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
            raise ValueError(f"Downloaded file failed its SHA-256 check: {url}")
        temporary_path.replace(destination)
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _load_task(task_id: str, cache_root: Path) -> dict:
    task_id = _validate_task_id(task_id)
    metadata_path = cache_root / "task_index.jsonl"
    if not metadata_path.is_file():
        url = f"{EARTH_BENCH_URL}/resolve/{EARTH_BENCH_REVISION}/task_index.jsonl"
        _download_file(url, metadata_path, max_bytes=MAX_METADATA_BYTES)

    with metadata_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("question_id")) == task_id:
                choices = row.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError(f"Task {task_id} has no multiple-choice annotations")
                if len(choices) > len(string.ascii_uppercase):
                    raise ValueError(f"Task {task_id} has too many answer choices")
                reference = row.get("reference_answer")
                if reference not in string.ascii_uppercase[: len(choices)]:
                    raise ValueError(f"Task {task_id} has an invalid reference answer")
                return {
                    "question_id": task_id,
                    "modality": row["modality"],
                    "question": row["question"],
                    "choices": choices,
                    "reference_answer": reference,
                }
    raise ValueError(f"Earth-Bench-V2 task {task_id!r} was not found")


def _safe_asset_path(asset_path: str, task_id: str) -> PurePosixPath:
    relative = PurePosixPath(asset_path)
    expected_root = ("data", f"question{task_id}")
    if (
        relative.is_absolute()
        or "\\" in asset_path
        or ".." in relative.parts
        or relative.parts[:2] != expected_root
        or len(relative.parts) < 3
    ):
        raise ValueError(f"Invalid Earth-Bench-V2 asset path: {asset_path!r}")
    return relative


def _load_data_files(task_id: str, cache_root: Path, max_data_bytes: int) -> dict[str, str]:
    task_id = _validate_task_id(task_id)
    tree_url = (
        f"https://huggingface.co/api/datasets/{EARTH_BENCH_REPOSITORY}/tree/"
        f"{EARTH_BENCH_REVISION}/data/question{task_id}?recursive=true&limit=1000"
    )
    tree = json.loads(_read_url(tree_url, MAX_METADATA_BYTES))
    if not isinstance(tree, list):
        raise ValueError("Unexpected response from the Hugging Face dataset file listing")

    files = [entry for entry in tree if entry.get("type") == "file"]
    if len(files) >= 1000:
        raise ValueError("Task has 1,000 or more assets; paginated downloads are not supported")
    if not files:
        raise FileNotFoundError(f"No data assets were listed for Earth-Bench-V2 task {task_id}")

    validated: list[tuple[PurePosixPath, dict, int]] = []
    total_size = 0
    for entry in files:
        relative = _safe_asset_path(entry.get("path", ""), task_id)
        size = entry.get("size")
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"Invalid asset size in repository listing: {relative}")
        total_size += size
        validated.append((relative, entry, size))
    if total_size > max_data_bytes:
        raise ValueError(
            f"Task {task_id} requires {total_size / (1024 * 1024):.1f} MiB, exceeding "
            f"the configured download limit of {max_data_bytes / (1024 * 1024):.0f} MiB. "
            "Increase --max-data-mb if this download is expected."
        )

    data_files: dict[str, str] = {}
    for relative, entry, size in sorted(validated, key=lambda item: item[0].as_posix()):
        filename = relative.name
        if filename in data_files:
            raise ValueError(f"Duplicate asset filename in task {task_id}: {filename}")
        lfs = entry.get("lfs") or {}
        expected_sha256 = lfs.get("oid")
        if expected_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError(f"Invalid SHA-256 metadata for asset: {relative}")
        url_path = urllib.parse.quote(relative.as_posix(), safe="/")
        url = f"{EARTH_BENCH_URL}/resolve/{EARTH_BENCH_REVISION}/{url_path}"
        asset = _download_file(
            url,
            cache_root / Path(*relative.parts),
            expected_size=size,
            expected_sha256=expected_sha256,
            max_bytes=max_data_bytes,
        )
        data_files[filename] = str(asset)
    return data_files


def _build_context(task: dict, data_files: dict[str, str], output_dir: Path) -> dict:
    return {
        "benchmark": "Earth-Bench-V2",
        "task_id": task["question_id"],
        "modality": task["modality"],
        "question": task["question"],
        "choices": {
            string.ascii_uppercase[index]: choice
            for index, choice in enumerate(task["choices"])
        },
        "data_files": data_files,
        "output_dir": str(output_dir),
    }


def _parse_answer_choice(answer: str, choices: list[str]) -> str | None:
    labels = string.ascii_uppercase[: len(choices)]
    stripped = answer.strip()
    direct = re.match(r"(?i)^(?:option\s*)?([A-Z])(?:[.)\s:,-]|$)", stripped)
    if direct and direct.group(1).upper() in labels:
        return direct.group(1).upper()
    labeled = re.search(r"(?i)\banswer\s*(?:is|:)\s*([A-Z])\b", stripped)
    if labeled and labeled.group(1).upper() in labels:
        return labeled.group(1).upper()
    normalized = stripped.casefold()
    matches = [
        labels[index]
        for index, choice in enumerate(choices)
        if normalized == choice.strip().casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def _require_raster_reader(data_files: dict[str, str]) -> None:
    if not any(Path(path).suffix.lower() in {".tif", ".tiff"} for path in data_files.values()):
        return
    if importlib.util.find_spec("rasterio") is None and importlib.util.find_spec("osgeo") is None:
        raise ModuleNotFoundError(
            "This task contains GeoTIFF assets. Install rasterio or GDAL's osgeo Python "
            "bindings in the Python environment that runs the RLM."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", default="101", help="Earth-Bench-V2 question ID (1-248)")
    parser.add_argument(
        "--model",
        type=Path,
        help="Local GGUF model served by llama.cpp",
    )
    parser.add_argument("--llama-server", type=Path, help="Path to llama.cpp llama-server")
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
        "--max-data-mb",
        type=int,
        default=512,
        help="Maximum total bytes to download for this task (default: 512 MiB)",
    )
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    try:
        task_id = _validate_task_id(args.task_id)
    except ValueError as error:
        parser.error(str(error))
    if args.max_data_mb <= 0:
        parser.error("--max-data-mb must be a positive integer")

    from _benchmark_repl import (
        DEFAULT_MODEL,
        DEFAULT_SERVER,
        _install_local_client,
        _local_server,
    )

    model = args.model or DEFAULT_MODEL
    llama_server = args.llama_server or DEFAULT_SERVER
    if not model.is_file():
        raise FileNotFoundError(f"Model file not found: {model}")

    cache_root = (
        args.asset_cache.expanduser().resolve()
        / "earth-bench-v2"
        / EARTH_BENCH_REVISION
    )
    task = _load_task(task_id, cache_root)
    if task["modality"].casefold() == "rgb":
        raise NotImplementedError(
            "RGB-perception tasks require an image-capable model adapter; this example "
            "uses the text-only local llama.cpp endpoint."
        )
    data_files = _load_data_files(
        task_id,
        cache_root,
        args.max_data_mb * 1024 * 1024,
    )
    _require_raster_reader(data_files)

    output_dir = (
        args.output_dir.expanduser().resolve()
        / f"earth-bench-v2-task-{task_id}-python"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    context = _build_context(task, data_files, output_dir)
    formatted_choices = "\n".join(
        f"{label}. {choice}" for label, choice in context["choices"].items()
    )
    query = (
        f"Answer Earth-Bench-V2 task {task_id} ({task['modality']}):\n"
        f"{task['question']}\n\nChoices:\n{formatted_choices}\n\n"
        "Use the Python REPL to inspect the supplied data and calculate the answer; "
        "do not guess from the choices. Assign the selected letter to `answer`, print "
        "the calculations that support it, then return `FINAL_VAR(answer)` outside "
        "the code block. Do not read or search for the benchmark reference annotation. "
        f"Save any result table under `{output_dir}`."
    )
    if task_id == "101":
        query += (
            "\nFor this task, group the daily GeoTIFFs by the city named in each "
            "filename. For each city, compute each day's mean over valid pixels "
            "(excluding the band's NoData value), then average those daily means "
            "over the month. Report the absolute difference between the two city "
            "averages and verify that each city has 31 daily files."
        )

    os.environ.setdefault("OPENAI_API_KEY", "local-only")
    _install_local_client()
    from rlm.rlm_repl import RLM_REPL

    class EarthBenchRLM(RLM_REPL):
        def setup_context(self, context, query=None):
            messages = super().setup_context(context, query)
            messages[0]["content"] = EARTH_BENCH_SYSTEM_PROMPT
            return messages

    rlm = None
    with _local_server(llama_server, model):
        try:
            rlm = EarthBenchRLM(
                model="rlm-benchmark-local",
                recursive_model="rlm-benchmark-local",
                max_iterations=args.max_iterations,
                enable_logging=args.verbose,
                dataset_path=output_dir,
            )
            model_answer = rlm.completion(context=context, query=query)
        finally:
            if rlm is not None:
                rlm.close()

    selected_answer = _parse_answer_choice(model_answer, task["choices"])
    correct = (
        None
        if selected_answer is None
        else selected_answer == task["reference_answer"]
    )
    result_path = output_dir / "answer.json"
    result = {
        "benchmark": "Earth-Bench-V2",
        "task_id": task_id,
        "modality": task["modality"],
        "selected_answer": selected_answer,
        "reference_answer": task["reference_answer"],
        "correct": correct,
        "model_answer": model_answer,
        "data_files": data_files,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Earth-Bench-V2 task {task_id} ({task['modality']}): {task['question']}")
    print(f"RLM answer: {model_answer}")
    if correct is None:
        print("Reference comparison: unable to parse a multiple-choice answer")
    else:
        print(f"Reference comparison: {'correct' if correct else 'incorrect'}")
    print(f"Result: {result_path}")


if __name__ == "__main__":
    main()
