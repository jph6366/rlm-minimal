from __future__ import annotations

import hashlib
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from rlm.tool_output import PlotArtifact


class CodeActToolSuite:
    """Local code-generation and shell tools exposed to a Python REPL session."""

    def __init__(
        self,
        working_directory: str | Path,
        code_generator: Callable[[str], str],
        max_timeout_seconds: int = 120,
    ):
        self.working_directory = Path(working_directory).expanduser().resolve(strict=True)
        if not self.working_directory.is_dir():
            raise NotADirectoryError(self.working_directory)
        if max_timeout_seconds < 1:
            raise ValueError("max_timeout_seconds must be positive")
        self.code_generator = code_generator
        self.max_timeout_seconds = max_timeout_seconds
        self._closed = False
        self._image_hashes: dict[Path, tuple[int, str]] = {}
        self._pending_images: list[PlotArtifact] = []

    def tools(self) -> dict[str, Callable]:
        return {
            "execute_bash": self.execute_bash,
            "generate_code": self.generate_code,
        }

    def execute_bash(self, command: str, timeout_seconds: int = 30) -> str:
        self._ensure_open()
        if not command.strip():
            raise ValueError("command must not be empty")
        if not 1 <= timeout_seconds <= self.max_timeout_seconds:
            raise ValueError(
                f"timeout_seconds must be between 1 and {self.max_timeout_seconds}"
            )

        started_ns = time.time_ns()
        try:
            result = subprocess.run(
                ["bash", "-lc", command],
                cwd=self.working_directory,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            self._collect_recent_images(started_ns)
            stdout = self._decode_output(exc.stdout)
            stderr = self._decode_output(exc.stderr)
            return (
                f"Command timed out after {timeout_seconds} seconds.\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )

        self._collect_recent_images(started_ns)
        return (
            f"exit_code: {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

    def generate_code(self, instruction: str, language: str = "python") -> str:
        self._ensure_open()
        if not instruction.strip():
            raise ValueError("instruction must not be empty")
        if not language.strip():
            raise ValueError("language must not be empty")
        prompt = (
            f"Generate {language} code for this requirement:\n{instruction}\n\n"
            "Return only the code, without markdown fences or explanatory prose. "
            "Do not execute the code."
        )
        return self.code_generator(prompt)

    def drain_images(self) -> tuple[PlotArtifact, ...]:
        images = tuple(self._pending_images)
        self._pending_images.clear()
        return images

    def close(self) -> None:
        self._closed = True
        self._pending_images.clear()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("CodeAct tool suite is closed")

    @staticmethod
    def _decode_output(value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value

    def _collect_recent_images(self, started_ns: int) -> None:
        image_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }
        candidates = tuple(self.working_directory.iterdir())

        for path in candidates:
            media_type = image_types.get(path.suffix.lower())
            if media_type is None or path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            if stat.st_mtime_ns < started_ns:
                continue
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            previous = self._image_hashes.get(path)
            self._image_hashes[path] = (stat.st_mtime_ns, digest)
            if previous is not None and previous[1] == digest:
                continue
            self._pending_images.append(
                PlotArtifact(name=path.name, data=data, media_type=media_type)
            )
