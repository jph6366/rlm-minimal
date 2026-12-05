import base64
import asyncio
import json
import secrets
import socketserver
import threading
import time
import uuid
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any, Callable, Sequence

from rlm.repl import REPLResult


def _julia_literal(value: Any) -> str:
    if value is None:
        return "nothing"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise TypeError("Julia context values must not contain NaN or infinity")
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_julia_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        pairs = (
            f"{_julia_literal(str(key))} => {_julia_literal(item)}"
            for key, item in value.items()
        )
        return "Dict(" + ", ".join(pairs) + ")"
    raise TypeError(f"Unsupported Julia context value: {type(value).__name__}")


class _LLMQueryBridge:
    MAX_PROMPT_CHARS = 50_000
    MAX_PROMPT_BYTES = 100_000
    MAX_ENCODED_PROMPT_BYTES = 4 * ((MAX_PROMPT_BYTES + 2) // 3)

    def __init__(self, callback: Callable[[str], str]):
        if not callable(callback):
            raise TypeError("llm_query callback must be callable")
        self._callback = callback
        self._token = secrets.token_urlsafe(32)
        bridge = self

        class RequestHandler(socketserver.StreamRequestHandler):
            def handle(self):
                self.request.settimeout(360)
                try:
                    token_line = self.rfile.readline(512)
                    token = token_line.decode("ascii").strip()
                    if not secrets.compare_digest(token, bridge._token):
                        raise PermissionError("Invalid Julia sub-RLM bridge token")
                    payload = self.rfile.readline(
                        bridge.MAX_ENCODED_PROMPT_BYTES + 2
                    )
                    if len(payload) > bridge.MAX_ENCODED_PROMPT_BYTES + 1:
                        raise ValueError("Julia sub-RLM prompt exceeds the size limit")
                    prompt_bytes = base64.b64decode(payload.strip(), validate=True)
                    if len(prompt_bytes) > bridge.MAX_PROMPT_BYTES:
                        raise ValueError("Julia sub-RLM prompt exceeds the size limit")
                    prompt = prompt_bytes.decode("utf-8")
                    if len(prompt) > bridge.MAX_PROMPT_CHARS:
                        raise ValueError("Julia sub-RLM prompt exceeds the size limit")
                    result = bridge._callback(prompt)
                    if not isinstance(result, str):
                        raise TypeError("llm_query callback must return a string")
                    status = "OK"
                    response_text = result
                except Exception as exc:
                    status = "ERR"
                    response_text = f"{type(exc).__name__}: {exc}"
                response = base64.b64encode(response_text.encode("utf-8"))
                self.wfile.write(status.encode("ascii") + b" " + response + b"\n")
                self.wfile.flush()

        class ThreadingServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = ThreadingServer(("127.0.0.1", 0), RequestHandler)
        self.host, self.port = self._server.server_address
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="julia-llm-query-bridge",
            daemon=True,
        )
        self._thread.start()
        self._closed = False

    def set_callback(self, callback: Callable[[str], str]) -> None:
        if self._closed:
            raise RuntimeError("Julia sub-RLM bridge is closed")
        if not callable(callback):
            raise TypeError("llm_query callback must be callable")
        self._callback = callback

    def julia_setup_code(self) -> str:
        host = json.dumps(self.host)
        token = json.dumps(self._token)
        return f"""
using Base64, Sockets
global __RLM_LLM_QUERY_HOST = {host}
global __RLM_LLM_QUERY_PORT = {self.port}
global __RLM_LLM_QUERY_TOKEN = {token}
if !isdefined(Main, :__RLM_LLM_QUERY_INSTALLED) ||
   !__RLM_LLM_QUERY_INSTALLED
    function llm_query(prompt)
        socket = Sockets.connect(__RLM_LLM_QUERY_HOST, __RLM_LLM_QUERY_PORT)
        try
            println(socket, __RLM_LLM_QUERY_TOKEN)
            println(socket, Base64.base64encode(string(prompt)))
            flush(socket)
            parts = split(readline(socket), ' '; limit = 2)
            length(parts) == 2 || error("Invalid sub-RLM bridge response")
            text = String(Base64.base64decode(parts[2]))
            parts[1] == "OK" || error(text)
            return text
        finally
            close(socket)
        end
    end
    global __RLM_LLM_QUERY_INSTALLED = true
end
"""

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise TimeoutError("Julia sub-RLM bridge did not stop")


class JuliaMCPSession:
    """Synchronous RLM session adapter backed by the julia-mcp stdio server."""

    language = "julia"

    def __init__(
        self,
        command: str = "julia-mcp",
        args: Sequence[str] = (),
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_path: str | None = None,
        timeout: float | None = None,
        session_id: str | None = None,
    ):
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise RuntimeError(
                "JuliaMCPSession requires the 'mcp' package; install rlm-minimal "
                "dependencies to use the Julia backend"
            ) from exc

        self._ClientSession = ClientSession
        self._StdioServerParameters = StdioServerParameters
        self._stdio_client = stdio_client
        self.command = command
        self.args = tuple(args)
        self.cwd = cwd
        self.env = env
        self.env_path = str(Path(env_path).resolve()) if env_path else None
        self.timeout = timeout
        self.session_id = session_id or str(uuid.uuid4())
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            name=f"julia-mcp-{self.session_id}",
            daemon=True,
        )
        self._thread.start()
        self._params = None
        self._ready = None
        self._shutdown_event = None
        self._connection_task = None
        self._connection_error = None
        self._client = None
        self._llm_query_bridge: _LLMQueryBridge | None = None
        self._closed = False

        try:
            self._submit(self._connect(), timeout=30)
        except Exception:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()
            raise

    async def _connect(self) -> None:
        self._params = self._StdioServerParameters(
            command=self.command,
            args=list(self.args),
            env=self.env,
            cwd=self.cwd,
        )
        self._ready = asyncio.Event()
        self._shutdown_event = asyncio.Event()
        self._connection_task = asyncio.create_task(self._serve())
        await self._ready.wait()
        if self._connection_error is not None:
            raise RuntimeError("Failed to connect to julia-mcp") from self._connection_error

    async def _serve(self) -> None:
        try:
            async with self._stdio_client(self._params) as (read_stream, write_stream):
                async with self._ClientSession(read_stream, write_stream) as client:
                    self._client = client
                    await client.initialize()
                    self._ready.set()
                    await self._shutdown_event.wait()
        except Exception as exc:
            self._connection_error = exc
            if not self._ready.is_set():
                self._ready.set()
        finally:
            self._client = None

    def _submit(self, coroutine, *, timeout: float | None = None):
        if self._closed:
            raise RuntimeError("Julia session is closed")
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError as exc:
            future.cancel()
            raise TimeoutError("Timed out communicating with julia-mcp") from exc

    async def _call_tool(self, name: str, arguments: dict[str, Any]):
        if self._connection_error is not None:
            raise RuntimeError("Julia MCP connection failed") from self._connection_error
        if self._client is None:
            raise RuntimeError("Julia MCP connection is not active")
        result = await self._client.call_tool(name, arguments)
        text = "\n".join(
            item.text for item in result.content if hasattr(item, "text")
        )
        if result.isError:
            raise RuntimeError(text or f"julia-mcp tool {name!r} failed")
        if text.startswith("Error: "):
            raise RuntimeError(text)
        return text

    def _evaluate_text(self, code: str) -> str:
        return self._submit(
            self._call_tool(
                "julia_eval",
                {
                    "code": code,
                    "env_path": self.env_path,
                    "timeout": self.timeout,
                    "session_id": self.session_id,
                },
            ),
            timeout=self.timeout + 30 if self.timeout is not None else None,
        )

    def evaluate(self, code: str) -> REPLResult:
        start = time.perf_counter()
        output = self._evaluate_text(code)
        if output == "(no output)":
            output = ""
        return REPLResult(output, "", {}, time.perf_counter() - start)

    def code_execution(self, code: str) -> REPLResult:
        return self.evaluate(code)

    def set_context(
        self,
        context_json: dict | list | None,
        context_str: str | None,
    ) -> None:
        if context_str is not None:
            value = context_str
        elif context_json is not None:
            value = context_json
        else:
            self._evaluate_text(
                "if isdefined(Main, :context); @eval Main context = nothing; end"
            )
            return
        literal = _julia_literal(value)
        self._evaluate_text(f"global context = {literal}")

    def set_llm_query(self, callback: Callable[[str], str]) -> None:
        if self._closed:
            raise RuntimeError("Julia session is closed")
        if self._llm_query_bridge is None:
            bridge = _LLMQueryBridge(callback)
            self._llm_query_bridge = bridge
            try:
                self._evaluate_text(bridge.julia_setup_code())
            except Exception:
                self._llm_query_bridge = None
                bridge.close()
                raise
            return
        self._llm_query_bridge.set_callback(callback)
        self._evaluate_text(self._llm_query_bridge.julia_setup_code())

    def get_variable(self, name: str) -> str:
        marker = f"__RLM_MISSING_{uuid.uuid4().hex}__"
        name_literal = json.dumps(name, ensure_ascii=False)
        code = (
            f"let n = Symbol({name_literal}); "
            f"if isdefined(Main, n); print(string(getfield(Main, n))); "
            f"else; print({json.dumps(marker)}); end; end"
        )
        value = self._evaluate_text(code)
        if value == marker:
            raise KeyError(name)
        return value

    @property
    def locals(self) -> dict:
        return {}

    def reset(self) -> None:
        self._submit(
            self._call_tool(
                "julia_restart",
                {"env_path": self.env_path, "session_id": self.session_id},
            ),
            timeout=30,
        )
        if self._llm_query_bridge is not None:
            self._evaluate_text(self._llm_query_bridge.julia_setup_code())

    async def _disconnect(self) -> None:
        error = None
        try:
            await self._call_tool(
                "julia_restart",
                {"env_path": self.env_path, "session_id": self.session_id},
            )
        except Exception as exc:
            error = exc
        try:
            self._shutdown_event.set()
            await self._connection_task
            if error is None and self._connection_error is not None:
                error = self._connection_error
        except Exception as exc:
            if error is None:
                error = exc
        if error is not None:
            raise error

    def close(self) -> None:
        if self._closed:
            return
        error = None
        try:
            self._submit(self._disconnect(), timeout=30)
        except Exception as exc:
            error = exc
        finally:
            self._closed = True
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()
            bridge = self._llm_query_bridge
            self._llm_query_bridge = None
            if bridge is not None:
                try:
                    bridge.close()
                except Exception as exc:
                    if error is None:
                        error = exc
        if error is not None:
            raise error
