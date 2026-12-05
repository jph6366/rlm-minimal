from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:
    from rlm.repl import REPLResult


class REPLSession(Protocol):
    language: str
    locals: dict

    def evaluate(self, code: str) -> REPLResult: ...

    def set_context(
        self,
        context_json: dict | list | None,
        context_str: str | None,
    ) -> None: ...

    def set_llm_query(self, callback: Callable[[str], str]) -> None: ...

    def get_variable(self, name: str) -> str: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...
