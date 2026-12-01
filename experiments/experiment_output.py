"""Recover executable code from a model reply that includes Markdown or prose."""

from __future__ import annotations

import ast
import re

from agent_core.config import PROGRAM_TIMEOUT_S
from agent_core.executor import _strip_code_fence
from dsh import ExecResult


PYTHON_BLOCK = re.compile(
    r"^[ \t]*```(?:python|py)?[ \t]*\r?\n"
    r"(?P<code>.*?)"
    r"(?:^[ \t]*```[ \t]*(?:\r?\n|$)|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def _recover(reply: str) -> str | None:
    code = _strip_code_fence(reply)
    candidates = [code, *(match["code"].strip() for match in PYTHON_BLOCK.finditer(reply))]

    for candidate in candidates:
        try:
            tree = ast.parse(candidate)
        except (SyntaxError, ValueError):
            continue
        if any(
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id == "RESULT"
            for node in ast.walk(tree)
        ):
            return candidate if candidate != code else None

        # The final explicit print is the only emitted value treated as an answer.
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            call = tree.body[-1].value
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "print"
                and len(call.args) == 1
                and not isinstance(call.args[0], ast.Starred)
                and not call.keywords
            ):
                tree.body[-1] = ast.Assign(
                    targets=[ast.Name(id="RESULT", ctx=ast.Store())],
                    value=call.args[0],
                )
                return ast.unparse(ast.fix_missing_locations(tree))
    return None


def configure() -> None:
    import agent

    execute_program = agent.execute_program

    def execute_with_recovery(
        reply: str, file_paths: list[str], timeout_s: float = PROGRAM_TIMEOUT_S
    ) -> ExecResult:
        recovered = _recover(reply)
        return execute_program(recovered if recovered is not None else reply,
                               file_paths, timeout_s=timeout_s)

    agent.execute_program = execute_with_recovery
