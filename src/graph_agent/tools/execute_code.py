from __future__ import annotations

import asyncio
import json
import shutil
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from graph_agent.config import CodeExecutionConfig, SandboxConfig
from graph_agent.events import Event
from graph_agent.tools.base import ToolContext, ToolRegistry, ToolSpec
from graph_agent.tools.output import clip_text
from graph_agent.tools.shell import BwrapRunner

FORBIDDEN_NESTED_TOOLS = frozenset({"execute_code", "delegate"})
RPC_MAX_REQUEST_BYTES = 10 * 1024 * 1024

GA_TOOLS_HELPER = '''"""Bridge to the agent's tools, injected next to execute_code scripts."""
from __future__ import annotations

import json
import os
import socket
import time
from typing import Any

_SOCKET_PATH = os.environ["GA_RPC_SOCKET"]
_next_id = 0


class ToolError(RuntimeError):
    """A tool call failed on the agent side."""


def call(
    tool: str,
    args: dict[str, Any] | None = None,
    *,
    retries: int = 0,
    retry_delay: float = 2.0,
) -> Any:
    """Call an agent tool and return its JSON result; raise ToolError on failure.

    retries=N retries failed calls with linear backoff (retry_delay * attempt).
    """
    error = ToolError(f"tool call never attempted: {tool}")
    for attempt in range(retries + 1):
        try:
            return _rpc(tool, args or {})
        except ToolError as exc:
            error = exc
            if attempt < retries:
                time.sleep(retry_delay * (attempt + 1))
    raise error


def _rpc(tool: str, args: dict[str, Any]) -> Any:
    global _next_id
    _next_id += 1
    request = json.dumps({"id": _next_id, "tool": tool, "args": args}) + "\\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(650)
        sock.connect(_SOCKET_PATH)
        sock.sendall(request.encode())
        data = b""
        while not data.endswith(b"\\n"):
            chunk = sock.recv(65_536)
            if not chunk:
                break
            data += chunk
    response = json.loads(data)
    if not response.get("ok"):
        raise ToolError(str(response.get("error", "unknown tool error")))
    return response.get("result")
'''


class _ToolBridge:
    """Serves one JSON-RPC request per connection from the sandboxed script.

    Nested calls run with the parent run's context. They bypass the graph's
    per-run policies (search budget/dedup); ``max_nested_calls`` is the cap.
    """

    def __init__(
        self, registry: ToolRegistry, ctx: ToolContext, config: CodeExecutionConfig
    ) -> None:
        self._registry = registry
        self._ctx = ctx
        self._config = config
        self.calls = 0

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            response = await self._dispatch(json.loads(line))
        except Exception as exc:
            response = {"ok": False, "error": f"bad request: {exc}"}
        writer.write((json.dumps(response, ensure_ascii=False, default=str) + "\n").encode())
        with suppress(Exception):
            await writer.drain()
            writer.close()
            await writer.wait_closed()

    async def _dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        name = str(request.get("tool", ""))
        args = request.get("args") or {}
        if name in FORBIDDEN_NESTED_TOOLS:
            return {"ok": False, "error": f"tool '{name}' cannot be called from execute_code"}
        if self.calls >= self._config.max_nested_calls:
            return {
                "ok": False,
                "error": f"nested call budget reached ({self._config.max_nested_calls})",
            }
        try:
            tool = self._registry.get(name)
        except KeyError:
            return {"ok": False, "error": f"unknown tool: {name}"}
        if tool.spec.requires_approval and self._ctx.approval_mode == "manual":
            return {
                "ok": False,
                "error": (
                    f"tool '{name}' requires approval and cannot run inside execute_code "
                    "in manual mode; call it directly as a tool instead"
                ),
            }
        self.calls += 1
        try:
            result = await tool.execute(args, self._ctx)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if isinstance(result, Event):
            return {
                "ok": False,
                "error": f"tool '{name}' emits transport events; call it directly, not via code",
            }
        return {"ok": True, "result": result}


class ExecuteCodeTool:
    """Run a Python script in the sandbox with batched access to agent tools."""

    def __init__(
        self,
        config: CodeExecutionConfig,
        sandbox: SandboxConfig,
        registry: ToolRegistry,
    ) -> None:
        self._config = config
        self._sandbox = sandbox
        self._registry = registry

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="execute_code",
            description=(
                "Run a Python script inside the bubblewrap sandbox to batch many tool "
                "calls into ONE turn. The injected ga_tools module bridges to agent "
                "tools: import ga_tools; data = ga_tools.call('web_fetch', {'url': ...}, "
                "retries=2). Results are the tools' JSON results; failures raise "
                "ga_tools.ToolError. Cannot call execute_code or delegate from the "
                "script; approval-required tools are rejected in manual mode. Print a "
                "compact summary and save large data to workspace files. Timeout "
                f"default {self._config.timeout_seconds}s, max "
                f"{self._config.max_timeout_seconds}s."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout_seconds": {"type": "integer"},
                },
                "required": ["code"],
            },
            requires_approval=self._config.approval_required,
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        code = str(args.get("code", "")).strip()
        if not code:
            raise ValueError("execute_code: code must not be empty")
        requested = args.get("timeout_seconds")
        timeout = (
            self._config.timeout_seconds
            if requested is None
            else max(1, min(int(requested), self._config.max_timeout_seconds))
        )

        workspace = Path(ctx.workspace).resolve()
        run_dir = workspace / ".code-exec" / uuid4().hex[:12]
        run_dir.mkdir(parents=True)
        socket_path = run_dir / "rpc.sock"
        (run_dir / "script.py").write_text(code, encoding="utf-8")
        (run_dir / "ga_tools.py").write_text(GA_TOOLS_HELPER, encoding="utf-8")

        bridge = _ToolBridge(self._registry, ctx, self._config)
        server = await asyncio.start_unix_server(
            bridge.handle, path=str(socket_path), limit=RPC_MAX_REQUEST_BYTES
        )
        runner = BwrapRunner(self._sandbox)
        script_rel = (run_dir / "script.py").relative_to(workspace)
        command = f"GA_RPC_SOCKET={socket_path} python3 {script_rel}"
        try:
            handle = await runner.spawn(command, workspace=workspace, session_id=ctx.session_id)
            finished = await handle.wait(timeout)
            if not finished:
                handle.kill()
                await handle.wait()
        finally:
            server.close()
            with suppress(Exception):
                await server.wait_closed()
            shutil.rmtree(run_dir, ignore_errors=True)

        limit = self._sandbox.max_output_bytes
        stderr = handle.stderr.text()
        if not finished:
            stderr = f"script timed out after {timeout}s and was killed\n{stderr}"
        return {
            "stdout": clip_text(handle.stdout.text(), limit),
            "stderr": clip_text(stderr, limit),
            "exit_code": handle.exit_code,
            "nested_calls": bridge.calls,
            "timed_out": not finished,
        }
