from __future__ import annotations

import asyncio
import os
import signal
import time
from contextlib import suppress
from typing import Any

from graph_agent.config import SandboxConfig
from graph_agent.tools.base import ToolContext, ToolSpec
from graph_agent.tools.output import clip_text

POLL_TAIL_CHARS = 2_000
WAIT_MAX_SECONDS = 60


class _OutputBuffer:
    """Byte-capped output accumulator; oldest data is dropped past the cap."""

    def __init__(self, cap: int) -> None:
        self._cap = cap
        self._data = bytearray()
        self.total_bytes = 0

    def append(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        self._data.extend(chunk)
        overflow = len(self._data) - self._cap
        if overflow > 0:
            del self._data[:overflow]

    def text(self) -> str:
        return self._data.decode("utf-8", errors="replace")


class ManagedProcess:
    """A spawned sandbox process whose pipes are continuously drained.

    Reader tasks keep the pipes empty so a long-running process never blocks
    on a full pipe buffer, whether it is being waited on in the foreground or
    was promoted to the background.
    """

    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        command: str,
        session_id: str,
        buffer_bytes: int,
    ) -> None:
        self.proc = proc
        self.command = command
        self.session_id = session_id
        self.started_at = time.monotonic()
        self.stdout = _OutputBuffer(buffer_bytes)
        self.stderr = _OutputBuffer(buffer_bytes)
        self._readers = [
            asyncio.create_task(self._drain(proc.stdout, self.stdout)),
            asyncio.create_task(self._drain(proc.stderr, self.stderr)),
        ]

    @staticmethod
    async def _drain(stream: asyncio.StreamReader | None, buffer: _OutputBuffer) -> None:
        if stream is None:
            return
        while chunk := await stream.read(65_536):
            buffer.append(chunk)

    @property
    def running(self) -> bool:
        return self.proc.returncode is None

    @property
    def exit_code(self) -> int | None:
        return self.proc.returncode

    async def wait(self, timeout_seconds: float | None = None) -> bool:
        """Wait for exit and full output; True if finished within the timeout."""
        try:
            await asyncio.wait_for(asyncio.shield(self._finished()), timeout_seconds)
        except TimeoutError:
            return False
        return True

    async def _finished(self) -> None:
        await self.proc.wait()
        await asyncio.gather(*self._readers)

    def kill(self) -> None:
        with suppress(ProcessLookupError):
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)


class ProcessRegistry:
    """In-memory handles to background sandbox processes, scoped by session.

    Handles live only for the agent process lifetime: sandboxes die with the
    parent, so nothing is persisted across restarts. Finished processes are
    kept for post-mortem log inspection; memory is bounded by the buffer cap.
    """

    def __init__(self) -> None:
        self._processes: dict[str, ManagedProcess] = {}
        self._counter = 0

    def register(self, handle: ManagedProcess) -> str:
        self._counter += 1
        process_id = f"p{self._counter}"
        self._processes[process_id] = handle
        return process_id

    def get(self, process_id: str, session_id: str) -> ManagedProcess:
        handle = self._processes.get(process_id)
        if handle is None or handle.session_id != session_id:
            raise ValueError(f"unknown process: {process_id}")
        return handle

    def list(self, session_id: str) -> list[tuple[str, ManagedProcess]]:
        return [
            (process_id, handle)
            for process_id, handle in self._processes.items()
            if handle.session_id == session_id
        ]

    async def shutdown(self) -> None:
        for handle in self._processes.values():
            handle.kill()
        for handle in list(self._processes.values()):
            await handle.wait(5)
        self._processes.clear()


class ProcessTool:
    """Inspect and control background sandbox processes promoted by shell."""

    def __init__(self, registry: ProcessRegistry, config: SandboxConfig) -> None:
        self._registry = registry
        self._config = config

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="process",
            description=(
                "Manage background sandbox processes. A shell command still running at "
                "its timeout is promoted to background and returns a process_id. "
                "Actions: list (all processes of this session), poll (status + output "
                "tail), log (full captured output), wait (block until exit, max 60s), "
                "kill. Handles are lost on agent restart."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "poll", "log", "wait", "kill"],
                    },
                    "process_id": {"type": "string"},
                    "timeout_seconds": {"type": "integer"},
                },
                "required": ["action"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        action = str(args.get("action", ""))
        if action == "list":
            return [
                self._summary(process_id, handle)
                for process_id, handle in self._registry.list(ctx.session_id)
            ]

        handle = self._registry.get(str(args.get("process_id", "")), ctx.session_id)
        process_id = str(args.get("process_id", ""))

        if action == "poll":
            return self._summary(process_id, handle) | self._tails(handle)
        if action == "log":
            limit = self._config.max_output_bytes
            return {
                "stdout": clip_text(handle.stdout.text(), limit),
                "stderr": clip_text(handle.stderr.text(), limit),
            }
        if action == "wait":
            requested = args.get("timeout_seconds", WAIT_MAX_SECONDS)
            timeout = max(1, min(int(requested), WAIT_MAX_SECONDS))
            await handle.wait(timeout)
            return self._summary(process_id, handle) | self._tails(handle)
        if action == "kill":
            handle.kill()
            await handle.wait(5)
            return self._summary(process_id, handle)
        raise ValueError(f"process: unknown action {action!r}")

    def _summary(self, process_id: str, handle: ManagedProcess) -> dict[str, Any]:
        return {
            "process_id": process_id,
            "command": clip_text(handle.command, 200),
            "running": handle.running,
            "exit_code": handle.exit_code,
            "elapsed_seconds": round(time.monotonic() - handle.started_at),
            "stdout_bytes": handle.stdout.total_bytes,
            "stderr_bytes": handle.stderr.total_bytes,
        }

    def _tails(self, handle: ManagedProcess) -> dict[str, str]:
        return {
            "stdout_tail": handle.stdout.text()[-POLL_TAIL_CHARS:],
            "stderr_tail": handle.stderr.text()[-POLL_TAIL_CHARS:],
        }
