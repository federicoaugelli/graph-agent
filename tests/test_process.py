from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from graph_agent.config import AppConfig, SandboxConfig
from graph_agent.tools.base import ToolContext
from graph_agent.tools.process import (
    ManagedProcess,
    ProcessRegistry,
    ProcessTool,
    _OutputBuffer,
)


async def spawn(
    command: str, session_id: str = "s1", buffer_bytes: int = 1_000_000
) -> ManagedProcess:
    proc = await asyncio.create_subprocess_exec(
        "/bin/sh",
        "-c",
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    return ManagedProcess(proc, command, session_id, buffer_bytes)


def make_ctx(app_config: AppConfig, session_id: str = "s1") -> ToolContext:
    return ToolContext(session_id=session_id, workspace=Path("/tmp/ws"), config=app_config)


def test_output_buffer_drops_oldest_past_cap() -> None:
    buffer = _OutputBuffer(10)

    buffer.append(b"0123456789")
    buffer.append(b"abc")

    assert buffer.text() == "3456789abc"
    assert buffer.total_bytes == 13


async def test_managed_process_captures_output_and_exit_code() -> None:
    handle = await spawn("echo hi; echo err >&2; exit 3")

    assert await handle.wait(5)
    assert handle.stdout.text() == "hi\n"
    assert handle.stderr.text() == "err\n"
    assert handle.exit_code == 3
    assert not handle.running


async def test_wait_timeout_leaves_process_running() -> None:
    handle = await spawn("sleep 0.3; echo late")

    assert not await handle.wait(0.05)
    assert handle.running
    assert await handle.wait(5)
    assert handle.stdout.text() == "late\n"


async def test_kill_stops_process_group() -> None:
    handle = await spawn("sleep 30")

    handle.kill()

    assert await handle.wait(5)
    assert not handle.running
    assert handle.exit_code != 0


async def test_registry_scopes_handles_by_session() -> None:
    registry = ProcessRegistry()
    handle = await spawn("true")
    process_id = registry.register(handle)

    assert registry.get(process_id, "s1") is handle
    assert registry.list("s1") == [(process_id, handle)]
    assert registry.list("other") == []
    with pytest.raises(ValueError):
        registry.get(process_id, "other")
    with pytest.raises(ValueError):
        registry.get("nope", "s1")

    await registry.shutdown()


async def test_registry_shutdown_kills_running_processes() -> None:
    registry = ProcessRegistry()
    handle = await spawn("sleep 30")
    registry.register(handle)

    await registry.shutdown()

    assert not handle.running
    assert registry.list("s1") == []


async def test_process_tool_list_poll_log_wait_kill(app_config: AppConfig) -> None:
    registry = ProcessRegistry()
    tool = ProcessTool(registry, SandboxConfig())
    ctx = make_ctx(app_config)
    handle = await spawn("echo out; echo err >&2; sleep 30")
    process_id = registry.register(handle)
    for _ in range(100):
        if handle.stdout.total_bytes and handle.stderr.total_bytes:
            break
        await asyncio.sleep(0.02)

    listed = await tool.execute({"action": "list"}, ctx)
    assert listed[0]["process_id"] == process_id
    assert listed[0]["running"] is True

    polled = await tool.execute({"action": "poll", "process_id": process_id}, ctx)
    assert polled["running"] is True

    killed = await tool.execute({"action": "kill", "process_id": process_id}, ctx)
    assert killed["running"] is False

    logged = await tool.execute({"action": "log", "process_id": process_id}, ctx)
    assert logged["stdout"] == "out\n"
    assert logged["stderr"] == "err\n"

    waited = await tool.execute(
        {"action": "wait", "process_id": process_id, "timeout_seconds": 5}, ctx
    )
    assert waited["running"] is False
    assert "out" in waited["stdout_tail"]

    await registry.shutdown()


async def test_process_tool_rejects_unknown_action_and_process(app_config: AppConfig) -> None:
    registry = ProcessRegistry()
    tool = ProcessTool(registry, SandboxConfig())
    ctx = make_ctx(app_config)

    with pytest.raises(ValueError):
        await tool.execute({"action": "explode"}, ctx)
    with pytest.raises(ValueError):
        await tool.execute({"action": "poll", "process_id": "p9"}, ctx)


async def test_process_tool_hides_other_sessions_processes(app_config: AppConfig) -> None:
    registry = ProcessRegistry()
    tool = ProcessTool(registry, SandboxConfig())
    handle = await spawn("sleep 30", session_id="s1")
    process_id = registry.register(handle)

    with pytest.raises(ValueError):
        await tool.execute({"action": "poll", "process_id": process_id}, make_ctx(app_config, "s2"))

    await registry.shutdown()


async def test_shell_result_exposes_background_handle(app_config: AppConfig) -> None:
    from graph_agent.tools.shell import ExecResult, ShellTool

    class PromotingRunner:
        async def run(self, command: str, **kwargs: Any) -> ExecResult:
            return ExecResult(stdout="partial", stderr="promoted", exit_code=None, process_id="p1")

    tool = ShellTool(app_config.sandbox, runner=PromotingRunner())

    result = await tool.execute({"command": "sleep 100"}, make_ctx(app_config))

    assert result["process_id"] == "p1"
    assert result["status"] == "running_in_background"
    assert result["exit_code"] is None
