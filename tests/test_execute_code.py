from __future__ import annotations

import os
from typing import Any

import pytest

from graph_agent.config import AppConfig, CodeExecutionConfig, SandboxConfig
from graph_agent.events import FileEvent
from graph_agent.tools.base import ToolContext, ToolRegistry, ToolSpec
from graph_agent.tools.execute_code import ExecuteCodeTool, _ToolBridge


class EchoTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo",
            description="Echo text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return {"text": args["text"]}


class DangerousTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(name="danger", description="Needs approval.", requires_approval=True)

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return "boom"


class EventTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(name="eventy", description="Returns an event.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return FileEvent(path="/ws/a.txt")


class BrokenTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(name="broken", description="Always fails.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        raise RuntimeError("kaput")


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (EchoTool(), DangerousTool(), EventTool(), BrokenTool()):
        registry.register(tool)
    return registry


def make_ctx(app_config: AppConfig, approval_mode: str = "auto") -> ToolContext:
    return ToolContext(
        session_id="s1",
        workspace=app_config.agent.workspace,
        config=app_config,
        approval_mode=approval_mode,  # type: ignore[arg-type]
    )


def make_bridge(app_config: AppConfig, approval_mode: str = "auto") -> _ToolBridge:
    return _ToolBridge(make_registry(), make_ctx(app_config, approval_mode), CodeExecutionConfig())


def test_spec_requires_approval_by_default() -> None:
    tool = ExecuteCodeTool(CodeExecutionConfig(), SandboxConfig(), make_registry())
    assert tool.spec.name == "execute_code"
    assert tool.spec.requires_approval is True
    assert "code" in tool.spec.parameters["required"]


async def test_execute_rejects_empty_code(app_config: AppConfig) -> None:
    tool = ExecuteCodeTool(CodeExecutionConfig(), app_config.sandbox, make_registry())
    with pytest.raises(ValueError):
        await tool.execute({"code": "   "}, make_ctx(app_config))


async def test_bridge_runs_tool_and_counts_calls(app_config: AppConfig) -> None:
    bridge = make_bridge(app_config)

    response = await bridge._dispatch({"tool": "echo", "args": {"text": "hi"}})

    assert response == {"ok": True, "result": {"text": "hi"}}
    assert bridge.calls == 1


async def test_bridge_rejects_forbidden_and_unknown_tools(app_config: AppConfig) -> None:
    bridge = make_bridge(app_config)

    for name in ("execute_code", "delegate", "nope"):
        response = await bridge._dispatch({"tool": name, "args": {}})
        assert response["ok"] is False
    assert bridge.calls == 0


async def test_bridge_rejects_approval_tools_in_manual_mode(app_config: AppConfig) -> None:
    bridge = make_bridge(app_config, approval_mode="manual")

    response = await bridge._dispatch({"tool": "danger", "args": {}})

    assert response["ok"] is False
    assert "approval" in response["error"]
    assert bridge.calls == 0


async def test_bridge_allows_approval_tools_in_auto_mode(app_config: AppConfig) -> None:
    bridge = make_bridge(app_config, approval_mode="auto")

    response = await bridge._dispatch({"tool": "danger", "args": {}})

    assert response == {"ok": True, "result": "boom"}


async def test_bridge_caps_nested_calls(app_config: AppConfig) -> None:
    config = CodeExecutionConfig(max_nested_calls=2)
    bridge = _ToolBridge(make_registry(), make_ctx(app_config), config)

    for _ in range(2):
        assert (await bridge._dispatch({"tool": "echo", "args": {"text": "x"}}))["ok"]
    response = await bridge._dispatch({"tool": "echo", "args": {"text": "x"}})

    assert response["ok"] is False
    assert "budget" in response["error"]


async def test_bridge_reports_tool_errors_and_events(app_config: AppConfig) -> None:
    bridge = make_bridge(app_config)

    broken = await bridge._dispatch({"tool": "broken", "args": {}})
    assert broken["ok"] is False
    assert "kaput" in broken["error"]

    eventy = await bridge._dispatch({"tool": "eventy", "args": {}})
    assert eventy["ok"] is False
    assert "transport events" in eventy["error"]


live = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1",
    reason="live tests need bubblewrap: RUN_LIVE_TESTS=1",
)


@pytest.mark.integration
@live
async def test_script_calls_tools_through_bridge(app_config: AppConfig) -> None:
    app_config.agent.workspace.mkdir(parents=True, exist_ok=True)
    tool = ExecuteCodeTool(CodeExecutionConfig(), app_config.sandbox, make_registry())
    code = (
        "import ga_tools\n"
        "results = [ga_tools.call('echo', {'text': str(i)}) for i in range(3)]\n"
        "print([r['text'] for r in results])\n"
    )

    result = await tool.execute({"code": code}, make_ctx(app_config))

    assert result["exit_code"] == 0
    assert result["nested_calls"] == 3
    assert "['0', '1', '2']" in result["stdout"]
    assert not result["timed_out"]
    assert not list((app_config.agent.workspace / ".code-exec").glob("*"))


@pytest.mark.integration
@live
async def test_script_retry_helper_recovers(app_config: AppConfig) -> None:
    app_config.agent.workspace.mkdir(parents=True, exist_ok=True)

    class FlakyTool(EchoTool):
        def __init__(self) -> None:
            self.attempts = 0

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(name="flaky", description="Fails twice then works.")

        async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
            self.attempts += 1
            if self.attempts < 3:
                raise RuntimeError("transient")
            return {"text": "ok"}

    registry = ToolRegistry()
    registry.register(FlakyTool())
    tool = ExecuteCodeTool(CodeExecutionConfig(), app_config.sandbox, registry)
    code = "import ga_tools\nprint(ga_tools.call('flaky', {}, retries=3, retry_delay=0.1))\n"

    result = await tool.execute({"code": code}, make_ctx(app_config))

    assert result["exit_code"] == 0
    assert "'ok'" in result["stdout"]


@pytest.mark.integration
@live
async def test_script_timeout_is_killed(app_config: AppConfig) -> None:
    app_config.agent.workspace.mkdir(parents=True, exist_ok=True)
    tool = ExecuteCodeTool(CodeExecutionConfig(), app_config.sandbox, make_registry())

    result = await tool.execute(
        {"code": "import time; time.sleep(60)", "timeout_seconds": 1}, make_ctx(app_config)
    )

    assert result["timed_out"] is True
    assert "timed out" in result["stderr"]
    assert result["exit_code"] != 0


@pytest.mark.integration
@live
async def test_script_forbidden_nested_call_fails_cleanly(app_config: AppConfig) -> None:
    app_config.agent.workspace.mkdir(parents=True, exist_ok=True)
    registry = make_registry()
    registry.register(ExecuteCodeTool(CodeExecutionConfig(), app_config.sandbox, registry))
    tool = ExecuteCodeTool(CodeExecutionConfig(), app_config.sandbox, registry)
    code = "import ga_tools\nga_tools.call('execute_code', {'code': 'print(1)'})\n"

    result = await tool.execute({"code": code}, make_ctx(app_config))

    assert result["exit_code"] != 0
    assert "cannot be called from execute_code" in result["stderr"]
