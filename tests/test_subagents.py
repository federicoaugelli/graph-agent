from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage

from conftest import ScriptedLLMBackend
from graph_agent.config import AppConfig, SubagentProfile
from graph_agent.core.service import AgentService
from graph_agent.events import DoneEvent, TokenEvent, ToolCallEvent, ToolResultEvent
from graph_agent.models.llm import StreamChunk, ToolCallRequest
from graph_agent.tools.base import ToolContext, ToolRegistry, ToolSpec


class EchoTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo",
            description="Echo input.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return args["text"]


class SlowBackend:
    async def acomplete(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> StreamChunk:
        await asyncio.sleep(2)
        return StreamChunk(delta_text="late", finish_reason="stop")

    async def astream(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        await asyncio.sleep(2)
        yield StreamChunk(delta_text="late", finish_reason="stop")


def _enable_research(config: AppConfig, tools: list[str] | None = None, timeout: int = 30) -> None:
    config.subagents.enabled = True
    config.subagents.profiles["research"] = SubagentProfile(
        description="Research helper.",
        model="fake-worker",
        tools=tools if tools is not None else ["echo"],
        max_iterations=6,
        timeout_seconds=timeout,
    )


def _brain(delegate_args: dict[str, Any], final: str) -> ScriptedLLMBackend:
    return ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="d1", name="delegate", args=delegate_args)],
                    finish_reason="tool_calls",
                )
            ],
            [StreamChunk(delta_text=final, finish_reason="stop")],
        ]
    )


def _worker_summary(text: str = "worker summary") -> ScriptedLLMBackend:
    return ScriptedLLMBackend([[StreamChunk(delta_text=text, finish_reason="stop")]])


async def test_delegate_returns_worker_summary(app_config: AppConfig) -> None:
    _enable_research(app_config)
    brain = _brain({"profile": "research", "task": "find X"}, "brain final")
    worker = _worker_summary()
    service = AgentService(app_config)
    await service.setup(brain, profile_backends={"research": worker})
    service.registry.register(EchoTool())

    events = [event async for event in service.run("s1", "research X")]

    results = [
        event for event in events if isinstance(event, ToolResultEvent) and event.name == "delegate"
    ]
    assert len(results) == 1
    assert results[0].result == "worker summary"
    assert results[0].is_error is False
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].final_text == "brain final"

    streamed_text = "".join(event.delta for event in events if isinstance(event, TokenEvent))
    assert streamed_text == "brain final"

    system = worker.calls[0][0]
    assert isinstance(system, SystemMessage)
    assert "Research helper." in str(system.content)
    assert "research X" not in [str(message.content) for message in worker.calls[0]]

    await service.shutdown()


async def test_worker_uses_own_tools_but_cannot_delegate(app_config: AppConfig) -> None:
    _enable_research(app_config)
    brain = _brain({"profile": "research", "task": "work"}, "brain final")
    worker = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="w1", name="echo", args={"text": "hi"})],
                    finish_reason="tool_calls",
                )
            ],
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallRequest(
                            id="w2",
                            name="delegate",
                            args={"profile": "research", "task": "recurse"},
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [StreamChunk(delta_text="worker done", finish_reason="stop")],
        ]
    )
    service = AgentService(app_config)
    await service.setup(brain, profile_backends={"research": worker})
    service.registry.register(EchoTool())

    events = [event async for event in service.run("s1", "go")]

    parent_calls = [event.name for event in events if isinstance(event, ToolCallEvent)]
    assert parent_calls == ["delegate"]
    results = [
        event for event in events if isinstance(event, ToolResultEvent) and event.name == "delegate"
    ]
    assert results[0].result == "worker done"
    assert results[0].is_error is False
    assert len(worker.calls) == 3

    await service.shutdown()


async def test_unknown_profile_is_error(app_config: AppConfig) -> None:
    _enable_research(app_config)
    brain = _brain({"profile": "nope", "task": "work"}, "recovered")
    service = AgentService(app_config)
    await service.setup(brain, profile_backends={"research": _worker_summary()})

    events = [event async for event in service.run("s1", "go")]

    results = [
        event for event in events if isinstance(event, ToolResultEvent) and event.name == "delegate"
    ]
    assert results[0].is_error is True
    assert "unknown subagent profile" in str(results[0].result)
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].final_text == "recovered"

    await service.shutdown()


async def test_worker_timeout_is_error(app_config: AppConfig) -> None:
    _enable_research(app_config, timeout=1)
    brain = _brain({"profile": "research", "task": "work"}, "recovered")
    service = AgentService(app_config)
    await service.setup(brain, profile_backends={"research": SlowBackend()})
    service.registry.register(EchoTool())

    events = [event async for event in service.run("s1", "go")]

    results = [
        event for event in events if isinstance(event, ToolResultEvent) and event.name == "delegate"
    ]
    assert results[0].is_error is True
    assert "timed out" in str(results[0].result)
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].final_text == "recovered"

    await service.shutdown()


async def test_worker_llm_error_is_tool_error(app_config: AppConfig) -> None:
    _enable_research(app_config)
    brain = _brain({"profile": "research", "task": "work"}, "recovered")
    worker = ScriptedLLMBackend([[StreamChunk(finish_reason="length")]])
    service = AgentService(app_config)
    await service.setup(brain, profile_backends={"research": worker})
    service.registry.register(EchoTool())

    events = [event async for event in service.run("s1", "go")]

    results = [
        event for event in events if isinstance(event, ToolResultEvent) and event.name == "delegate"
    ]
    assert results[0].is_error is True
    assert "failed" in str(results[0].result)
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].final_text == "recovered"

    await service.shutdown()


async def test_worker_approval_request_blocks_delegation(app_config: AppConfig) -> None:
    _enable_research(app_config, tools=["shell"])
    brain = _brain({"profile": "research", "task": "run ls"}, "handled directly")
    worker = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="w1", name="shell", args={"command": "ls"})],
                    finish_reason="tool_calls",
                )
            ],
        ]
    )
    service = AgentService(app_config)
    await service.setup(brain, profile_backends={"research": worker})

    events = [event async for event in service.run("s1", "go", approval_mode="manual")]

    results = [
        event for event in events if isinstance(event, ToolResultEvent) and event.name == "delegate"
    ]
    assert results[0].is_error is True
    assert "needs approval" in str(results[0].result)
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].final_text == "handled directly"
    assert await service.pending_approval("s1") is None

    await service.shutdown()


async def test_disabled_hides_delegate_and_guidance(app_config: AppConfig) -> None:
    service = AgentService(app_config)
    await service.setup(_worker_summary())
    assert "delegate" not in service.registry.names()
    assert service.default_system_prompt is None
    await service.shutdown()

    _enable_research(app_config)
    service = AgentService(app_config)
    await service.setup(_worker_summary(), profile_backends={"research": _worker_summary()})
    assert "delegate" in service.registry.names()
    assert service.default_system_prompt is not None
    assert "delegate" in service.default_system_prompt
    assert "explicitly" in service.default_system_prompt
    await service.shutdown()


async def test_run_subagent_is_reusable_across_threads(app_config: AppConfig) -> None:
    _enable_research(app_config)
    worker = ScriptedLLMBackend(
        [
            [StreamChunk(delta_text="first", finish_reason="stop")],
            [StreamChunk(delta_text="second", finish_reason="stop")],
        ]
    )
    service = AgentService(app_config)
    await service.setup(_worker_summary(), profile_backends={"research": worker})
    service.registry.register(EchoTool())

    for session_id, expected in [("child-a", "first"), ("child-b", "second")]:
        events = [
            event async for event in service.run_subagent("research", "task", session_id=session_id)
        ]
        assert isinstance(events[-1], DoneEvent)
        assert events[-1].final_text == expected

    await service.shutdown()


def test_registry_subset_filters_and_rejects_unknown() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    restricted = registry.subset(["echo"])
    assert restricted.names() == ["echo"]
    assert registry.names() == ["echo"]
    try:
        registry.subset(["missing"])
    except ValueError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown tool")
