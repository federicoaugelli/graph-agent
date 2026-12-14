from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from conftest import ScriptedLLMBackend
from graph_agent.config import AppConfig
from graph_agent.core.graph import WRAP_UP_INSTRUCTION, build_agent_graph
from graph_agent.core.metrics import reset_run_metrics, start_run_metrics
from graph_agent.core.state import AgentState
from graph_agent.events import (
    ApprovalRequestEvent,
    DoneEvent,
    ErrorEvent,
    Event,
    FileEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from graph_agent.models.llm import StreamChunk, ToolCallRequest
from graph_agent.tools.base import ToolContext, ToolRegistry, ToolSpec

_EVENT_TYPES = (
    ApprovalRequestEvent,
    DoneEvent,
    ErrorEvent,
    FileEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)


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


class SendFileTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="send_file",
            description="Send a file.",
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return FileEvent(path="/ws/a.txt", caption="ecco")


class BigOutputTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="big",
            description="Return a huge output.",
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return "HEAD" + "m" * 60_000 + "TAIL"


def make_state(input_text: str) -> AgentState:
    return {
        "messages": [HumanMessage(content=input_text)],
        "session_id": "test",
        "iterations": 0,
        "pending_approval": None,
    }


async def collect_custom_events(graph: Any, state: AgentState) -> list[Event]:
    events: list[Event] = []
    async for chunk in graph.astream(state, stream_mode="custom"):
        if isinstance(chunk, dict):
            event = chunk.get("event")
            if isinstance(event, _EVENT_TYPES):
                events.append(event)
    return events


async def test_graph_emits_text_event(app_config: AppConfig) -> None:
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="hello", finish_reason="stop")]])
    graph = build_agent_graph(backend, ToolRegistry(), app_config)

    events = await collect_custom_events(graph, make_state("hi"))

    assert len(events) == 1
    assert isinstance(events[0], TokenEvent)
    assert events[0].delta == "hello"


async def test_graph_reports_empty_model_reply(app_config: AppConfig) -> None:
    backend = ScriptedLLMBackend([[StreamChunk(finish_reason="length"), StreamChunk()]])
    graph = build_agent_graph(backend, ToolRegistry(), app_config)

    events = await collect_custom_events(graph, make_state("hi"))

    assert len(events) == 1
    assert isinstance(events[0], ErrorEvent)
    assert events[0].code == "llm_error"
    assert "length" in events[0].message


async def test_graph_runs_tool_loop(app_config: AppConfig) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())

    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="call_1", name="echo", args={"text": "hi"})],
                    finish_reason="tool_calls",
                )
            ],
            [StreamChunk(delta_text="done", finish_reason="stop")],
        ]
    )

    graph = build_agent_graph(backend, registry, app_config)
    events = await collect_custom_events(graph, make_state("echo hi"))

    assert [type(event) for event in events] == [ToolCallEvent, ToolResultEvent, TokenEvent]
    assert isinstance(events[1], ToolResultEvent)
    assert events[1].result == "hi"
    assert events[1].is_error is False
    assert len(backend.calls) == 2


async def test_graph_emits_file_event_instead_of_tool_result(app_config: AppConfig) -> None:
    registry = ToolRegistry()
    registry.register(SendFileTool())

    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="call_1", name="send_file", args={})],
                    finish_reason="tool_calls",
                )
            ],
            [StreamChunk(delta_text="done", finish_reason="stop")],
        ]
    )

    graph = build_agent_graph(backend, registry, app_config)
    events = await collect_custom_events(graph, make_state("manda"))

    assert [type(event) for event in events] == [ToolCallEvent, FileEvent, TokenEvent]
    assert isinstance(events[1], FileEvent)
    assert events[1].path == "/ws/a.txt"
    assert events[1].caption == "ecco"


async def test_graph_respects_max_iterations(app_config: AppConfig) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())

    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallRequest(id=f"call_{index}", name="echo", args={"text": "x"})
                    ],
                    finish_reason="tool_calls",
                )
            ]
            for index in range(10)
        ]
        + [[StreamChunk(delta_text="riepilogo", finish_reason="stop")]]
    )

    graph = build_agent_graph(backend, registry, app_config, max_iterations=2)
    await collect_custom_events(graph, make_state("loop"))

    assert len(backend.calls) == 3


def _pending_ids(messages: list[BaseMessage]) -> list[str]:
    pending: list[str] = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            pending = [str(call["id"]) for call in message.tool_calls]
        elif isinstance(message, ToolMessage):
            if str(message.tool_call_id) in pending:
                pending.remove(str(message.tool_call_id))
        elif pending:
            return pending
    return pending


async def test_agent_repairs_dangling_tool_calls_before_calling_model(
    app_config: AppConfig,
) -> None:
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="ok", finish_reason="stop")]])
    graph = build_agent_graph(backend, ToolRegistry(), app_config)
    state: AgentState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "echo", "args": {}, "type": "tool_call"}],
            ),
            HumanMessage(content="next"),
        ],
        "session_id": "test",
        "iterations": 0,
    }

    await collect_custom_events(graph, state)

    assert _pending_ids(backend.calls[0]) == []


def _looping_backend(tool_rounds: int, wrap_up: str | None) -> ScriptedLLMBackend:
    responses: list[list[StreamChunk]] = [
        [
            StreamChunk(
                tool_calls=[
                    ToolCallRequest(id=f"call_{index}", name="echo", args={"text": f"x{index}"})
                ],
                finish_reason="tool_calls",
            )
        ]
        for index in range(tool_rounds)
    ]
    if wrap_up is not None:
        responses.append([StreamChunk(delta_text=wrap_up, finish_reason="stop")])
    return ScriptedLLMBackend(responses)


async def test_cap_lands_with_model_wrap_up_summary(app_config: AppConfig) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    backend = _looping_backend(2, "Limit reached. Done: probes. Remaining: integration.")

    graph = build_agent_graph(backend, registry, app_config, max_iterations=2)
    events = await collect_custom_events(graph, make_state("loop"))

    assert isinstance(events[-1], TokenEvent)
    assert events[-1].delta == "Limit reached. Done: probes. Remaining: integration."
    assert len(backend.calls) == 3
    wrap_up_call = backend.calls[-1]
    assert wrap_up_call[-1].content == WRAP_UP_INSTRUCTION
    assert [m.tool_call_id for m in wrap_up_call if isinstance(m, ToolMessage)] == [
        "call_0",
        "call_1",
    ]


async def test_cap_falls_back_to_canned_notice_when_wrap_up_fails(
    app_config: AppConfig,
) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    backend = _looping_backend(2, None)

    graph = build_agent_graph(backend, registry, app_config, max_iterations=2)
    events = await collect_custom_events(graph, make_state("loop"))

    assert isinstance(events[-1], TokenEvent)
    assert "maximum" in events[-1].delta
    assert "2" in events[-1].delta


async def _invoke_with_metrics(graph: Any, state: AgentState) -> dict[str, Any]:
    _metrics, token = start_run_metrics()
    try:
        return await graph.ainvoke(state)
    finally:
        reset_run_metrics(token)


async def test_budget_notice_injected_near_cap(app_config: AppConfig) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    backend = _looping_backend(4, None)
    backend.responses.append([StreamChunk(delta_text="done", finish_reason="stop")])

    graph = build_agent_graph(backend, registry, app_config, max_iterations=5)
    result = await _invoke_with_metrics(graph, make_state("loop"))

    notices = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and "[iteration budget: 4/5" in str(message.content)
    ]
    assert len(notices) == 1


async def test_budget_notice_disabled_by_zero_ratio(app_config: AppConfig) -> None:
    app_config.agent.budget_notice_ratio = 0.0
    registry = ToolRegistry()
    registry.register(EchoTool())
    backend = _looping_backend(4, None)
    backend.responses.append([StreamChunk(delta_text="done", finish_reason="stop")])

    graph = build_agent_graph(backend, registry, app_config, max_iterations=5)
    result = await _invoke_with_metrics(graph, make_state("loop"))

    assert not any("[iteration budget" in str(message.content) for message in result["messages"])


async def test_large_tool_output_clipped_with_spill(app_config: AppConfig) -> None:
    registry = ToolRegistry()
    registry.register(BigOutputTool())
    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="c1", name="big", args={})],
                    finish_reason="tool_calls",
                )
            ],
            [StreamChunk(delta_text="done", finish_reason="stop")],
        ]
    )

    graph = build_agent_graph(backend, registry, app_config)
    result = await graph.ainvoke(make_state("big"))

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    content = str(tool_messages[0].content)
    assert len(content) <= app_config.agent.max_tool_output_chars
    assert content.startswith("HEAD")
    assert content.endswith("TAIL")
    spill_dir = app_config.agent.workspace / ".tool-output"
    files = list(spill_dir.glob("tool-*.txt"))
    assert len(files) == 1
    assert files[0].read_text() == "HEAD" + "m" * 60_000 + "TAIL"
    assert str(files[0]) in content
