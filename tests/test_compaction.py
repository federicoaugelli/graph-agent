from __future__ import annotations

from collections.abc import AsyncIterator

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately

from conftest import ScriptedLLMBackend
from graph_agent.config import AppConfig
from graph_agent.core.compaction import (
    SUMMARY_INSTRUCTIONS,
    SUMMARY_PREFIX,
    compact,
    estimate_context_tokens,
)
from graph_agent.core.service import AgentService
from graph_agent.events import Event
from graph_agent.models.llm import StreamChunk


def humans(*contents: str) -> list[BaseMessage]:
    return [HumanMessage(content=content) for content in contents]


async def test_no_compaction_under_limit() -> None:
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="unused")]])

    result = await compact(backend, humans("a", "b", "c", "d"), token_limit=10_000, keep=2)

    assert result is None
    assert backend.calls == []


async def test_disabled_when_limit_is_zero() -> None:
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="unused")]])

    result = await compact(backend, humans("a", "b", "c", "d"), token_limit=0, keep=1)

    assert result is None
    assert backend.calls == []


async def test_compaction_triggers_at_the_exact_threshold() -> None:
    messages = humans("old", "new")
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="summary")]])
    result = await compact(backend, messages, token_limit=estimate_context_tokens(messages), keep=1)
    assert result is not None


async def test_empty_summary_preserves_history() -> None:
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="  ", finish_reason="stop")]])

    assert await compact(backend, humans("a", "b", "c"), token_limit=1, keep=1) is None


async def test_compaction_summarizes_oldest_messages() -> None:
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="riassunto", finish_reason="stop")]])

    result = await compact(backend, humans("a", "b", "c", "d"), token_limit=1, keep=2)

    assert result is not None
    assert isinstance(result[0], RemoveMessage)
    assert isinstance(result[1], SystemMessage)
    assert result[1].content == f"{SUMMARY_PREFIX}riassunto"
    assert [message.content for message in result[2:]] == ["c", "d"]

    summarization_call = backend.calls[0]
    assert summarization_call[0].content == SUMMARY_INSTRUCTIONS
    assert [message.content for message in summarization_call[1:]] == ["a", "b"]


async def test_split_never_lands_on_a_tool_message() -> None:
    messages: list[BaseMessage] = [
        HumanMessage(content="hi"),
        AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "x", "args": {}, "type": "tool_call"}],
        ),
        ToolMessage(content="result", tool_call_id="1"),
        HumanMessage(content="next"),
    ]
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="riassunto", finish_reason="stop")]])

    result = await compact(backend, messages, token_limit=1, keep=2)

    assert result is not None
    kept = result[2:]
    assert len(kept) == 3
    assert isinstance(kept[0], AIMessage)


async def _drain(stream: AsyncIterator[Event]) -> None:
    async for _ in stream:
        pass


async def test_service_compacts_across_turns(app_config: AppConfig) -> None:
    app_config.agent.context_token_limit = 1
    app_config.agent.compaction_keep_messages = 1
    backend = ScriptedLLMBackend(
        [
            [StreamChunk(delta_text="risposta1", finish_reason="stop")],
            [StreamChunk(delta_text="riassunto", finish_reason="stop")],
            [StreamChunk(delta_text="risposta2", finish_reason="stop")],
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)

    await _drain(service.run("turni", "uno"))
    await _drain(service.run("turni", "due"))

    final_agent_call = [str(message.content) for message in backend.calls[-1]]
    assert any(SUMMARY_PREFIX in content for content in final_agent_call)

    await service.shutdown()


async def test_context_stats_counts_messages(app_config: AppConfig) -> None:
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="risposta", finish_reason="stop")]])
    service = AgentService(app_config)
    await service.setup(backend)

    await _drain(service.run("stat", "ciao"))
    count, tokens = await service.context_stats("stat")

    assert count >= 2
    assert tokens > 0

    await service.shutdown()


def _usage(input_tokens: int, output_tokens: int) -> dict[str, int]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def test_estimate_anchors_on_reported_usage() -> None:
    heavy = HumanMessage(content='{"data": [' + '"x",' * 10_000 + "]}")
    messages: list[BaseMessage] = [
        heavy,
        AIMessage(content="ok", usage_metadata=_usage(1000, 50)),
        HumanMessage(content="next"),
    ]

    estimate = estimate_context_tokens(messages)

    tail = count_tokens_approximately([HumanMessage(content="next")])
    assert estimate == 1050 + tail
    assert estimate < count_tokens_approximately(messages) // 4


def test_estimate_falls_back_without_usage() -> None:
    messages = humans("a", "b", "c")

    assert estimate_context_tokens(messages) == count_tokens_approximately(messages)


async def test_no_compaction_when_anchor_under_limit() -> None:
    heavy = HumanMessage(content='{"data": [' + '"x",' * 10_000 + "]}")
    messages: list[BaseMessage] = [
        heavy,
        AIMessage(content="ok", usage_metadata=_usage(1000, 50)),
        HumanMessage(content="next"),
    ]
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="unused")]])

    result = await compact(backend, messages, token_limit=5000, keep=1)

    assert result is None
    assert backend.calls == []


async def test_compaction_invalidates_kept_usage_anchors() -> None:
    messages: list[BaseMessage] = [
        HumanMessage(content="old"),
        AIMessage(content="kept", usage_metadata=_usage(90_000, 10)),
        HumanMessage(content="recent"),
    ]
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="riassunto", finish_reason="stop")]])

    result = await compact(backend, messages, token_limit=1, keep=2)

    assert result is not None
    kept_ai = result[2]
    assert isinstance(kept_ai, AIMessage)
    assert kept_ai.usage_metadata is None


async def test_context_stats_uses_reported_usage(app_config: AppConfig) -> None:
    reply = StreamChunk(
        delta_text="risposta", finish_reason="stop", prompt_tokens=1234, completion_tokens=10
    )
    backend = ScriptedLLMBackend([[reply]])
    service = AgentService(app_config)
    await service.setup(backend)

    await _drain(service.run("usage", "ciao"))
    _, tokens = await service.context_stats("usage")

    assert tokens == 1244

    await service.shutdown()


async def test_compact_session_forces_compaction(app_config: AppConfig) -> None:
    app_config.agent.compaction_keep_messages = 1
    backend = ScriptedLLMBackend(
        [
            [StreamChunk(delta_text="r1", finish_reason="stop")],
            [StreamChunk(delta_text="r2", finish_reason="stop")],
            [StreamChunk(delta_text="riassunto", finish_reason="stop")],
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)

    await _drain(service.run("force", "uno"))
    await _drain(service.run("force", "due"))
    count_before, _ = await service.context_stats("force")

    compacted = await service.compact_session("force")

    assert compacted is True
    count_after, _ = await service.context_stats("force")
    assert count_after < count_before

    await service.shutdown()


async def test_compact_restored_checkpoint_without_a_last_node(app_config: AppConfig) -> None:
    app_config.agent.compaction_keep_messages = 2
    backend = ScriptedLLMBackend([[StreamChunk(delta_text="summary")]])
    service = AgentService(app_config)
    await service.setup(backend)
    try:
        graph = await service._require_graph()
        await graph.aupdate_state(
            {"configurable": {"thread_id": "restored"}},
            {"messages": humans("old", "recent", "last"), "approval_mode": "manual"},
            as_node="__start__",
        )
        assert await service.compact_session("restored")
        assert [m.text for m in await service.thread_messages("restored")] == [
            SUMMARY_PREFIX + "summary",
            "recent",
            "last",
        ]
        assert await service.get_approval_mode("restored") == "manual"
    finally:
        await service.shutdown()


async def test_pinned_context_survives_compaction_without_entering_summary() -> None:
    from graph_agent.core.messages import context_message

    backend = ScriptedLLMBackend([[StreamChunk(delta_text="summary")]])
    pinned = context_message("test", "snapshot")
    result = await compact(backend, [pinned, *humans("old", "new")], token_limit=1, keep=1)
    assert result is not None
    assert [m.text for m in result[1:]] == [SUMMARY_PREFIX + "summary", "snapshot", "new"]
    assert [m.text for m in backend.calls[0][1:]] == ["old"]
