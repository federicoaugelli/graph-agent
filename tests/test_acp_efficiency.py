from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
from acp import Client, RequestError, schema
from langchain_core.messages import BaseMessage

from conftest import ScriptedLLMBackend, fake_text_response
from graph_agent.config import AppConfig
from graph_agent.core.compaction import SUMMARY_PREFIX
from graph_agent.core.service import AgentService
from graph_agent.models.llm import StreamChunk, ToolCallRequest
from graph_agent.transports.acp.agent import GraphACP


class ClientLog:
    def __init__(self) -> None:
        self.updates: list[Any] = []

    async def session_update(self, session_id: str, update: Any) -> None:
        self.updates.append(update)


def block(value: str) -> schema.TextContentBlock:
    return schema.TextContentBlock(text=value)


async def initialize(agent: GraphACP) -> ClientLog:
    client = ClientLog()
    agent.on_connect(cast(Client, client))
    await agent.initialize(1, client_info=schema.Implementation(name="openbot", version="1"))
    return client


async def test_model_probe_does_not_boot_the_brain_or_touch_workspace(
    app_config: AppConfig, tmp_path: Path
) -> None:
    workspace = tmp_path / "probe"
    workspace.mkdir()
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        await initialize(agent)
        chat = await agent.new_session(str(workspace), mcp_servers=[])
        assert chat.config_options[0].current_value == "fake-brain"
        await agent.close_session(chat.session_id)
    assert not list(workspace.iterdir())


async def test_acp_preserves_current_context_once_across_reload(
    app_config: AppConfig, tmp_path: Path
) -> None:
    backend = fake_text_response("ok")
    service = AgentService(app_config)
    await service.setup(backend)
    first = block("<openbot-developer-instructions>original</openbot-developer-instructions>")
    change = block("<openbot-developer-instructions>updated</openbot-developer-instructions>")
    memory = block("<openbot_saved_memories>facts</openbot_saved_memories>")
    query = block("same question")
    try:
        async with GraphACP(service, workspace=tmp_path) as agent:
            log = await initialize(agent)
            key = (await agent.new_session(str(tmp_path))).session_id
            await agent.prompt([first, memory, query], key)
            await agent.prompt([first, memory, query], key)
            assert sum(m.text.count("original") for m in backend.calls[-1]) == 1
            await agent.close_session(key)
            log.updates.clear()
            await agent.load_session(str(tmp_path), key)
            assert [u.content.text for u in log.updates if hasattr(u, "content")] == [
                query.text,
                "ok",
            ] * 2
            assert any(isinstance(u, schema.AvailableCommandsUpdate) for u in log.updates)
            await agent.prompt([change, query], key)
            await agent.prompt([block("next")], key)
            history = "\n".join(m.text for m in backend.calls[-1])
            assert "original" not in history
            assert history.count("updated") == history.count("facts") == 1
            assert history.count(query.text) == 3
            assert not any(m.type == "system" and "updated" in m.text for m in backend.calls[-1])
            await agent.prompt([first], key)
            assert backend.calls[-1][-1].text == first.text
    finally:
        await service.shutdown()


async def test_late_bound_tools_still_use_the_native_call_path(
    app_config: AppConfig, tmp_path: Path
) -> None:
    schemas: list[list[str]] = []

    class Backend(ScriptedLLMBackend):
        async def astream(
            self, messages: list[BaseMessage], tools: list[dict[str, Any]] | None = None
        ) -> AsyncIterator[StreamChunk]:
            schemas.append([s["function"]["name"] for s in tools or []])
            async for chunk in super().astream(messages, tools):
                yield chunk

    target = "mcp__team__lookup_42"
    calls: list[str] = []

    class Host(ClientLog):
        async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, str]:
            assert method == "graph_agent/tool"
            calls.append(params["name"])
            return {"result": "found"}

    backend = Backend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest("a", "search_tools", {"query": "lookup_42"})]
                )
            ],
            [StreamChunk(tool_calls=[ToolCallRequest("b", target, {})])],
            [StreamChunk(delta_text="ok")],
            [StreamChunk(delta_text="other")],
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    specs = [{"name": f"mcp__team__lookup_{i}", "description": "data " * 120} for i in range(100)]
    binding = {"handle": "test", "tools": specs}
    try:
        async with GraphACP(service, workspace=None) as agent:
            agent.on_connect(cast(Client, Host()))
            a = await agent.new_session(str(tmp_path), graphAgentBridge=binding)
            b = await agent.new_session(str(tmp_path), graphAgentBridge=binding)
            await agent.prompt([block("lookup")], a.session_id)
            await agent.prompt([block("other")], b.session_id)
            assert "search_tools" in schemas[0] and "filesystem" in schemas[0]
            assert target not in schemas[0] and target not in schemas[-1]
            assert target in schemas[1] and len(schemas[1]) < 20
            assert calls == [target]
            assert backend.calls[2][-1].content == "found"
    finally:
        await service.shutdown()


async def test_local_session_uses_one_final_checkpoint_for_multiple_steps(
    app_config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = ScriptedLLMBackend(
        [
            [StreamChunk(tool_calls=[ToolCallRequest("a", "filesystem", {"action": "list_dir"})])],
            [StreamChunk(delta_text="hi", prompt_tokens=301, completion_tokens=2)],
        ]
    )
    monkeypatch.setattr("graph_agent.core.service.OpenAICompatBackend", lambda _: backend)
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        client = await initialize(agent)
        key = (await agent.new_session(str(tmp_path))).session_id
        await agent.prompt([block("list")], key)
        assert agent.service.config.sandbox.workspace_only
        assert "schedule" not in agent.service.registry.names()
        thread = agent.chats[key].thread
        assert [u.used for u in client.updates if u.session_update == "usage_update"] == [303]
        with sqlite3.connect(agent.service.config.agent.checkpointer_db) as db:
            count = db.execute(
                "SELECT count(*) FROM checkpoints WHERE thread_id = ?", (thread,)
            ).fetchone()[0]
            assert count <= 2
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        client = await initialize(agent)
        await agent.load_session(str(tmp_path), key)
        assert [
            u.content.text for u in client.updates if isinstance(u, schema.AgentMessageChunk)
        ] == ["hi"]
        assert [(u.used, u.size) for u in client.updates if isinstance(u, schema.UsageUpdate)] == [
            (303, 64_000)
        ]


async def test_acp_compaction_runs_before_the_window_fills(
    app_config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = ScriptedLLMBackend(
        [
            *[
                [StreamChunk(delta_text="ok", prompt_tokens=32_000, completion_tokens=1)]
                for _ in range(7)
            ],
            [StreamChunk(delta_text="last", prompt_tokens=47_999, completion_tokens=1)],
            [StreamChunk(delta_text="summary")],
            [StreamChunk(delta_text="answer", prompt_tokens=310, completion_tokens=2)],
        ]
    )
    monkeypatch.setattr("graph_agent.core.service.OpenAICompatBackend", lambda _: backend)
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        log = await initialize(agent)
        key = (await agent.new_session(str(tmp_path))).session_id
        for i in range(8):
            await agent.prompt([block(f"query {i}")], key)
        assert len(backend.calls) == 8
        assert agent.service.config.agent.compaction_keep_messages == 12
        assert app_config.agent.compaction_keep_messages == 20
        await agent.prompt([block("next")], key)
        assert [m.text for m in backend.calls[-2][1:]] == [
            "query 0",
            "ok",
            "query 1",
            "ok",
            "query 2",
        ]
        assert any(m.text == SUMMARY_PREFIX + "summary" for m in backend.calls[-1])
        assert [u.content.text for u in log.updates if isinstance(u, schema.AgentMessageChunk)][
            -2:
        ] == ["*Contesto compattato automaticamente.*\n\n", "answer"]
        usage = [(u.used, u.size) for u in log.updates if isinstance(u, schema.UsageUpdate)]
        assert usage[-2:] == [(48_000, 64_000), (312, 64_000)]


@pytest.mark.parametrize("command", ["/compact", "!compact"])
async def test_manual_compact_uses_the_active_model_and_preserves_host_context(
    app_config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    app_config.acp.models = ["nano", "mini", "pro", "max"]
    app_config.acp.compaction_keep_messages = 2
    default = fake_text_response("ok")
    nano = fake_text_response("local summary")
    monkeypatch.setattr(
        "graph_agent.core.service.OpenAICompatBackend",
        lambda cfg: nano if cfg.model == "nano" else default,
    )
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        log = await initialize(agent)
        session = await agent.new_session(str(tmp_path))
        key = session.session_id
        assert [o.value for o in session.config_options[0].options] == [
            "fake-brain",
            "nano",
            "mini",
            "pro",
            "max",
        ]
        assert any(
            isinstance(u, schema.AvailableCommandsUpdate)
            and [c.name for c in u.available_commands] == ["compact"]
            for u in log.updates
        )
        host = block("<openbot_saved_memories>facts</openbot_saved_memories>")
        await agent.prompt([host, block("one")], key)
        await agent.prompt([block("two")], key)
        await agent.set_config_option(key, "model", "nano")
        log.updates.clear()
        await agent.prompt([host, block(command)], key)
        assert len(default.calls) == 2
        assert len(nano.calls) == 1
        assert [m.text for m in nano.calls[0][1:]] == ["one", "ok"]
        history = await agent.service.thread_messages(agent.chats[key].thread)
        assert [m.text for m in history] == [
            SUMMARY_PREFIX + "local summary",
            host.text,
            "two",
            "ok",
        ]
        assert any(isinstance(u, schema.UsageUpdate) and u.size == 64_000 for u in log.updates)
        await agent.prompt([block(command)], key)
        assert len(nano.calls) == 1
        await agent.prompt([block("/compact please")], key)
        assert nano.calls[-1][-1].text == "/compact please"


async def test_model_selection_is_scoped_to_one_chat(
    app_config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_config.acp.models = ["extra"]
    monkeypatch.setattr(
        "graph_agent.core.service.OpenAICompatBackend", lambda cfg: fake_text_response(cfg.model)
    )
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        log = await initialize(agent)
        a = await agent.new_session(str(tmp_path))
        b = await agent.new_session(str(tmp_path))
        with pytest.raises(RequestError):
            await agent.set_config_option(a.session_id, "model", "unknown")
        response = await agent.set_config_option(a.session_id, "model", "extra")
        assert response.config_options[0].current_value == "extra"
        await agent.prompt([block("one")], a.session_id)
        await agent.prompt([block("two")], b.session_id)
        assert [u.content.text for u in log.updates if hasattr(u, "content")] == [
            "extra",
            "fake-brain",
        ]


async def test_acp_handles_large_turns_without_filling_the_checkpoint(
    app_config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_config.models.brain.max_tokens = 8192
    backend = ScriptedLLMBackend(
        [
            [StreamChunk(delta_text="ok", prompt_tokens=48_000, completion_tokens=1)],
            [StreamChunk(delta_text="short summary")],
            [StreamChunk(delta_text="answer")],
        ]
    )
    monkeypatch.setattr("graph_agent.core.service.OpenAICompatBackend", lambda _: backend)
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        await initialize(agent)
        key = (await agent.new_session(str(tmp_path))).session_id
        with pytest.raises(RequestError):
            await agent.prompt([block("x" * 300_000)], key)
        assert not backend.calls
        await agent.prompt([block("large first turn")], key)
        await agent.prompt([block("next")], key)
        assert [m.text for m in backend.calls[1][1:]] == ["large first turn", "ok"]
        assert [m.text for m in backend.calls[-1][-2:]] == [
            SUMMARY_PREFIX + "short summary",
            "next",
        ]


async def test_local_acp_resumes_after_denied_permission(
    app_config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Deny(ClientLog):
        async def request_permission(self, **kwargs: Any) -> Any:
            return schema.RequestPermissionResponse(
                outcome=schema.AllowedOutcome(option_id="deny", outcome="selected")
            )

    backend = ScriptedLLMBackend(
        [
            [StreamChunk(tool_calls=[ToolCallRequest("safe", "shell", {"command": "false"})])],
            [StreamChunk(delta_text="denied")],
            [StreamChunk(delta_text="next")],
        ]
    )
    monkeypatch.setattr("graph_agent.core.service.OpenAICompatBackend", lambda _: backend)
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        agent.on_connect(cast(Client, Deny()))
        key = (await agent.new_session(str(tmp_path))).session_id
        await agent.prompt([block("run")], key)
        assert "denied" in backend.calls[-1][-1].text
        await agent.prompt([block("next")], key)
        assert backend.calls[-1][-1].text == "next"


async def test_acp_context_not_interpreted_in_generic_client(
    app_config: AppConfig, tmp_path: Path
) -> None:
    service = AgentService(app_config)
    backend = fake_text_response("done")
    await service.setup(backend)
    try:
        async with GraphACP(service, workspace=tmp_path) as agent:
            agent.on_connect(cast(Client, ClientLog()))
            key = (await agent.new_session(str(tmp_path))).session_id
            for _ in range(2):
                await agent.prompt(
                    [
                        block("<openbot_saved_memories>literal</openbot_saved_memories>"),
                        block("test"),
                    ],
                    key,
                )
            assert sum(m.text.count("literal") for m in backend.calls[-1]) == 2
    finally:
        await service.shutdown()


async def test_agent_state_is_not_readable_as_a_workspace_file(
    app_config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from graph_agent.tools.base import ToolContext

    monkeypatch.setattr(
        "graph_agent.core.service.OpenAICompatBackend", lambda _: fake_text_response("ok")
    )
    async with GraphACP(workspace=None, local_config=app_config) as agent:
        await initialize(agent)
        key = (await agent.new_session(str(tmp_path))).session_id
        await agent.prompt([block("hi")], key)
        service = agent.service
        ctx = ToolContext(key, tmp_path, service.config)
        path = service.config.agent.checkpointer_db
        alias = tmp_path / "alias"
        alias.symlink_to(path)
        for name in ["send_file", "filesystem"]:
            for target in [path, alias]:
                with pytest.raises(ValueError, match="private"):
                    await service.registry.get(name).execute(
                        {"action": "read_file", "path": str(target)}, ctx
                    )


async def test_routine_only_sees_its_own_tools_and_restores_chat(
    app_config: AppConfig, tmp_path: Path
) -> None:
    seen: list[list[str]] = []

    class Inspect(ScriptedLLMBackend):
        async def astream(
            self, messages: list[BaseMessage], tools: list[dict[str, Any]] | None = None
        ) -> AsyncIterator[StreamChunk]:
            seen.append([tool["function"]["name"] for tool in tools or []])
            yield StreamChunk(delta_text="ok")

    app_config.acp.routine_tools = {"report": ["filesystem"]}
    service = AgentService(app_config)
    await service.setup(Inspect([]))
    try:
        async with GraphACP(service, workspace=tmp_path) as agent:
            await initialize(agent)
            key = (await agent.new_session(str(tmp_path))).session_id
            routine = (
                "Continue this OpenBot conversation.\nThis routine run has its own session.\n"
                "Execute one run of an existing OpenBot routine now.\nRoutine name: report\n"
                "--- routine task ---\nRead the report"
            )
            await agent.prompt([block(routine)], key)
            await agent.prompt([block("Routine name: report")], key)
        assert seen[0] == ["filesystem"]
        assert "shell" in seen[1]
    finally:
        await service.shutdown()
