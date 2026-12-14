from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from acp import RequestError, schema

from conftest import FakeLLMBackend, fake_text_response
from graph_agent.config import AppConfig
from graph_agent.core.service import AgentService
from graph_agent.transports.acp.agent import GraphACP


class Recorder:
    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any) -> None:
        self.updates.append((session_id, update))


async def test_chat_isolation_and_reload(app_config: AppConfig, tmp_path: Path) -> None:
    backend = fake_text_response("reply")
    service = AgentService(app_config)
    await service.setup(backend)
    cwd = str(tmp_path)
    try:
        async with GraphACP(service, workspace=tmp_path) as agent:
            recorder = Recorder()
            agent.on_connect(recorder)  # type: ignore[arg-type]
            first = (await agent.new_session(cwd)).session_id
            second = (await agent.new_session(cwd)).session_id
            await agent.prompt([schema.TextContentBlock(text="private A")], first)
            await agent.prompt([schema.TextContentBlock(text="private B")], second)
            assert [m.content for m in backend.calls[-1] if m.type == "human"] == ["private B"]
            assert [
                s for s, u in recorder.updates if u.session_update == "agent_message_chunk"
            ] == [first, second]
    finally:
        await service.shutdown()
    restarted = AgentService(app_config)
    await restarted.setup(backend)
    try:
        async with GraphACP(restarted, workspace=tmp_path) as agent:
            agent.on_connect(recorder)  # type: ignore[arg-type]
            recorder.updates.clear()
            await agent.load_session(cwd, first)
            assert [u.content.text for _, u in recorder.updates if hasattr(u, "content")] == [
                "private A",
                "reply",
            ]
            with pytest.raises(RequestError):
                await agent.load_session(cwd, "shared:1")
            await agent.prompt([schema.TextContentBlock(text="again")], first)
            assert [m.content for m in backend.calls[-1] if m.type == "human"] == [
                "private A",
                "again",
            ]
    finally:
        await restarted.shutdown()


async def test_cancel_reaches_only_the_selected_turn(app_config: AppConfig, tmp_path: Path) -> None:
    class SlowBackend(FakeLLMBackend):
        async def astream(self, messages: Any, tools: Any = None) -> Any:
            if messages[-1].content == "slow":
                started.set()
                await asyncio.Event().wait()
            async for chunk in super().astream(messages, tools):
                yield chunk

    started = asyncio.Event()
    backend = SlowBackend(fake_text_response("done").script)
    service = AgentService(app_config)
    await service.setup(backend)
    try:
        async with GraphACP(service, workspace=tmp_path) as agent:
            agent.on_connect(Recorder())  # type: ignore[arg-type]
            first = (await agent.new_session(str(tmp_path))).session_id
            second = (await agent.new_session(str(tmp_path))).session_id
            slow = asyncio.create_task(agent.prompt([schema.TextContentBlock(text="slow")], first))
            await asyncio.wait_for(started.wait(), 5)
            await agent.cancel(first)
            assert (await asyncio.wait_for(slow, 5)).stop_reason == "cancelled"
            result = await agent.prompt([schema.TextContentBlock(text="fast")], second)
            assert result.stop_reason == "end_turn"
    finally:
        await service.shutdown()


async def test_new_prompt_after_cancelled_permission(app_config: AppConfig, tmp_path: Path) -> None:
    from conftest import ScriptedLLMBackend
    from graph_agent.models.llm import StreamChunk, ToolCallRequest

    waiting = asyncio.Event()

    class PermissionRecorder(Recorder):
        async def request_permission(self, **kwargs: Any) -> Any:
            waiting.set()
            await asyncio.Event().wait()

    backend = ScriptedLLMBackend(
        [
            [StreamChunk(tool_calls=[ToolCallRequest("approval", "shell", {"command": "true"})])],
            [StreamChunk(delta_text="new answer")],
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    try:
        async with GraphACP(service, workspace=tmp_path) as agent:
            agent.on_connect(PermissionRecorder())  # type: ignore[arg-type]
            key = (await agent.new_session(str(tmp_path))).session_id
            turn = asyncio.create_task(agent.prompt([schema.TextContentBlock(text="old")], key))
            await asyncio.wait_for(waiting.wait(), 5)
            await agent.cancel(key)
            assert (await turn).stop_reason == "cancelled"
            assert await service.pending_approval(agent.chats[key].thread) is None
            await agent.prompt([schema.TextContentBlock(text="new")], key)
            assert backend.calls[-1][-1].content == "new"
    finally:
        await service.shutdown()
