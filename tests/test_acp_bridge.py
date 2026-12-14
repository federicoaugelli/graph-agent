from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from acp import RequestError
from acp.connection import Connection
from langchain_core.messages import ToolMessage

from conftest import ScriptedLLMBackend
from graph_agent.config import AppConfig
from graph_agent.core.service import AgentService
from graph_agent.models.llm import StreamChunk, ToolCallRequest
from graph_agent.transports.acp.bridge import HostBridge
from graph_agent.transports.acp.runtime import personal_listener

STUB = Path(__file__).with_name("mcp_stub_server.py").resolve()


async def test_personal_socket_uses_only_session_tools(
    app_config: AppConfig, tmp_path: Path
) -> None:
    service = AgentService(app_config)
    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallRequest("sample", "mcp__team__echo", {"text": "from OpenBot"})
                    ]
                )
            ],
            [StreamChunk(delta_text="delivered")],
        ]
    )
    await service.setup(backend)
    workspace = tmp_path / "openbot"
    workspace.mkdir()
    bridge = HostBridge(app_config, workspace)
    updates: list[dict[str, Any]] = []

    class Host:
        async def send_notification(self, method: str, params: dict[str, Any]) -> None:
            assert method == "session/update"
            updates.append(params["update"])

    bridge.host = cast(Connection, Host())
    sock = tmp_path / "peer.sock"
    try:
        async with asyncio.timeout(20), personal_listener(service, sock):
            reader, writer = await asyncio.open_unix_connection(sock)
            async with Connection(bridge.from_peer, writer, reader) as bridge.peer:
                caps = await bridge.from_host("initialize", {"protocolVersion": 1}, False)
                assert caps["agentCapabilities"]["loadSession"]
                request = {
                    "cwd": str(workspace),
                    "mcpServers": [
                        {
                            "name": "team",
                            "command": sys.executable,
                            "args": [str(STUB)],
                            "env": [],
                        }
                    ],
                }
                new = await bridge.from_host("session/new", request, False)
                model = new["configOptions"][0]
                assert model["type"] == "select"
                assert model["category"] == "model"
                assert model["currentValue"] == "fake-brain"
                selected = await bridge.from_host(
                    "session/set_config_option",
                    {"sessionId": new["sessionId"], "configId": "model", "value": "fake-brain"},
                    False,
                )
                assert selected["configOptions"][0] == model
                result = await bridge.from_host(
                    "session/prompt",
                    {
                        "sessionId": new["sessionId"],
                        "prompt": [{"type": "text", "text": "echo this"}],
                    },
                    False,
                )
                assert result["stopReason"] == "end_turn"
                assert [m.content for m in backend.calls[-1] if isinstance(m, ToolMessage)] == [
                    "echo: from OpenBot"
                ]
                assert "mcp__team__echo" not in service.registry.names()
                assert [u["sessionUpdate"] for u in updates] == [
                    "available_commands_update",
                    "tool_call",
                    "tool_call_update",
                    "agent_message_chunk",
                ]
                await bridge.from_host("session/close", new, False)
                assert not bridge.bindings
                with pytest.raises(RequestError):
                    await bridge.peer.send_request("session/new", request)
    finally:
        await service.shutdown()
