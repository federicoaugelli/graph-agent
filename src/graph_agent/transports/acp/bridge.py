from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from uuid import uuid4

from acp import RequestError, spawn_stdio_connection, stdio_streams
from acp.connection import Connection
from pydantic import TypeAdapter

from graph_agent.config import AppConfig
from graph_agent.tools.base import ToolContext, resolve_within
from graph_agent.tools.filesystem import FilesystemTool
from graph_agent.transports.acp.tools import (
    FILE_LIMIT,
    ReadOpenBotAttachment,
    Server,
    SessionTools,
    transfer_folders,
)


@dataclass
class Binding:
    tools: SessionTools
    cwd: Path
    session_id: str = ""


class HostBridge:
    """Keep workspace tools on the OpenBot host and relay ACP to the personal service."""

    def __init__(self, config: AppConfig, workspace: Path | None = None) -> None:
        self.config = config
        self.workspace = workspace.resolve() if workspace is not None else None
        self.bindings: dict[str, Binding] = {}
        self.host: Connection
        self.peer: Connection

    async def from_host(self, method: str, params: Any, notification: bool) -> Any:
        if method.startswith("_graph_agent/"):
            raise RequestError.method_not_found(method)
        if notification:
            return await self.peer.send_notification(method, params)
        if method in {"session/new", "session/load", "session/resume"}:
            path = Path(params["cwd"])
            if not path.is_absolute() or not path.is_dir():
                raise RequestError.invalid_params(
                    {"reason": "Expected an absolute workspace directory"}
                )
            cwd = path.resolve()
            if self.workspace is None:
                self.workspace = cwd
            elif cwd != self.workspace:
                raise RequestError.invalid_params({"reason": "Unexpected workspace"})
            binding = Binding(SessionTools(), cwd)
            handle = uuid4().hex
            self.bindings[handle] = binding
            try:
                servers = TypeAdapter(list[Server]).validate_python(params.get("mcpServers", []))
                await binding.tools.open(servers, cwd)
                fs = FilesystemTool(cwd)
                binding.tools.tools["openbot_workspace"] = fs
                roots = transfer_folders(params.get("additionalDirectories"))
                if roots:
                    reader = ReadOpenBotAttachment(roots)
                    binding.tools.tools[reader.spec.name] = reader
                specs = [
                    asdict(replace(tool.spec, name=name))
                    for name, tool in binding.tools.tools.items()
                ]
                metadata = {
                    **(params.get("_meta") or {}),
                    "graphAgentBridge": {
                        "handle": handle,
                        "tools": specs,
                    },
                }
                result = await self.peer.send_request(
                    method, {**params, "mcpServers": [], "_meta": metadata}
                )
                binding.session_id = result.get("sessionId") or params["sessionId"]
                for other in list(self.bindings):
                    if other != handle and self.bindings[other].session_id == binding.session_id:
                        await self._release(other)
                return result
            except BaseException:
                await self._release(handle)
                raise
        result = await self.peer.send_request(method, params)
        if method == "session/close":
            for handle, binding in list(self.bindings.items()):
                if binding.session_id == params["sessionId"]:
                    await self._release(handle)
        return result

    async def from_peer(self, method: str, params: Any, notification: bool) -> Any:
        if method in {"_graph_agent/tool", "_graph_agent/file"}:
            binding = self.bindings.get(params["handle"])
            if binding is None:
                raise RequestError.resource_not_found()
            if method == "_graph_agent/file":
                path = await asyncio.to_thread(self._receive_file, binding.cwd, params)
                return {"path": str(path)}
            tool = binding.tools.tools.get(params["name"])
            if tool is None:
                raise RequestError.method_not_found(params["name"])
            ctx = ToolContext(binding.session_id, binding.cwd, self.config)
            return {"result": await tool.execute(params["args"], ctx)}
        if notification:
            return await self.host.send_notification(method, params)
        return await self.host.send_request(method, params)

    @staticmethod
    def _receive_file(cwd: Path, params: dict[str, Any]) -> Path:
        name = params["name"]
        if not name or Path(name).name != name or name in {".", ".."}:
            raise RequestError.invalid_params()
        if len(params["data"]) > 4 * ((FILE_LIMIT + 2) // 3):
            raise RequestError.invalid_params({"reason": "Attachment exceeds 8 MiB"})
        data = base64.b64decode(params["data"], validate=True)
        if len(data) > FILE_LIMIT:
            raise RequestError.invalid_params({"reason": "Attachment exceeds 8 MiB"})
        folder = resolve_within(cwd, ".graph-agent-transfers")
        folder.mkdir(mode=0o700, exist_ok=True)
        path = Path(mkdtemp(dir=folder)) / name
        path.write_bytes(data)
        return path

    async def _release(self, handle: str) -> None:
        await self.bindings.pop(handle).tools.close()

    async def run(self, command: str) -> None:
        reader, writer = await stdio_streams(limit=32 * 1024 * 1024)
        async with (
            spawn_stdio_connection(
                self.from_peer,
                command,
                limit=32 * 1024 * 1024,
                stderr=None,
            ) as (self.peer, process),
            Connection(self.from_host, writer, reader, listening=False) as self.host,
        ):
            listen = asyncio.create_task(self.host.main_loop())
            exited = asyncio.create_task(process.wait())
            try:
                await asyncio.wait({listen, exited}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                listen.cancel()
                exited.cancel()
                await asyncio.gather(listen, exited, return_exceptions=True)
                await asyncio.gather(*(self._release(k) for k in list(self.bindings)))
