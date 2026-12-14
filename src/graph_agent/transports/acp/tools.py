from __future__ import annotations

import asyncio
import base64
import hashlib
import mimetypes
import re
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from acp import Client, RequestError, schema

from graph_agent.tools.base import Tool, ToolContext, ToolSpec, resolve_within

FILE_LIMIT = 8 * 1024 * 1024

type Server = (
    schema.HttpMcpServer | schema.SseMcpServer | schema.McpServerStdio | schema.AcpMcpServer
)


def tool_name(server: str, name: str) -> str:
    raw = f"mcp__{server}__{name}"
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    if len(clean) <= 64 and raw == clean:
        return clean
    suffix = hashlib.sha256(raw.encode()).hexdigest()[:10]
    return f"{clean[:53]}_{suffix}"


class SessionTools:
    """Keep MCP transports and their anyio cancel scopes in one owning task."""

    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def open(self, servers: Sequence[Server], cwd: Path) -> None:
        if not servers:
            return
        from mcp import ClientSession, StdioServerParameters, types
        from mcp.client.sse import sse_client
        from mcp.client.stdio import get_default_environment, stdio_client
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client

        from graph_agent.mcp.client import MCPTool

        ready = asyncio.Event()

        async def serve() -> None:
            async with AsyncExitStack() as stack:
                for server in servers:
                    if isinstance(server, schema.McpServerStdio):
                        env = {**get_default_environment(), **{v.name: v.value for v in server.env}}
                        opts = StdioServerParameters(
                            command=server.command, args=server.args, env=env, cwd=cwd
                        )
                        streams = await stack.enter_async_context(stdio_client(opts))
                    elif isinstance(server, schema.HttpMcpServer):
                        headers = {h.name: h.value for h in server.headers}
                        client = await stack.enter_async_context(create_mcp_http_client(headers))
                        streams = await stack.enter_async_context(
                            streamable_http_client(server.url, http_client=client)
                        )
                    elif isinstance(server, schema.SseMcpServer):
                        streams = await stack.enter_async_context(
                            sse_client(
                                server.url, headers={h.name: h.value for h in server.headers}
                            )
                        )
                    else:
                        raise ValueError("Unsupported MCP transport")
                    session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
                    await session.initialize()
                    cursor = None
                    while True:
                        params: types.PaginatedRequestParams | None = (
                            types.PaginatedRequestParams(cursor=cursor) if cursor else None
                        )
                        page = await session.list_tools(params=params)
                        for entry in page.tools:
                            name = tool_name(server.name, entry.name)
                            if name in self.tools:
                                raise ValueError(f"Duplicate MCP tool: {name}")
                            self.tools[name] = MCPTool(
                                server.name,
                                entry.name,
                                entry.description or "",
                                entry.input_schema,
                                session,
                                preserve_images=True,
                                exposed_name=name,
                            )
                        cursor = page.next_cursor
                        if not cursor:
                            break
                ready.set()
                await self._stop.wait()

        self._task = asyncio.create_task(serve())
        waiter = asyncio.create_task(ready.wait())
        try:
            done, _ = await asyncio.wait(
                {self._task, waiter}, timeout=45, return_when=asyncio.FIRST_COMPLETED
            )
            if self._task in done:
                await self._task
            if not ready.is_set():
                raise TimeoutError("MCP session initialization timed out")
        except BaseException:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            raise
        finally:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    async def close(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task


@dataclass
class ForwardedTool:
    spec: ToolSpec
    client: Client
    handle: str

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        result = await self.client.ext_method(
            "graph_agent/tool", {"handle": self.handle, "name": self.spec.name, "args": args}
        )
        return result["result"]


def forwarded_tools(value: Any, client: Client) -> list[Tool]:
    if not isinstance(value, dict):
        raise RequestError.invalid_params()
    return [ForwardedTool(ToolSpec(**spec), client, value["handle"]) for spec in value["tools"]]


async def share_file(client: Client, handle: str, path: Path) -> str:
    def read() -> bytes:
        with path.open("rb") as stream:
            return stream.read(FILE_LIMIT + 1)

    data = await asyncio.to_thread(read)
    if len(data) > FILE_LIMIT:
        raise ValueError("Attachment exceeds 8 MiB")
    saved = await client.ext_method(
        "graph_agent/file",
        {"handle": handle, "name": path.name, "data": base64.b64encode(data).decode("ascii")},
    )
    return str(saved["path"])


@dataclass
class ShareWithOpenBot:
    client: Client
    handle: str

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="share_with_openbot",
            description=(
                "Copy a file from the Fefe workspace to this OpenBot chat's workspace and "
                "return its OpenBot-host path. Use that path for OpenBot attachments or messages."
            ),
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return await share_file(
            self.client, self.handle, resolve_within(ctx.workspace, args["path"])
        )


def transfer_folders(additional_directories: list[str] | None) -> list[Path]:
    return [
        resolve_within(Path(directory), "Transfers")
        for directory in additional_directories or []
        if Path(directory).name == "Shared" and Path(directory).is_dir()
    ]


@dataclass
class ReadOpenBotAttachment:
    roots: list[Path]

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="read_openbot_attachment",
            description="Read a text file or image attached by a teammate in OpenBot.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        path = Path(args["path"])
        if not path.is_absolute() or not any(path.resolve().is_relative_to(r) for r in self.roots):
            raise ValueError("Attachment is outside the OpenBot Transfers folder")
        return await asyncio.to_thread(self._read, path.resolve())

    @staticmethod
    def _read(path: Path) -> Any:
        if not path.is_file():
            raise ValueError("Attachment is not a regular file")
        with path.open("rb") as stream:
            data = stream.read(FILE_LIMIT + 1)
        if len(data) > FILE_LIMIT:
            raise ValueError("Attachment exceeds 8 MiB")
        mime_type, _ = mimetypes.guess_type(path.name)
        if mime_type and mime_type.startswith("image/"):
            encoded = base64.b64encode(data).decode("ascii")
            return [
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}
            ]
        return data.decode("utf-8")
