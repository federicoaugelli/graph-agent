from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

from acp import Agent, run_agent

from graph_agent.config import AppConfig
from graph_agent.transports.acp.agent import GraphACP

if TYPE_CHECKING:
    from graph_agent.core.service import AgentService


async def run_stdio(config: AppConfig, peer: str | None) -> None:
    if peer:
        from graph_agent.transports.acp.bridge import HostBridge

        await HostBridge(config).run(peer)
        return
    async with GraphACP(workspace=None, local_config=config) as agent:
        await run_agent(cast(Agent, agent))


@asynccontextmanager
async def personal_listener(service: AgentService, path: Path | None) -> AsyncIterator[None]:
    if path is None:
        yield
        return
    active: set[asyncio.Task[None]] = set()

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        active.add(task)
        try:
            async with GraphACP(service, workspace=None) as agent:
                await run_agent(cast(Agent, agent), writer, reader)
        finally:
            active.discard(task)
            writer.close()

    server = await asyncio.start_unix_server(
        accept,
        path=str(path),
        limit=32 * 1024 * 1024,
        start_serving=False,
    )
    identity = path.stat().st_ino
    try:
        os.chmod(path, 0o660)
        await server.start_serving()
        yield
    finally:
        server.close()
        tasks = tuple(active)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await server.wait_closed()
        if path.exists() and path.stat().st_ino == identity:
            path.unlink()
