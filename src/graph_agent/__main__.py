from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from graph_agent.config import AppConfig, load_config
from graph_agent.logging import setup_logging


async def _cmd_cli(config: AppConfig) -> None:
    from graph_agent.core.service import AgentService
    from graph_agent.core.sessions import SessionManager
    from graph_agent.transports.cli import run_cli

    service = AgentService(config)
    await service.setup()
    sessions = SessionManager(service, ttl_minutes=config.agent.session_ttl_minutes)
    try:
        await run_cli(service, sessions)
    finally:
        await service.shutdown()


async def _cmd_serve(config: AppConfig) -> None:
    import uvicorn

    from graph_agent.core.service import AgentService
    from graph_agent.core.sessions import SessionManager
    from graph_agent.transports.http.app import create_app

    acp_socket = os.environ.get("GRAPH_AGENT_ACP_SOCKET")
    socket_path = Path(acp_socket) if acp_socket else config.channels.acp_socket
    if socket_path:
        config.sandbox.mask_paths.append(socket_path.parent)
    service = AgentService(config)
    await service.setup()
    sessions = SessionManager(service, ttl_minutes=config.agent.session_ttl_minutes)

    realtime = None
    if config.channels.realtime.enabled or config.channels.voice.enabled:
        from graph_agent.transports.realtime import RealtimeBridge

        realtime = RealtimeBridge(service, config.channels.realtime)

    http_realtime = realtime if config.channels.realtime.enabled else None
    app = create_app(service, config, sessions, http_realtime)
    http = config.channels.http
    server = uvicorn.Server(uvicorn.Config(app, host=http.host, port=http.port, log_level="info"))

    tasks = [asyncio.create_task(server.serve())]

    voice = None
    if config.channels.voice.enabled and realtime is not None:
        from graph_agent.transports.voice import AudioSocketServer

        voice = AudioSocketServer(realtime, config.channels.voice, sessions)
        await voice.start()
        tasks.append(asyncio.create_task(voice.serve_forever()))

    voice_outbound = None
    if voice is not None and config.channels.voice.advertise_host:
        from graph_agent.transports.voice import CallPhoneTool, OutboundCaller

        voice_outbound = OutboundCaller(voice, config.channels.voice)
        service.registry.register(CallPhoneTool(voice_outbound))

    telegram = None
    if config.channels.telegram.enabled:
        from graph_agent.transports.telegram import TelegramBot

        telegram = TelegramBot(service, config.channels.telegram, sessions)
        tasks.append(asyncio.create_task(telegram.start()))

    scheduler = None
    if config.scheduler.enabled:
        from graph_agent.scheduler.cron import CronScheduler

        scheduler = CronScheduler(service, config.scheduler)
        await scheduler.start()
        from graph_agent.tools.schedule import ScheduleTool

        service.registry.register(ScheduleTool(scheduler))
        if telegram is not None and config.channels.telegram.allowed_user_ids:
            from aiogram.exceptions import TelegramBadRequest
            from aiogram.types import FSInputFile

            from graph_agent.transports.telegram.bot import send_telegram_html
            from graph_agent.transports.telegram.formatting import (
                html_to_plain,
                markdown_to_telegram_html,
            )

            chat_id = config.channels.telegram.allowed_user_ids[0]
            bot = telegram.bot

            class TelegramSink:
                async def send(self, text: str) -> None:
                    await send_telegram_html(bot, chat_id, text)

                async def send_file(self, path: str, caption: str | None = None) -> None:
                    if caption is None:
                        await bot.send_document(chat_id=chat_id, document=FSInputFile(path))
                        return
                    formatted = markdown_to_telegram_html(caption)
                    try:
                        await bot.send_document(
                            chat_id=chat_id,
                            document=FSInputFile(path),
                            caption=formatted,
                            parse_mode="HTML",
                        )
                    except TelegramBadRequest:
                        await bot.send_document(
                            chat_id=chat_id,
                            document=FSInputFile(path),
                            caption=html_to_plain(formatted),
                        )

            scheduler.register_sink("telegram", TelegramSink())

        if voice_outbound is not None:
            from graph_agent.transports.voice import VoiceSink

            scheduler.register_sink("voice", VoiceSink(voice_outbound, config.channels.voice))

    try:
        from graph_agent.transports.acp.runtime import personal_listener

        async with personal_listener(service, socket_path):
            await asyncio.gather(*tasks)
    finally:
        if scheduler is not None:
            await scheduler.shutdown()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if voice is not None:
            await voice.stop()
        if telegram is not None:
            await telegram.stop()
        await service.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(prog="graph-agent")
    parser.add_argument("--config", default="config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("cli", help="interactive terminal REPL")
    sub.add_parser("serve", help="start server transports (HTTP, Telegram, ...)")
    acp = sub.add_parser("acp", help="serve Agent Client Protocol over stdio")
    acp.add_argument("--peer", help="trusted executable connecting to the personal ACP socket")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.logging)

    if args.command == "cli":
        asyncio.run(_cmd_cli(config))
    elif args.command == "acp":
        from graph_agent.transports.acp.runtime import run_stdio

        asyncio.run(run_stdio(config, args.peer))
    elif args.command == "serve":
        asyncio.run(_cmd_serve(config))


if __name__ == "__main__":
    main()
