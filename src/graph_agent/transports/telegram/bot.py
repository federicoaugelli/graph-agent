from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError, TelegramRetryAfter
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from graph_agent.config import TelegramChannelConfig
from graph_agent.core.service import AgentService
from graph_agent.core.sessions import SessionManager
from graph_agent.core.state import ApprovalMode
from graph_agent.events import (
    ApprovalRequestEvent,
    CancelledEvent,
    ErrorEvent,
    Event,
    FileEvent,
    TokenEvent,
    ToolCallEvent,
)
from graph_agent.media import image_content_part, is_image
from graph_agent.transports.telegram.formatting import (
    escape_html,
    html_to_plain,
    markdown_to_telegram_html,
    split_telegram_html,
)

HTML = "HTML"

APPROVE_PREFIX = "approve:"
DENY_PREFIX = "deny:"

AUTO_COMMAND = "/auto"
MANUAL_COMMAND = "/manual"
NEW_COMMAND = "/new"
CONTEXT_COMMAND = "/context"
COMPACT_COMMAND = "/compact"

COMMANDS: list[BotCommand] = [
    BotCommand(command="new", description="Start a fresh session"),
    BotCommand(command="auto", description="Approve sensitive tools automatically"),
    BotCommand(command="manual", description="Ask before sensitive tools"),
    BotCommand(command="context", description="Show the current context size"),
    BotCommand(command="compact", description="Summarize the context now"),
]

INCOMING_DIR = "incoming"
TYPING_ACTION = "typing"
TYPING_REFRESH_SECONDS = 4.0
STREAM_EDIT_INTERVAL = 1.0
STREAM_EDIT_MAX_INTERVAL = 8.0
MAX_PREVIEW_FAILURES = 3
EDIT_RETRY_DELAY_SECONDS = 0.5
SEND_RETRY_DELAY_SECONDS = 1.0
TELEGRAM_MAX_CHARS = 4096
WORKING_STATUS = "Working: {name}…"

MODE_REPLIES: dict[ApprovalMode, str] = {
    "auto": "Auto mode on: sensitive tools now run directly, without asking.",
    "manual": "Manual mode on: sensitive tools will ask for your approval.",
}


async def send_telegram_html(bot: Bot, chat_id: int, text: str) -> None:
    """Send a markdown reply rendered as Telegram HTML, chunked and with fallback.

    Shared by the interactive transport and the scheduler's Telegram sink so both
    channels render agent output the same way.
    """
    for chunk in split_telegram_html(markdown_to_telegram_html(text)):
        try:
            await _send_with_retry(bot, chat_id, chunk, parse_mode=HTML)
        except TelegramBadRequest:
            await _send_with_retry(bot, chat_id, html_to_plain(chunk))


async def _send_with_retry(
    bot: Bot, chat_id: int, text: str, parse_mode: str | None = None
) -> None:
    """One retry on network failure: a lost deliverable is worse than a rare duplicate."""
    try:
        await bot.send_message(chat_id=chat_id, text=text, parse_mode=parse_mode)
    except TelegramNetworkError:
        await asyncio.sleep(SEND_RETRY_DELAY_SECONDS)
        await bot.send_message(chat_id=chat_id, text=text, parse_mode=parse_mode)


def _clip_preview(text: str) -> str:
    if len(text) <= TELEGRAM_MAX_CHARS:
        return text
    return "…" + text[-(TELEGRAM_MAX_CHARS - 1) :]


def _preview(text: str, status: str | None) -> str:
    if status:
        text = f"{text}\n\n{status}" if text else status
    return _clip_preview(text)


def _tool_status(event: ToolCallEvent, spawned: list[str]) -> str:
    if event.name != "delegate":
        return WORKING_STATUS.format(name=event.name)
    profile = str(event.args.get("profile") or "?")
    if profile not in spawned:
        spawned.append(profile)
    return WORKING_STATUS.format(name=f"delegate ({', '.join(spawned)})")


class TelegramBot:
    """Telegram transport (aiogram 3, long polling).

    Contract (Phase 3 tests pin this down):
    - session identifier = str(chat_id), thread id via SessionManager
    - handle_message: allowed_user_ids gate (empty = deny all), /new resets the thread, /auto and
      /manual toggle the approval mode; anything else runs the agent and streams
      the reply via a send_message placeholder then edit_message_text
    - the streaming placeholder is plain text sent with disable_notification so
      "Working…" previews never ping the user; on completion the placeholder is
      deleted and the final reply is sent as a fresh (notifying) message converted
      from markdown to the Telegram HTML subset (fallback: plain)
    - handle_file: downloads document/photo into workspace/incoming/{chat_id}/
      and runs the agent with the caption plus the saved path
    - ApprovalRequestEvent -> send_message with InlineKeyboardMarkup whose buttons
      have callback_data f"{APPROVE_PREFIX}{approval_id}" / f"{DENY_PREFIX}{approval_id}"
    - FileEvent -> send_document
    - handle_approval_callback: parse decision, service.resume(), answer_callback_query
    """

    def __init__(
        self,
        service: AgentService,
        config: TelegramChannelConfig,
        sessions: SessionManager,
    ) -> None:
        self.service = service
        self.config = config
        self.sessions = sessions
        token = os.environ.get(config.token_env, "")
        self.bot = Bot(token=token)
        self.dp = Dispatcher()

    def is_allowed(self, user_id: int) -> bool:
        """Whether the user may talk to the agent (empty allowlist = deny all)."""
        return user_id in self.config.allowed_user_ids

    async def _resolve_approval_mode(self, thread_id: str) -> ApprovalMode:
        """Persisted per-session mode if set, otherwise the channel default."""
        persisted = await self.service.get_approval_mode(thread_id)
        return persisted or self.config.approval_mode

    async def set_commands(self) -> None:
        """Publish the slash-command menu so clients can list it under ``/``."""
        await self.bot.set_my_commands(COMMANDS)

    async def start(self) -> None:
        """Register handlers on self.dp and start long polling."""
        await self.set_commands()
        self.dp.message.register(self.handle_message, F.text)
        self.dp.message.register(self.handle_file, F.document | F.photo)
        self.dp.callback_query.register(
            self.handle_approval_callback,
            F.data.startswith(APPROVE_PREFIX) | F.data.startswith(DENY_PREFIX),
        )
        await self.dp.start_polling(self.bot, handle_signals=False)

    async def stop(self) -> None:
        await self.bot.session.close()

    async def handle_message(self, message: Message) -> None:
        """Text handler: /new resets, /auto and /manual toggle mode, else run the agent."""
        if message.text is None or message.from_user is None:
            return
        if not self.is_allowed(message.from_user.id):
            return

        chat_id = message.chat.id
        command = message.text.strip().lower().split(maxsplit=1)[0]

        if command == NEW_COMMAND:
            thread_id = await self.sessions.reset()
            await self.bot.send_message(chat_id=chat_id, text=f"[new session] {thread_id}")
            return

        thread_id = await self.sessions.thread_id()

        if command == CONTEXT_COMMAND:
            count, tokens = await self.service.context_stats(thread_id)
            limit = self.service.config.agent.context_token_limit
            await self.bot.send_message(
                chat_id=chat_id,
                text=f"Context: {count} messages, ~{tokens} tokens (compaction at {limit}).",
            )
            return

        if command == COMPACT_COMMAND:
            compacted = await self.service.compact_session(thread_id)
            text = "Context compacted." if compacted else "Not enough context to compact."
            await self.bot.send_message(chat_id=chat_id, text=text)
            return

        if command in (AUTO_COMMAND, MANUAL_COMMAND):
            mode: ApprovalMode = "auto" if command == AUTO_COMMAND else "manual"
            await self.service.set_approval_mode(thread_id, mode)
            await self.bot.send_message(chat_id=chat_id, text=MODE_REPLIES[mode])
            return

        mode = await self._resolve_approval_mode(thread_id)
        await self._stream_reply(
            chat_id, self.service.run(thread_id, message.text, approval_mode=mode)
        )

    async def handle_file(self, message: Message) -> None:
        """File handler: download document/photo into the workspace, then run the agent."""
        if message.from_user is None or not self.is_allowed(message.from_user.id):
            return

        attachment = _attachment(message)
        if attachment is None:
            return

        file, filename = attachment
        chat_id = message.chat.id
        identifier = str(chat_id)
        relative = Path(INCOMING_DIR) / identifier / filename
        destination = Path(self.service.config.agent.workspace) / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        await self.bot.download(file=file, destination=destination)

        caption = (message.caption or "").strip()
        kind = "image" if is_image(destination) else "file"
        note = f"[user sent a {kind}, saved in the workspace at {relative}]"
        prompt = f"{caption}\n{note}".strip() if caption else note

        thread_id = await self.sessions.thread_id()
        mode = await self._resolve_approval_mode(thread_id)
        if is_image(destination):
            content: list[dict[str, Any]] = [
                {"type": "text", "text": prompt},
                image_content_part(destination),
            ]
            await self._stream_reply(
                chat_id, self.service.run(thread_id, content, approval_mode=mode)
            )
        else:
            await self._stream_reply(
                chat_id, self.service.run(thread_id, prompt, approval_mode=mode)
            )

    async def handle_approval_callback(self, callback: CallbackQuery) -> None:
        """Callback handler: approve/deny -> service.resume(), then stream result."""
        data = callback.data or ""

        if callback.from_user is None or not self.is_allowed(callback.from_user.id):
            await self.bot.answer_callback_query(
                callback_query_id=callback.id, text="Not authorized"
            )
            return

        if data.startswith(APPROVE_PREFIX):
            approved = True
            approval_id = data[len(APPROVE_PREFIX) :]
        elif data.startswith(DENY_PREFIX):
            approved = False
            approval_id = data[len(DENY_PREFIX) :]
        else:
            await self.bot.answer_callback_query(
                callback_query_id=callback.id, text="Unknown approval"
            )
            return

        await self.bot.answer_callback_query(
            callback_query_id=callback.id, text="Approved" if approved else "Denied"
        )

        if callback.message is None:
            return

        chat_id = callback.message.chat.id
        await self._delete_message(chat_id, callback.message.message_id)
        thread_id = await self.sessions.thread_id()
        await self._stream_reply(chat_id, self.service.resume(thread_id, approval_id, approved))

    async def _delete_message(self, chat_id: int, message_id: int) -> None:
        with contextlib.suppress(TelegramBadRequest):
            await self.bot.delete_message(chat_id=chat_id, message_id=message_id)

    async def _edit_preview(self, chat_id: int, message_id: int, text: str) -> None:
        try:
            await self.bot.edit_message_text(chat_id=chat_id, message_id=message_id, text=text)
        except TelegramNetworkError:
            await asyncio.sleep(EDIT_RETRY_DELAY_SECONDS)
            await self.bot.edit_message_text(chat_id=chat_id, message_id=message_id, text=text)

    async def _stream_reply(self, chat_id: int, stream: AsyncIterator[Event]) -> None:
        typing_done = asyncio.Event()
        typing_task = asyncio.create_task(self._keep_typing(chat_id, typing_done))
        await self._send_typing(chat_id)

        placeholder: Message | None = None
        text_parts: list[str] = []
        spawned: list[str] = []
        status: str | None = None
        approval: ApprovalRequestEvent | None = None
        cancelled = False
        last_edit = 0.0
        interval = STREAM_EDIT_INTERVAL
        preview_failures = 0
        preview_disabled = False

        async def show(force: bool = False) -> None:
            nonlocal placeholder, last_edit, interval, preview_failures, preview_disabled
            current = _preview("".join(text_parts), status)
            if not current or preview_disabled:
                return
            if placeholder is None:
                typing_done.set()
                try:
                    placeholder = await self.bot.send_message(
                        chat_id=chat_id, text=current, disable_notification=True
                    )
                except TelegramNetworkError:
                    preview_disabled = True
                    return
                last_edit = time.monotonic()
                return
            if not force and time.monotonic() - last_edit < interval:
                return
            try:
                await self._edit_preview(chat_id, placeholder.message_id, current)
                interval = STREAM_EDIT_INTERVAL
                preview_failures = 0
            except TelegramRetryAfter as exc:
                interval = min(interval * 2, STREAM_EDIT_MAX_INTERVAL)
                await asyncio.sleep(exc.retry_after)
            except TelegramBadRequest:
                pass
            except TelegramNetworkError:
                preview_failures += 1
                if preview_failures >= MAX_PREVIEW_FAILURES:
                    preview_disabled = True
            last_edit = time.monotonic()

        try:
            async for event in stream:
                self.sessions.touch()
                if isinstance(event, CancelledEvent):
                    cancelled = True
                    break
                if isinstance(event, TokenEvent):
                    text_parts.append(event.delta)
                    status = None
                    await show()
                elif isinstance(event, ToolCallEvent):
                    status = _tool_status(event, spawned)
                    await show(force=True)
                elif isinstance(event, ErrorEvent):
                    text_parts.append(f"\n[error] {event.message}")
                elif isinstance(event, FileEvent):
                    await self.bot.send_document(
                        chat_id=chat_id,
                        document=FSInputFile(event.path),
                        caption=event.caption,
                    )
                elif isinstance(event, ApprovalRequestEvent):
                    approval = event
        finally:
            typing_done.set()
            typing_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await typing_task

        if cancelled:
            if placeholder is not None:
                await self._delete_message(chat_id, placeholder.message_id)
            return

        final_text = "".join(text_parts).strip()
        if placeholder is not None:
            await self._delete_message(chat_id, placeholder.message_id)
        if final_text:
            await send_telegram_html(self.bot, chat_id, final_text)

        if approval is not None:
            await self._send_approval_request(chat_id, approval)

    async def _send_typing(self, chat_id: int) -> None:
        with contextlib.suppress(TelegramBadRequest):
            await self.bot.send_chat_action(chat_id=chat_id, action=TYPING_ACTION)

    async def _keep_typing(self, chat_id: int, done: asyncio.Event) -> None:
        while True:
            try:
                await asyncio.wait_for(done.wait(), timeout=TYPING_REFRESH_SECONDS)
                return
            except TimeoutError:
                pass
            await self._send_typing(chat_id)

    async def _send_approval_request(self, chat_id: int, approval: ApprovalRequestEvent) -> None:
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Approve",
                        callback_data=f"{APPROVE_PREFIX}{approval.approval_id}",
                    ),
                    InlineKeyboardButton(
                        text="Deny",
                        callback_data=f"{DENY_PREFIX}{approval.approval_id}",
                    ),
                ]
            ]
        )
        payload = json.dumps(approval.args, ensure_ascii=False, indent=2)
        caption = (
            f"<b>Approval required:</b> {escape_html(approval.name)}\n"
            f"<pre>{escape_html(payload)}</pre>"
        )
        try:
            await self.bot.send_message(
                chat_id=chat_id, text=caption, reply_markup=keyboard, parse_mode=HTML
            )
        except TelegramBadRequest:
            await self.bot.send_message(chat_id=chat_id, text=caption, reply_markup=keyboard)


def _attachment(message: Message) -> tuple[Any, str] | None:
    if message.document is not None:
        name = message.document.file_name or f"document_{message.document.file_unique_id}"
        return message.document, name
    if message.photo:
        photo = message.photo[-1]
        return photo, f"photo_{photo.file_unique_id}.jpg"
    return None
