from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError, TelegramRetryAfter
from aiogram.methods import EditMessageText, SendMessage
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardMarkup, Message
from langchain_core.messages import BaseMessage

from conftest import ScriptedLLMBackend
from graph_agent.config import AppConfig, TelegramChannelConfig
from graph_agent.core.service import AgentService
from graph_agent.core.sessions import SessionManager
from graph_agent.models.llm import StreamChunk, ToolCallRequest
from graph_agent.tools.base import ToolContext, ToolSpec
from graph_agent.transports.telegram import TelegramBot
from graph_agent.transports.telegram.bot import APPROVE_PREFIX, COMMANDS, DENY_PREFIX

TOKEN = "42:TEST"
CHAT_ID = 7
USER_ID = 7


class ConfirmTool:
    def __init__(self) -> None:
        self.executed: list[dict[str, Any]] = []

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="confirm",
            description="Do something dangerous.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            requires_approval=True,
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        self.executed.append(args)
        return args["text"]


class RecordingBot:
    """Stands in for aiogram Bot methods; handlers must use self.bot.* calls."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def _make_message(self, text: str) -> Message:
        return make_message(text)

    async def send_message(self, *args: Any, **kwargs: Any) -> Message:
        entry = self._record("send", args, kwargs)
        return self._make_message(entry["text"])

    async def edit_message_text(self, *args: Any, **kwargs: Any) -> Message:
        self._record("edit", args, kwargs)
        return self._make_message("")

    async def send_chat_action(self, *args: Any, **kwargs: Any) -> bool:
        self._record("chat_action", args, kwargs)
        return True

    async def set_my_commands(self, *args: Any, **kwargs: Any) -> bool:
        self._record("set_my_commands", args, kwargs)
        return True

    async def answer_callback_query(self, *args: Any, **kwargs: Any) -> bool:
        self._record("answer", args, kwargs)
        return True

    async def delete_message(self, *args: Any, **kwargs: Any) -> bool:
        self._record("delete", args, kwargs)
        return True

    async def send_document(self, *args: Any, **kwargs: Any) -> Message:
        self._record("send_document", args, kwargs)
        return self._make_message("")

    async def download(self, *args: Any, **kwargs: Any) -> Any:
        entry = self._record("download", args, kwargs)
        destination = entry["destination"]
        if destination is not None:
            Path(destination).write_bytes(b"payload")
        return destination

    def _record(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "method": method,
            "chat_id": kwargs.get("chat_id"),
            "message_id": kwargs.get("message_id"),
            "text": kwargs.get("text", ""),
            "parse_mode": kwargs.get("parse_mode"),
            "reply_markup": kwargs.get("reply_markup"),
            "document": kwargs.get("document"),
            "caption": kwargs.get("caption"),
            "destination": kwargs.get("destination"),
            "action": kwargs.get("action") or (args[1] if len(args) > 1 else None),
            "commands": kwargs.get("commands") or (args[0] if args else None),
            "disable_notification": kwargs.get("disable_notification"),
        }
        self.calls.append(entry)
        return entry


class HtmlRejectingBot(RecordingBot):
    """Behaves like Telegram when HTML entity parsing fails."""

    async def send_message(self, *args: Any, **kwargs: Any) -> Message:
        if kwargs.get("parse_mode") is not None:
            raise TelegramBadRequest(SendMessage(chat_id=1, text="x"), "can't parse entities")
        return await super().send_message(*args, **kwargs)

    async def edit_message_text(self, *args: Any, **kwargs: Any) -> Message:
        if kwargs.get("parse_mode") is not None:
            raise TelegramBadRequest(SendMessage(chat_id=1, text="x"), "can't parse entities")
        return await super().edit_message_text(*args, **kwargs)


class RetryAfterBot(RecordingBot):
    """Behaves like Telegram under flood control: edits fail with RetryAfter."""

    async def edit_message_text(self, *args: Any, **kwargs: Any) -> Message:
        raise TelegramRetryAfter(
            EditMessageText(chat_id=1, message_id=1, text="x"), "flood control", 0
        )


class NotModifiedBot(RecordingBot):
    """Behaves like Telegram when the new text equals the current one."""

    async def edit_message_text(self, *args: Any, **kwargs: Any) -> Message:
        self._record("edit", args, kwargs)
        raise TelegramBadRequest(
            EditMessageText(chat_id=1, message_id=1, text="x"), "message is not modified"
        )


class EditNetworkErrorBot(RecordingBot):
    """Behaves like a connection reset on every preview edit."""

    async def edit_message_text(self, *args: Any, **kwargs: Any) -> Message:
        self._record("edit", args, kwargs)
        raise TelegramNetworkError(
            EditMessageText(chat_id=1, message_id=1, text="x"), "connection reset"
        )


class FlakyEditBot(RecordingBot):
    """First preview edit fails with a network error, the retry succeeds."""

    def __init__(self) -> None:
        super().__init__()
        self.edit_failures = 1

    async def edit_message_text(self, *args: Any, **kwargs: Any) -> Message:
        self._record("edit", args, kwargs)
        if self.edit_failures > 0:
            self.edit_failures -= 1
            raise TelegramNetworkError(
                EditMessageText(chat_id=1, message_id=1, text="x"), "connection reset"
            )
        return self._make_message("")


class FlakyFinalSendBot(RecordingBot):
    """First HTML send (the final answer) fails with a network error."""

    def __init__(self) -> None:
        super().__init__()
        self.send_failures = 1

    async def send_message(self, *args: Any, **kwargs: Any) -> Message:
        if kwargs.get("parse_mode") is not None and self.send_failures > 0:
            self.send_failures -= 1
            raise TelegramNetworkError(SendMessage(chat_id=1, text="x"), "connection reset")
        return await super().send_message(*args, **kwargs)


def make_message(text: str, chat_id: int = CHAT_ID, user_id: int = USER_ID) -> Message:
    return Message.model_validate(
        {
            "message_id": 55,
            "date": "2024-01-01T00:00:00Z",
            "chat": {"id": chat_id, "type": "private"},
            "from_user": {"id": user_id, "is_bot": False, "first_name": "Tester"},
            "text": text,
        }
    )


def make_document_message(
    file_name: str = "note.txt",
    chat_id: int = CHAT_ID,
    user_id: int = USER_ID,
    caption: str | None = None,
) -> Message:
    return Message.model_validate(
        {
            "message_id": 57,
            "date": "2024-01-01T00:00:00Z",
            "chat": {"id": chat_id, "type": "private"},
            "from_user": {"id": user_id, "is_bot": False, "first_name": "Tester"},
            "caption": caption,
            "document": {
                "file_id": "doc-1",
                "file_unique_id": "doc-unique",
                "file_name": file_name,
            },
        }
    )


def make_photo_message(chat_id: int = CHAT_ID, user_id: int = USER_ID) -> Message:
    return Message.model_validate(
        {
            "message_id": 58,
            "date": "2024-01-01T00:00:00Z",
            "chat": {"id": chat_id, "type": "private"},
            "from_user": {"id": user_id, "is_bot": False, "first_name": "Tester"},
            "photo": [
                {
                    "file_id": "photo-1",
                    "file_unique_id": "photo-unique",
                    "width": 90,
                    "height": 90,
                }
            ],
        }
    )


def make_callback(data: str, user_id: int = USER_ID, chat_id: int = CHAT_ID) -> CallbackQuery:
    return CallbackQuery.model_validate(
        {
            "id": "cb-1",
            "chat_instance": "inst",
            "from_user": {"id": user_id, "is_bot": False, "first_name": "Tester"},
            "message": {
                "message_id": 56,
                "date": "2024-01-01T00:00:00Z",
                "chat": {"id": chat_id, "type": "private"},
            },
            "data": data,
        }
    )


def text_chunks(text: str) -> list[StreamChunk]:
    return [StreamChunk(delta_text=text, finish_reason="stop")]


def approval_script() -> list[list[StreamChunk]]:
    return [
        [
            StreamChunk(
                tool_calls=[ToolCallRequest(id="call_1", name="confirm", args={"text": "boom"})],
                finish_reason="tool_calls",
            )
        ],
        text_chunks("end"),
    ]


@pytest.fixture
def telegram_config() -> TelegramChannelConfig:
    return TelegramChannelConfig(allowed_user_ids=[USER_ID])


@pytest.fixture
async def bot_env(
    app_config: AppConfig,
    telegram_config: TelegramChannelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend(
        [[StreamChunk(delta_text="Hello "), StreamChunk(delta_text="world", finish_reason="stop")]]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(service, telegram_config, SessionManager(service))
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]
    yield bot, recorder, backend, service
    await service.shutdown()


async def test_is_allowed_respects_allowlist(bot_env: Any) -> None:
    bot, _, _, _ = bot_env
    assert bot.is_allowed(USER_ID) is True
    assert bot.is_allowed(999) is False

    bot.config = TelegramChannelConfig(allowed_user_ids=[])
    assert bot.is_allowed(1234) is False


async def test_disallowed_user_gets_silence(bot_env: Any) -> None:
    bot, recorder, backend, _ = bot_env

    await bot.handle_message(make_message("hello", user_id=999))

    assert recorder.calls == []
    assert backend.calls == []


async def test_empty_allowlist_denies_everyone(bot_env: Any) -> None:
    bot, recorder, backend, _ = bot_env
    bot.config = TelegramChannelConfig(allowed_user_ids=[])

    await bot.handle_message(make_message("hello"))

    assert recorder.calls == []
    assert backend.calls == []


async def test_message_streams_final_answer(bot_env: Any) -> None:
    bot, recorder, backend, _ = bot_env

    await bot.handle_message(make_message("saluta"))

    assert recorder.calls, "handler must reply via bot.send_message"
    assert recorder.calls[-1]["text"] == "Hello world"
    assert recorder.calls[-1]["chat_id"] == CHAT_ID

    history = [message.content for message in backend.calls[-1]]
    assert "saluta" in history


async def test_streaming_throttles_edits(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    chunks = [StreamChunk(delta_text=f"t{index} ") for index in range(20)]
    chunks[-1] = StreamChunk(delta_text="t19", finish_reason="stop")
    backend = ScriptedLLMBackend([chunks])
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("saluta"))

    edits = [call for call in recorder.calls if call["method"] == "edit"]
    assert len(edits) <= 2, "token deltas must not map one-to-one to edit_message_text calls"
    assert (
        recorder.calls[-1]["text"]
        == "t0 t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11 t12 t13 t14 t15 t16 t17 t18 t19"
    )

    await service.shutdown()


async def test_flood_control_does_not_crash_the_handler(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend(
        [[StreamChunk(delta_text="Hello "), StreamChunk(delta_text="world", finish_reason="stop")]]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RetryAfterBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("saluta"))

    assert recorder.calls[-1]["text"] == "Hello world"

    await service.shutdown()


async def _run_with_tool_turns(bot_env: Any, recorder: RecordingBot, rounds: int) -> None:
    bot, _, backend, service = bot_env
    registry = service.registry
    registry.register(EchoTool())
    backend.responses = [
        [
            StreamChunk(
                tool_calls=[ToolCallRequest(id=f"c{i}", name="echo", args={})],
                finish_reason="tool_calls",
            )
        ]
        for i in range(rounds)
    ] + [text_chunks("fatto")]
    bot.bot = recorder  # type: ignore[assignment]
    await bot.handle_message(make_message("vai"))


async def test_network_error_on_edits_does_not_lose_final_answer(bot_env: Any) -> None:
    recorder = EditNetworkErrorBot()

    await _run_with_tool_turns(bot_env, recorder, rounds=4)

    assert recorder.calls[-1]["method"] == "send"
    assert recorder.calls[-1]["text"] == "fatto"
    edits = [call for call in recorder.calls if call["method"] == "edit"]
    assert 0 < len(edits) <= 6


async def test_preview_edit_retries_once_on_network_error(bot_env: Any) -> None:
    recorder = FlakyEditBot()

    await _run_with_tool_turns(bot_env, recorder, rounds=2)

    edits = [call for call in recorder.calls if call["method"] == "edit"]
    assert len(edits) == 2
    assert edits[0]["text"] == edits[1]["text"]
    assert recorder.calls[-1]["text"] == "fatto"


async def test_final_send_retries_once_on_network_error(bot_env: Any) -> None:
    bot, _, _, _ = bot_env
    recorder = FlakyFinalSendBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("saluta"))

    assert recorder.send_failures == 0
    assert recorder.calls[-1]["method"] == "send"
    assert recorder.calls[-1]["text"] == "Hello world"


class EchoTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo",
            description="Echo things.",
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return "ok"


async def test_working_preview_is_silent_and_final_notifies(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="call_echo", name="echo", args={})],
                    finish_reason="tool_calls",
                )
            ],
            text_chunks("fatto"),
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    service.registry.register(EchoTool())
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    try:
        await bot.handle_message(make_message("echeggia"))
    finally:
        await service.shutdown()

    previews = [
        call
        for call in recorder.calls
        if call["method"] == "send" and "Working: echo" in call["text"]
    ]
    assert previews, "the working status must be sent as a preview"
    assert all(call["disable_notification"] is True for call in previews)

    final = recorder.calls[-1]
    assert final["method"] == "send"
    assert final["text"] == "fatto"
    assert not final["disable_notification"], "the final reply must notify"

    assert any(call["method"] == "delete" for call in recorder.calls), (
        "the silent preview must be deleted before the final message"
    )


async def test_tool_call_shows_a_working_status(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="call_echo", name="echo", args={})],
                    finish_reason="tool_calls",
                )
            ],
            text_chunks("fatto"),
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    service.registry.register(EchoTool())
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("echeggia"))

    assert any("Working: echo" in call["text"] for call in recorder.calls)
    assert recorder.calls[-1]["text"] == "fatto"

    await service.shutdown()


async def test_working_status_is_removed_when_pausing_for_approval(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    tool = ConfirmTool()
    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="call_1", name="confirm", args={"text": "one"})],
                    finish_reason="tool_calls",
                )
            ],
            [
                StreamChunk(
                    tool_calls=[ToolCallRequest(id="call_2", name="confirm", args={"text": "two"})],
                    finish_reason="tool_calls",
                )
            ],
            text_chunks("end"),
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    service.registry.register(tool)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("do it"))
    await bot.handle_approval_callback(make_callback(f"{APPROVE_PREFIX}call_1"))

    working_index = next(
        index
        for index, call in enumerate(recorder.calls)
        if call["method"] == "send" and "Working: confirm" in call["text"]
    )
    after_working = recorder.calls[working_index + 1 :]
    assert any(call["method"] == "delete" for call in after_working)
    assert after_working[-1]["reply_markup"] is not None

    await service.shutdown()


async def test_not_modified_edit_does_not_duplicate_the_final(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend(
        [[StreamChunk(delta_text="Hello "), StreamChunk(delta_text="world", finish_reason="stop")]]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = NotModifiedBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("saluta"))

    finals = [
        call
        for call in recorder.calls
        if call["method"] == "send" and call["text"] == "Hello world"
    ]
    assert len(finals) == 1

    await service.shutdown()


async def test_command_menu_is_published(bot_env: Any) -> None:
    bot, recorder, _, _ = bot_env

    await bot.set_commands()

    published = next(c for c in recorder.calls if c["method"] == "set_my_commands")
    assert published["commands"] == COMMANDS
    assert [command.command for command in published["commands"]] == [
        "new",
        "auto",
        "manual",
        "context",
        "compact",
    ]


async def test_context_command_reports_stats(bot_env: Any) -> None:
    bot, recorder, _, _ = bot_env
    await bot.handle_message(make_message("ciao"))
    recorder.calls.clear()

    await bot.handle_message(make_message("/context"))

    reply = recorder.calls[-1]["text"]
    assert "Context:" in reply
    assert "tokens" in reply


async def test_compact_command_reports_nothing_to_do(bot_env: Any) -> None:
    bot, recorder, _, _ = bot_env

    await bot.handle_message(make_message("/compact"))

    assert recorder.calls[-1]["text"] == "Not enough context to compact."


async def test_typing_action_precedes_output(bot_env: Any) -> None:
    bot, recorder, _, _ = bot_env

    await bot.handle_message(make_message("saluta"))

    assert not any(call["text"] == "..." for call in recorder.calls)

    methods = [call["method"] for call in recorder.calls]
    assert methods.count("chat_action") >= 1
    typing = recorder.calls[methods.index("chat_action")]
    assert typing["action"] == "typing"

    output_index = next(
        index
        for index, call in enumerate(recorder.calls)
        if call["method"] in {"send", "edit"} and call["text"]
    )
    assert methods.index("chat_action") < output_index


async def test_final_reply_is_rendered_as_telegram_html(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend([text_chunks("**bold** and `code`")])
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("saluta"))

    final = recorder.calls[-1]
    assert final["method"] == "send"
    assert final["parse_mode"] == "HTML"
    assert final["text"] == "<b>bold</b> and <code>code</code>"

    await service.shutdown()


async def test_html_failure_falls_back_to_plain_text(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend([text_chunks("**bold**")])
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = HtmlRejectingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("saluta"))

    final = recorder.calls[-1]
    assert final["method"] == "send"
    assert final["parse_mode"] is None
    assert final["text"] == "bold"

    await service.shutdown()


async def test_telegram_uses_the_shared_session(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend(
        [text_chunks("prima"), text_chunks("seconda"), text_chunks("terza")]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("uno", chat_id=4242))
    await bot.handle_message(make_message("due", chat_id=4242))
    await bot.handle_message(make_message("tre", chat_id=9999))

    second_turn = [m.content for m in backend.calls[1]]
    assert "uno" in second_turn
    assert "prima" in second_turn
    assert "due" in second_turn

    third_turn = [m.content for m in backend.calls[2]]
    assert "tre" in third_turn
    assert "uno" in third_turn

    await service.shutdown()


async def make_approval_bot(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch, approval_mode: str = "manual"
) -> Any:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    tool = ConfirmTool()
    backend = ScriptedLLMBackend(approval_script())
    service = AgentService(app_config)
    await service.setup(backend)
    service.registry.register(tool)
    bot = TelegramBot(
        service,
        TelegramChannelConfig(allowed_user_ids=[USER_ID], approval_mode=approval_mode),
        SessionManager(service),
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]
    return bot, recorder, tool, service


async def test_approval_sends_inline_keyboard(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch)

    await bot.handle_message(make_message("do it"))

    keyboard_call = next(c for c in recorder.calls if c["reply_markup"] is not None)
    markup = keyboard_call["reply_markup"]
    assert isinstance(markup, InlineKeyboardMarkup)
    datas = [
        btn.callback_data for row in markup.inline_keyboard for btn in row if btn.callback_data
    ]
    assert f"{APPROVE_PREFIX}call_1" in datas
    assert f"{DENY_PREFIX}call_1" in datas
    assert tool.executed == []

    await service.shutdown()


async def test_callback_approve_resumes_and_executes(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch)
    await bot.handle_message(make_message("do it"))

    await bot.handle_approval_callback(make_callback(f"{APPROVE_PREFIX}call_1"))

    assert tool.executed == [{"text": "boom"}]
    assert any(call["method"] == "answer" for call in recorder.calls)
    assert recorder.calls[-1]["text"] == "end"

    await service.shutdown()


async def test_callback_deletes_approval_message(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, _, service = await make_approval_bot(app_config, monkeypatch)
    await bot.handle_message(make_message("do it"))
    recorder.calls.clear()

    await bot.handle_approval_callback(make_callback(f"{APPROVE_PREFIX}call_1"))

    deletes = [
        call for call in recorder.calls if call["method"] == "delete" and call["message_id"] == 56
    ]
    assert len(deletes) == 1
    assert deletes[0]["chat_id"] == CHAT_ID

    await service.shutdown()


async def test_callback_deny_refuses_tool(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch)
    await bot.handle_message(make_message("do it"))

    await bot.handle_approval_callback(make_callback(f"{DENY_PREFIX}call_1"))

    assert tool.executed == []
    assert any(call["method"] == "answer" for call in recorder.calls)
    assert recorder.calls[-1]["text"] == "end"

    await service.shutdown()


async def test_callback_from_disallowed_user_is_not_resumed(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, _, tool, service = await make_approval_bot(app_config, monkeypatch)
    await bot.handle_message(make_message("do it"))

    await bot.handle_approval_callback(make_callback(f"{APPROVE_PREFIX}call_1", user_id=999))

    assert tool.executed == []

    await service.shutdown()


async def test_auto_command_sets_session_mode_without_running_agent(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch)

    await bot.handle_message(make_message("/auto"))

    assert len(recorder.calls) == 1
    assert "auto" in recorder.calls[0]["text"].lower()
    assert "manual" not in recorder.calls[0]["text"].lower()
    assert tool.executed == []

    await bot.handle_message(make_message("do it"))

    assert tool.executed == [{"text": "boom"}]
    assert all(call["reply_markup"] is None for call in recorder.calls)
    assert recorder.calls[-1]["text"] == "end"

    await service.shutdown()


async def test_manual_command_reenables_approvals(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch)
    await bot.handle_message(make_message("/auto"))

    recorder.calls.clear()
    await bot.handle_message(make_message("/manual"))

    assert "manual" in recorder.calls[-1]["text"].lower()
    assert "auto" not in recorder.calls[-1]["text"].lower()

    await bot.handle_message(make_message("do it"))

    assert tool.executed == []
    assert any(call["reply_markup"] is not None for call in recorder.calls)

    await service.shutdown()


async def test_approval_mode_is_shared(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch)
    await bot.handle_message(make_message("/auto", chat_id=111, user_id=USER_ID))

    await bot.handle_message(make_message("do it", chat_id=222, user_id=USER_ID))

    assert tool.executed == [{"text": "boom"}]
    assert all(call["reply_markup"] is None for call in recorder.calls)

    await service.shutdown()


async def test_config_default_auto_skips_approval(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch, "auto")

    await bot.handle_message(make_message("do it"))

    assert tool.executed == [{"text": "boom"}]
    assert all(call["reply_markup"] is None for call in recorder.calls)
    assert recorder.calls[-1]["text"] == "end"

    await service.shutdown()


async def test_persisted_mode_overrides_config_default(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, recorder, tool, service = await make_approval_bot(app_config, monkeypatch, "auto")
    thread_id = await bot.sessions.thread_id()
    await service.set_approval_mode(thread_id, "manual")

    await bot.handle_message(make_message("do it"))

    assert tool.executed == []
    assert any(call["reply_markup"] is not None for call in recorder.calls)

    await service.shutdown()


async def test_new_command_starts_a_fresh_thread(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend([text_chunks("prima"), text_chunks("dopo")])
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("uno", chat_id=4242))
    await bot.handle_message(make_message("/new", chat_id=4242))
    await bot.handle_message(make_message("due", chat_id=4242))

    assert any("new session" in call["text"] for call in recorder.calls)

    last_turn = [message.content for message in backend.calls[-1]]
    assert "due" in last_turn
    assert "uno" not in last_turn
    assert "prima" not in last_turn

    await service.shutdown()


async def test_agent_sends_workspace_file(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    workspace = app_config.agent.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "report.txt").write_text("data")
    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallRequest(
                            id="call_send",
                            name="send_file",
                            args={"path": "report.txt", "caption": "ecco"},
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            text_chunks("inviato"),
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_message(make_message("manda il report"))

    doc_calls = [call for call in recorder.calls if call["method"] == "send_document"]
    assert len(doc_calls) == 1
    assert doc_calls[0]["chat_id"] == CHAT_ID
    assert doc_calls[0]["caption"] == "ecco"
    document = doc_calls[0]["document"]
    assert isinstance(document, FSInputFile)
    assert document.path == str((workspace / "report.txt").resolve())

    await service.shutdown()


async def test_incoming_document_is_saved_and_announced(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend([text_chunks("ricevuto")])
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_file(make_document_message("note.txt", caption="leggi"))

    download_calls = [call for call in recorder.calls if call["method"] == "download"]
    assert len(download_calls) == 1
    destination = Path(download_calls[0]["destination"])
    assert destination == app_config.agent.workspace / "incoming" / str(CHAT_ID) / "note.txt"
    assert destination.exists()

    history = " ".join(str(message.content) for message in backend.calls[-1])
    assert "leggi" in history
    assert "incoming" in history

    await service.shutdown()


async def test_incoming_photo_is_saved_as_jpg(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend([text_chunks("ok")])
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_file(make_photo_message())

    download_calls = [call for call in recorder.calls if call["method"] == "download"]
    destination = Path(download_calls[0]["destination"])
    assert destination.name == "photo_photo-unique.jpg"
    assert destination.exists()

    last_message = backend.calls[-1][-1]
    assert isinstance(last_message.content, list)
    parts = last_message.content
    assert parts[0]["type"] == "text"
    image_part = next(part for part in parts if part["type"] == "image_url")
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")

    await service.shutdown()


async def test_disallowed_user_file_is_ignored(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend([text_chunks("ok")])
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    await bot.handle_file(make_document_message(user_id=999))

    assert recorder.calls == []
    assert backend.calls == []

    await service.shutdown()


class GatedTelegramBackend:
    """Blocks the first reply so a second chat message can barge in."""

    def __init__(self) -> None:
        self.calls: list[list[BaseMessage]] = []
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()

    async def astream(
        self, messages: list[BaseMessage], tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append(messages)
        if len(self.calls) == 1:
            yield StreamChunk(delta_text="partial", finish_reason=None)
            self.entered.set()
            await self.gate.wait()
            yield StreamChunk(delta_text=" ignored", finish_reason="stop")
        else:
            yield StreamChunk(delta_text="final answer", finish_reason="stop")

    async def acomplete(
        self, messages: list[BaseMessage], tools: list[dict[str, Any]] | None = None
    ) -> StreamChunk:
        self.calls.append(messages)
        return StreamChunk(delta_text="final answer", finish_reason="stop")


async def _wait_for(predicate: Any, timeout: float = 1.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def test_new_message_discards_the_previous_reply(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = GatedTelegramBackend()
    service = AgentService(app_config)
    await service.setup(backend)
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    first = asyncio.create_task(bot.handle_message(make_message("first")))
    await asyncio.wait_for(backend.entered.wait(), timeout=1.0)
    await _wait_for(
        lambda: any(
            call["method"] == "send" and "partial" in call["text"] for call in recorder.calls
        )
    )

    await bot.handle_message(make_message("second"))
    await asyncio.wait_for(first, timeout=1.0)

    assert any(call["method"] == "delete" for call in recorder.calls), "old reply must be removed"
    assert any(call["text"] == "final answer" for call in recorder.calls)

    await service.shutdown()


class DelegateStub:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="delegate",
            description="Delegate a subtask.",
            parameters={
                "type": "object",
                "properties": {
                    "profile": {"type": "string"},
                    "task": {"type": "string"},
                },
                "required": ["profile", "task"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return f"summary from {args['profile']}"


async def test_working_preview_lists_spawned_subagents(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    backend = ScriptedLLMBackend(
        [
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallRequest(
                            id="d1",
                            name="delegate",
                            args={"profile": "research", "task": "a"},
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallRequest(
                            id="d2",
                            name="delegate",
                            args={"profile": "code", "task": "b"},
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            text_chunks("fatto"),
        ]
    )
    service = AgentService(app_config)
    await service.setup(backend)
    service.registry.register(DelegateStub())
    bot = TelegramBot(
        service, TelegramChannelConfig(allowed_user_ids=[USER_ID]), SessionManager(service)
    )
    recorder = RecordingBot()
    bot.bot = recorder  # type: ignore[assignment]

    try:
        await bot.handle_message(make_message("delega"))
    finally:
        await service.shutdown()

    previews = [
        call["text"]
        for call in recorder.calls
        if call["method"] in {"send", "edit"} and "Working: delegate" in call["text"]
    ]
    assert any("delegate (research)" in text for text in previews)
    assert any("delegate (research, code)" in text for text in previews)
