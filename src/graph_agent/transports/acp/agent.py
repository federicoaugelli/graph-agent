from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self
from uuid import UUID, uuid4

from acp import PROTOCOL_VERSION, Client, RequestError, schema

from graph_agent.config import AppConfig
from graph_agent.events import (
    ApprovalRequestEvent,
    CancelledEvent,
    CompactionEvent,
    ErrorEvent,
    Event,
    FileEvent,
    MetricsEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from graph_agent.tools.base import resolve_within
from graph_agent.transports.acp.tools import (
    ReadOpenBotAttachment,
    Server,
    SessionTools,
    ShareWithOpenBot,
    forwarded_tools,
    share_file,
    transfer_folders,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from graph_agent.core.service import AgentService


def prompt_parts(blocks: Sequence[Any]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, schema.TextContentBlock):
            parts.append({"type": "text", "text": block.text})
        elif isinstance(block, schema.ImageContentBlock):
            url = f"data:{block.mime_type};base64,{block.data}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif isinstance(block, schema.ResourceContentBlock):
            parts.append({"type": "text", "text": f"{block.name}: {block.uri}"})
        elif isinstance(block, schema.EmbeddedResourceContentBlock):
            resource = block.resource
            if isinstance(resource, schema.TextResourceContents):
                parts.append({"type": "text", "text": f"{resource.uri}\n{resource.text}"})
            elif resource.mime_type and resource.mime_type.startswith("image/"):
                url = f"data:{resource.mime_type};base64,{resource.blob}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                raise RequestError.invalid_params({"reason": "Unsupported binary resource"})
        else:
            raise RequestError.invalid_params({"reason": "Unsupported ACP prompt content"})
    return parts


@dataclass
class Chat:
    thread: str
    tools: SessionTools
    graph: CompiledStateGraph | None
    instructions: str | None
    handle: str | None
    model: str
    active: asyncio.Task[Any] | None = None
    routine: str | None = None


class GraphACP:
    def __init__(
        self,
        service: AgentService | None = None,
        *,
        workspace: Path | None,
        local_config: AppConfig | None = None,
    ) -> None:
        self._service = service
        self._local_config = local_config
        self._setup_lock = asyncio.Lock()
        self._openbot = False
        self.workspace = workspace.resolve() if workspace is not None else None
        self.chats: dict[str, Chat] = {}
        self.client: Client

    @property
    def service(self) -> AgentService:
        assert self._service is not None
        return self._service

    @property
    def config(self) -> AppConfig:
        return self._local_config or self.service.config

    @property
    def _context_window(self) -> int:
        if self._local_config is not None:
            return self._local_config.acp.context_token_limit
        return self.service.config.agent.context_token_limit

    async def _setup_local(self) -> None:
        if self._local_config is None:
            return
        async with self._setup_lock:
            if self._service is not None:
                return
            from graph_agent.core.service import AgentService

            config = self._local_config.model_copy(deep=True)
            assert self.workspace is not None
            config.sandbox.workspace_only = True
            config.agent.checkpoint_durability = "exit"
            config.agent.latency_metrics = True
            config.agent.context_token_limit = min(
                config.agent.context_token_limit,
                self._context_window,
                config.acp.compaction_threshold,
            )
            config.agent.compaction_keep_messages = min(
                config.agent.compaction_keep_messages, config.acp.compaction_keep_messages
            )
            config.agent.max_tool_output_chars = min(
                config.agent.max_tool_output_chars, config.acp.max_tool_output_chars
            )
            config.agent.workspace = config.tools.filesystem.root = self.workspace
            database = self.workspace / ".graph-agent" / "checkpoints.sqlite"
            if database.resolve() != database:
                raise RequestError.invalid_params({"reason": "Invalid agent state directory"})
            config.agent.checkpointer_db = database
            if config.memory.enabled:
                resolve_within(self.workspace, str(config.memory.dir / "MEMORY.md"))
            if config.skills.enabled:
                resolve_within(self.workspace, str(config.skills.dir))
            service = AgentService(config)
            try:
                await service.setup()
            except BaseException:
                await service.shutdown()
                raise
            self._service = service

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, typ: type[BaseException] | None, value: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            await asyncio.gather(*(self.close_session(key) for key in list(self.chats)))
        finally:
            if self._local_config is not None and self._service is not None:
                await self._service.shutdown()

    def on_connect(self, conn: Client) -> None:
        self.client = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> schema.InitializeResponse:
        self._openbot = getattr(kwargs.get("client_info"), "name", "") == "openbot"
        return schema.InitializeResponse.model_validate(
            {
                "protocolVersion": PROTOCOL_VERSION,
                "agentInfo": {"name": "graph-agent", "version": "0.1.0"},
                "agentCapabilities": {
                    "loadSession": True,
                    "promptCapabilities": {"image": True, "embeddedContext": True},
                    "mcpCapabilities": {"http": True, "sse": True},
                    "sessionCapabilities": {"close": {}, "additionalDirectories": {}},
                },
            }
        )

    async def _attach(
        self,
        cwd: str,
        key: str,
        servers: Sequence[Server],
        fresh: bool,
        system_prompt: schema.SystemPrompt | None,
        metadata: dict[str, Any],
    ) -> Chat:
        try:
            if UUID(key).hex != key or not Path(cwd).is_absolute():
                raise ValueError
        except ValueError as exc:
            raise RequestError.invalid_params({"reason": "Invalid session or cwd"}) from exc
        if self._local_config is not None:
            if self._local_config.mcp.servers:
                raise RequestError.invalid_params({"reason": "Supply MCP servers via ACP"})
            if not Path(cwd).is_dir():
                raise RequestError.invalid_params({"reason": "Workspace is not a directory"})
            if self.workspace is None:
                self.workspace = Path(cwd).resolve(strict=True)
        if self.workspace is not None and Path(cwd).resolve() != self.workspace:
            raise RequestError.invalid_params(
                {"reason": "Session cwd differs from process workspace"}
            )
        folder = hashlib.sha256(cwd.encode()).hexdigest()[:24]
        thread = f"acp:{folder}:{key}"
        if not fresh:
            await self._setup_local()
            if await self.service.get_approval_mode(thread) is None:
                raise RequestError.resource_not_found(key)
        if key in self.chats:
            await self.close_session(key)
        resources = SessionTools()
        handle = None
        instructions = ""
        if system_prompt is not None:
            if system_prompt.mode != "append" or any(
                not isinstance(b, schema.TextContentBlock) for b in system_prompt.content
            ):
                raise RequestError.invalid_params({"reason": "Only appended text is supported"})
            instructions += "\n" + "\n".join(
                b.text for b in system_prompt.content if isinstance(b, schema.TextContentBlock)
            )
        try:
            if self.workspace is None:
                if servers:
                    raise RequestError.invalid_params({"reason": "MCP belongs on the client host"})
                binding = metadata.get("graphAgentBridge")
                tools = forwarded_tools(binding, self.client) if binding else []
                handle = binding["handle"] if binding else None
                if handle:
                    tools.append(ShareWithOpenBot(self.client, handle))
                    instructions += (
                        "\nYour filesystem and shell work on Fefe. Use openbot_workspace for files "
                        "on the OpenBot host. Use share_with_openbot to copy a Fefe file to the "
                        "OpenBot "
                        "workspace before passing its OpenBot path to another agent."
                    )
                resources.tools = {tool.spec.name: tool for tool in tools}
            else:
                await resources.open(servers, self.workspace)
                transfers = transfer_folders(metadata.get("additional_directories", []))
                if transfers:
                    reader = ReadOpenBotAttachment(transfers)
                    resources.tools[reader.spec.name] = reader
            if fresh and self._local_config is None:
                await self.service.set_approval_mode(thread, "manual")
            await self.client.session_update(
                key,
                schema.AvailableCommandsUpdate(
                    available_commands=[
                        schema.AvailableCommand(
                            name="compact",
                            description="Riassumi la cronologia conservando i messaggi recenti.",
                        )
                    ]
                ),
            )
            chat = Chat(
                thread,
                resources,
                None,
                instructions or None,
                handle,
                self.config.models.brain.model,
            )
            self.chats[key] = chat
            return chat
        except BaseException:
            await resources.close()
            raise

    def _models(self) -> list[str]:
        return list(dict.fromkeys([self.config.models.brain.model, *self.config.acp.models]))

    def _model_options(
        self,
        chat: Chat,
    ) -> list[schema.SessionConfigOptionSelect | schema.SessionConfigOptionBoolean]:
        return [
            schema.SessionConfigOptionSelect(
                id="model",
                name="Model",
                category="model",
                current_value=chat.model,
                options=[schema.SessionConfigSelectOption(value=m, name=m) for m in self._models()],
                type="select",
            )
        ]

    async def set_config_option(
        self, session_id: str, config_id: str, value: str | bool, **kwargs: Any
    ) -> schema.SetSessionConfigOptionResponse:
        if session_id not in self.chats:
            raise RequestError.resource_not_found(session_id)
        chat = self.chats[session_id]
        if (
            chat.active
            or config_id != "model"
            or not isinstance(value, str)
            or value not in self._models()
        ):
            raise RequestError.invalid_params({"reason": "Unavailable session option"})
        if chat.model != value:
            chat.model = value
            chat.graph = None
        return schema.SetSessionConfigOptionResponse(config_options=self._model_options(chat))

    async def new_session(
        self,
        cwd: str,
        mcp_servers: Sequence[Server] | None = None,
        system_prompt: schema.SystemPrompt | None = None,
        **kwargs: Any,
    ) -> schema.NewSessionResponse:
        key = uuid4().hex
        chat = await self._attach(cwd, key, mcp_servers or [], True, system_prompt, kwargs)
        return schema.NewSessionResponse(session_id=key, config_options=self._model_options(chat))

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: Sequence[Server] | None = None,
        system_prompt: schema.SystemPrompt | None = None,
        **kwargs: Any,
    ) -> schema.LoadSessionResponse:
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from graph_agent.core.compaction import estimate_context_tokens
        from graph_agent.core.messages import is_context_message, repair_tool_call_pairs

        chat = await self._attach(cwd, session_id, mcp_servers or [], False, system_prompt, kwargs)
        history = await self.service.thread_messages(chat.thread)
        for message in repair_tool_call_pairs(history):
            if is_context_message(message):
                continue
            if isinstance(message, (HumanMessage, AIMessage)) and message.text:
                kind = (
                    schema.UserMessageChunk
                    if isinstance(message, HumanMessage)
                    else schema.AgentMessageChunk
                )
                await self.client.session_update(
                    session_id, kind(content=schema.TextContentBlock(text=message.text))
                )
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    await self._update(
                        session_id,
                        chat,
                        ToolCallEvent(
                            tool_call_id=str(call["id"]), name=call["name"], args=call["args"]
                        ),
                    )
            elif isinstance(message, ToolMessage):
                await self.client.session_update(
                    session_id,
                    schema.ToolCallProgress(
                        tool_call_id=message.tool_call_id,
                        raw_output=message.content,
                        status="failed" if message.status == "error" else "completed",
                    ),
                )
        if history:
            await self._usage(session_id, estimate_context_tokens(history))
        return schema.LoadSessionResponse(config_options=self._model_options(chat))

    async def close_session(self, session_id: str, **kwargs: Any) -> None:
        chat = self.chats.pop(session_id, None)
        if chat:
            if chat.active and not chat.active.done():
                chat.active.cancel()
                await asyncio.gather(chat.active, return_exceptions=True)
            await chat.tools.close()

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        chat = self.chats.get(session_id)
        if chat and chat.active:
            chat.active.cancel()
            await asyncio.gather(chat.active, return_exceptions=True)

    async def prompt(
        self, prompt: Sequence[Any], session_id: str, **kwargs: Any
    ) -> schema.PromptResponse:
        from graph_agent.core.compaction import estimate_context_tokens
        from graph_agent.transports.acp.context import routine_name, session_input

        chat = self.chats.get(session_id)
        if chat is None:
            raise RequestError.resource_not_found(session_id)
        if chat.active:
            raise RequestError.invalid_request({"reason": "Turn already in progress"})
        chat.active = asyncio.current_task()
        try:
            user_input = session_input(prompt_parts(prompt), openbot=self._openbot)
            await self._setup_local()
            body = user_input[-1].content
            if isinstance(body, str) and body.strip() in {"/compact", "!compact"}:
                await self._compact(session_id, chat)
                return schema.PromptResponse(stop_reason="end_turn")
            if self._local_config is not None:
                budget = self._context_window - self.config.models.brain.max_tokens
                if estimate_context_tokens(user_input) > budget:
                    raise RequestError.invalid_params(
                        {"reason": "Input too large for the context window. Split the request."}
                    )
            routine = routine_name(user_input[-1].text) if self._openbot else None
            if chat.graph is None or chat.routine != routine:
                chat.graph = self.service.graph_with_tools(
                    list(chat.tools.tools.values()),
                    model=chat.model,
                    schema_budget=self.config.acp.tool_schema_budget_chars,
                    allowed_tools=self.config.acp.routine_tools.get(routine) if routine else None,
                )
                chat.routine = routine
            instructions = None
            if chat.instructions:
                instructions = (self.service.base_system_prompt or "") + chat.instructions
            await self.service.clear_pending_turn(chat.thread, graph=chat.graph)
            stream = self.service.run(
                chat.thread,
                user_input,
                approval_mode="manual",
                graph=chat.graph,
                system_prompt=instructions,
            )
            while True:
                decision = None
                async with aclosing(stream) as events:
                    async for event in events:
                        if isinstance(event, ApprovalRequestEvent):
                            decision = (event.approval_id, await self._approve(session_id, event))
                            break
                        if isinstance(event, CancelledEvent):
                            return schema.PromptResponse(stop_reason="cancelled")
                        await self._update(session_id, chat, event)
                if decision is None:
                    return schema.PromptResponse(stop_reason="end_turn")
                stream = self.service.resume(chat.thread, *decision, graph=chat.graph)
        except asyncio.CancelledError:
            if self._service is not None:
                await self.service.clear_pending_turn(chat.thread, graph=chat.graph)
            return schema.PromptResponse(stop_reason="cancelled")
        finally:
            chat.active = None

    async def _compact(self, key: str, chat: Chat) -> None:
        if await self.service.pending_approval(chat.thread):
            await self._update(
                key, chat, TokenEvent("Completa prima la richiesta di approvazione.")
            )
            return
        changed = await self.service.compact_session(chat.thread, model=chat.model)
        text = "Contesto compattato." if changed else "Nessun messaggio da compattare."
        await self._update(key, chat, TokenEvent(text))
        _, used = await self.service.context_stats(chat.thread)
        await self._usage(key, used)

    async def _usage(self, key: str, used: int | None) -> None:
        if used is not None and self._context_window > 0:
            await self.client.session_update(
                key, schema.UsageUpdate(used=used, size=self._context_window)
            )

    async def _approve(self, key: str, event: ApprovalRequestEvent) -> bool:
        execute = event.name in {"shell", "execute_code"}
        details = event.args.get("command") or event.args.get("code") or event.name
        title = f"Run {details}" if execute else event.name
        result = await self.client.request_permission(
            session_id=key,
            tool_call=schema.ToolCallUpdate(
                tool_call_id=event.tool_call_id,
                title=title,
                raw_input=event.args,
                kind="execute" if execute else None,
            ),
            options=[
                schema.PermissionOption(option_id="allow", name="Allow once", kind="allow_once"),
                schema.PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
            ],
        )
        return (
            isinstance(result.outcome, schema.AllowedOutcome)
            and result.outcome.option_id == "allow"
        )

    async def _update(self, key: str, chat: Chat, event: Event) -> None:
        update: schema.ToolCallStart | schema.ToolCallProgress | schema.AgentMessageChunk
        if isinstance(event, MetricsEvent):
            await self._usage(key, event.context_tokens)
            return
        if isinstance(event, CompactionEvent):
            if chat.routine:
                return
            update = schema.AgentMessageChunk(
                content=schema.TextContentBlock(text="*Contesto compattato automaticamente.*\n\n")
            )
        elif isinstance(event, TokenEvent):
            update = schema.AgentMessageChunk(content=schema.TextContentBlock(text=event.delta))
        elif isinstance(event, ToolCallEvent):
            update = schema.ToolCallStart(
                tool_call_id=event.tool_call_id,
                title=event.name,
                name=event.name,
                raw_input=event.args,
                status="in_progress",
            )
        elif isinstance(event, ToolResultEvent):
            update = schema.ToolCallProgress(
                tool_call_id=event.tool_call_id,
                title=event.name,
                raw_output=event.result,
                status="failed" if event.is_error else "completed",
            )
        elif isinstance(event, FileEvent):
            path = resolve_within(self.service.config.agent.workspace, event.path)
            location = str(path)
            if chat.handle:
                location = await share_file(self.client, chat.handle, path)
            caption = f" — {event.caption}" if event.caption else ""
            update = schema.AgentMessageChunk(
                content=schema.TextContentBlock(text=f"\nFile: `{location}`{caption}\n"),
            )
        elif isinstance(event, ErrorEvent):
            raise RequestError(-32603, event.message)
        else:
            return
        await self.client.session_update(key, update)
