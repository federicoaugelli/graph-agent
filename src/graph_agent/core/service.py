from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator, AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import aiosqlite
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from graph_agent.bus import EventBus
from graph_agent.config import AppConfig
from graph_agent.core.compaction import compact, estimate_context_tokens
from graph_agent.core.graph import build_agent_graph
from graph_agent.core.metrics import RunMetrics, reset_run_metrics, start_run_metrics
from graph_agent.core.state import AgentState, ApprovalMode
from graph_agent.events import (
    ApprovalRequestEvent,
    CancelledEvent,
    CompactionEvent,
    DoneEvent,
    ErrorEvent,
    Event,
    FileEvent,
    MetricsEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from graph_agent.mcp.client import MCPClientManager
from graph_agent.memory import MemoryStore
from graph_agent.models.llm import LLMBackend, OpenAICompatBackend
from graph_agent.skills import SkillStore
from graph_agent.tools import (
    DelegateTool,
    ExecuteCodeTool,
    FilesystemTool,
    SendFileTool,
    ToolRegistry,
    WebFetchTool,
    WebSearchTool,
)
from graph_agent.tools.base import Tool
from graph_agent.tools.discovery import SessionRegistry
from graph_agent.tools.process import ProcessRegistry, ProcessTool
from graph_agent.tools.program import ProgramTool
from graph_agent.tools.shell import ShellTool

_EVENT_TYPES = (
    ApprovalRequestEvent,
    CompactionEvent,
    DoneEvent,
    ErrorEvent,
    FileEvent,
    MetricsEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)


class AgentService:
    """The only core API: transports talk exclusively to this class.

    run() yields a stream of events (token, tool_call, approval, done).
    resume() continues a session waiting for approval (LangGraph interrupt).
    """

    def __init__(self, config: AppConfig, bus: EventBus | None = None) -> None:
        self.config = config
        self.bus = bus or EventBus()
        self._processes = ProcessRegistry()
        self._graph: CompiledStateGraph | None = None
        self._backend: LLMBackend | None = None
        self._registry: ToolRegistry | None = None
        self._profile_graphs: dict[str, CompiledStateGraph] = {}
        self._profile_backends: dict[str, LLMBackend] = {}
        self._model_backends: dict[str, LLMBackend] = {}
        self._checkpointer: AsyncSqliteSaver | None = None
        self._db_conn: aiosqlite.Connection | None = None
        self._memory: MemoryStore | None = None
        self._skills: SkillStore | None = None
        self._mcp: MCPClientManager | None = None
        self._default_system_prompt: str | None = None
        self._active: dict[str, asyncio.Task[None]] = {}

    @property
    def registry(self) -> ToolRegistry:
        if self._registry is None:
            raise RuntimeError("service not initialized")
        return self._registry

    @property
    def default_system_prompt(self) -> str | None:
        """Composed system prompt (persona + skills + memory), if the service is set up."""
        return self._default_system_prompt

    @property
    def base_system_prompt(self) -> str | None:
        """Persona/system prompt only, without skills or memory.

        Used by lean clients (realtime) that should not carry the brain's full
        knowledge and delegate heavy work instead.
        """
        return self._base_system_prompt()

    async def setup(
        self,
        backend: LLMBackend | None = None,
        *,
        profile_backends: dict[str, LLMBackend] | None = None,
    ) -> None:
        """Initialize LLM backend, tool registry, checkpointer and compile the graph."""
        if self._graph is not None:
            return

        backend = backend or OpenAICompatBackend(self.config.models.brain)
        self._backend = backend
        self._profile_backends = dict(profile_backends or {})

        registry = ToolRegistry()
        self._registry = registry

        workspace = Path(self.config.agent.workspace)
        workspace.mkdir(parents=True, exist_ok=True)

        if self.config.memory.enabled:
            self._memory = MemoryStore(workspace, self.config.memory.dir)
            self._memory.ensure()

        if self.config.skills.enabled:
            self._skills = SkillStore(workspace, self.config.skills.dir)
            self._skills.ensure()

        self._default_system_prompt = self._resolve_system_prompt()

        if self.config.tools.filesystem.enabled:
            root = Path(self.config.tools.filesystem.root)
            root.mkdir(parents=True, exist_ok=True)
            registry.register(FilesystemTool(root))
            registry.register(SendFileTool())

        if self.config.tools.web_search.enabled:
            registry.register(WebSearchTool(self.config.tools.web_search))

        if self.config.tools.web_fetch.enabled:
            registry.register(WebFetchTool(self.config.tools.web_fetch))

        if self.config.tools.shell.enabled:
            registry.register(ShellTool(self.config.sandbox, registry=self._processes))
            registry.register(ProcessTool(self._processes, self.config.sandbox))

        if self.config.tools.execute_code.enabled:
            registry.register(
                ExecuteCodeTool(self.config.tools.execute_code, self.config.sandbox, registry)
            )

        for name, program in self.config.tools.programs.items():
            if program.workspace == workspace.resolve():
                registry.register(ProgramTool(name, program))

        if self.config.mcp.servers:
            self._mcp = MCPClientManager(self.config.mcp.servers)
            await self._mcp.connect_all()
            self._mcp.register_tools(registry)

        if self.config.subagents.enabled and self.config.subagents.profiles:
            registry.register(DelegateTool(self, self.config.subagents.profiles))

        checkpoint_path = Path(self.config.agent.checkpointer_db)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self._db_conn = await aiosqlite.connect(str(checkpoint_path))
        self._checkpointer = AsyncSqliteSaver(self._db_conn)
        await self._checkpointer.setup()

        self._graph = build_agent_graph(
            backend=backend,
            registry=registry,
            config=self.config,
            max_iterations=self.config.agent.max_iterations,
            checkpointer=self._checkpointer,
        )

    def _resolve_system_prompt(self) -> str | None:
        return self._compose_prompt(self._base_system_prompt())

    def _compose_prompt(self, base: str | None) -> str | None:
        prompt = base
        if coding := self.config.agent.coding_instructions:
            prompt = f"{base}\n\n{coding}" if base else coding
        if guidance := self._subagent_guidance():
            prompt = f"{prompt}\n\n{guidance}" if prompt else guidance
        if self._skills is not None:
            prompt = self._skills.compose(prompt)
        if self._memory is not None:
            prompt = self._memory.compose(prompt)
        return prompt

    def _subagent_guidance(self) -> str | None:
        subagents = self.config.subagents
        if not subagents.enabled or not subagents.profiles:
            return None
        return (
            "You may delegate long, clearly separable subtasks with the delegate tool, "
            "choosing the profile whose description matches the task. Delegate only when "
            "necessary: answering directly is cheaper and faster, but if the user "
            "explicitly asks to use a subagent or the delegate tool, always delegate to "
            "the matching profile. Workers see only the task text you write, so make it "
            "self-contained, and rely on their summary."
        )

    def _base_system_prompt(self) -> str | None:
        persona_file = self.config.agent.persona_file
        if persona_file is None:
            return self.config.agent.system_prompt
        if not persona_file.exists():
            raise ValueError(f"persona file not found: {persona_file}")
        return persona_file.read_text()

    async def shutdown(self) -> None:
        for task in list(self._active.values()):
            await _cancel_task(task)
        self._active.clear()

        await self._processes.shutdown()

        if self._db_conn is not None:
            await self._db_conn.close()
            self._db_conn = None

        if self._mcp is not None:
            await self._mcp.shutdown()
            self._mcp = None

        self._graph = None
        self._checkpointer = None
        self._registry = None
        self._backend = None
        self._profile_graphs.clear()
        self._profile_backends.clear()
        self._model_backends.clear()
        self._memory = None
        self._skills = None
        self._default_system_prompt = None

    def _backend_for_model(self, model: str | None) -> LLMBackend:
        if self._backend is None:
            raise RuntimeError("service not initialized")
        brain = self.config.models.brain
        if not model or model == brain.model:
            return self._backend
        if model not in self._model_backends:
            self._model_backends[model] = OpenAICompatBackend(
                brain.model_copy(update={"model": model})
            )
        return self._model_backends[model]

    def graph_with_tools(
        self,
        tools: list[Tool],
        *,
        model: str | None = None,
        schema_budget: int = 0,
        allowed_tools: list[str] | None = None,
    ) -> CompiledStateGraph | None:
        backend = self._backend_for_model(model)
        if backend is self._backend and not tools and allowed_tools is None:
            return None
        registry: ToolRegistry = SessionRegistry(self.registry, tools, schema_budget=schema_budget)
        if allowed_tools is not None:
            registry = registry.subset([n for n in registry.names() if n in allowed_tools])
        return build_agent_graph(backend, registry, self.config, checkpointer=self._checkpointer)

    async def run(
        self,
        session_id: str,
        user_input: str | list[dict[str, Any]] | list[BaseMessage],
        *,
        approval_mode: ApprovalMode | None = None,
        system_prompt: str | None = None,
        graph: CompiledStateGraph | None = None,
    ) -> AsyncGenerator[Event, None]:
        await self._require_graph()

        input_state: AgentState = {
            "messages": _to_messages(user_input),
            "session_id": session_id,
            "iterations": 0,
        }
        if approval_mode is not None:
            input_state["approval_mode"] = approval_mode
        prompt: str | None
        if system_prompt is not None:
            prompt = self._compose_prompt(system_prompt)
        else:
            prompt = self._default_system_prompt
        if prompt is not None:
            input_state["system_prompt"] = prompt

        async for event in self._guard_stream(input_state, session_id, graph=graph):
            yield event

    async def run_subagent(
        self,
        profile_name: str,
        task: str,
        *,
        session_id: str,
        approval_mode: ApprovalMode | None = None,
    ) -> AsyncGenerator[Event, None]:
        """Run a worker profile on its own thread: scoped tools, lean prompt, own limits."""
        profile = self.config.subagents.profiles[profile_name]
        graph = await self._profile_graph(profile_name)
        input_state: AgentState = {
            "messages": [HumanMessage(content=task)],
            "session_id": session_id,
            "iterations": 0,
            "system_prompt": (
                "You are a focused worker subagent. "
                f"Role: {profile.description}\n"
                "Complete the assigned task, then reply with a concise summary of the result."
            ),
        }
        if approval_mode is not None:
            input_state["approval_mode"] = approval_mode
        async for event in self._guard_stream(input_state, session_id, graph=graph):
            yield event

    async def _profile_graph(self, profile_name: str) -> CompiledStateGraph:
        cached = self._profile_graphs.get(profile_name)
        if cached is not None:
            return cached
        await self._require_graph()
        profile = self.config.subagents.profiles[profile_name]
        backend = self._profile_backends.get(profile_name)
        if backend is None:
            brain = self.config.models.brain
            backend = OpenAICompatBackend(
                brain.model_copy(
                    update={
                        "model": profile.model,
                        "max_tokens": profile.max_tokens or brain.max_tokens,
                    }
                )
            )
        graph = build_agent_graph(
            backend=backend,
            registry=self.registry.subset(profile.tools),
            config=self.config,
            max_iterations=profile.max_iterations,
            checkpointer=self._checkpointer,
        )
        self._profile_graphs[profile_name] = graph
        return graph

    async def set_approval_mode(self, session_id: str, mode: ApprovalMode) -> None:
        """Persist the approval mode for a session (survives restarts)."""
        graph = await self._require_graph()
        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        await graph.aupdate_state(config, {"approval_mode": mode}, as_node="__start__")

    async def get_approval_mode(self, session_id: str) -> ApprovalMode | None:
        """Return the persisted approval mode of a session, or None if never set."""
        graph = await self._require_graph()
        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        snapshot = await graph.aget_state(config)
        values = snapshot.values if isinstance(snapshot.values, dict) else {}
        mode = values.get("approval_mode")
        return cast(ApprovalMode, mode) if mode else None

    async def context_stats(self, session_id: str) -> tuple[int, int]:
        """Return (message_count, approximate_tokens) for a session's context."""
        messages = await self.thread_messages(session_id)
        return len(messages), estimate_context_tokens(messages)

    async def compact_session(self, session_id: str, *, model: str | None = None) -> bool:
        """Force an immediate compaction of a session. Returns False if nothing to do."""
        graph = await self._require_graph()
        backend = self._backend_for_model(model)
        messages = await self.thread_messages(session_id)
        replacement = await compact(
            backend,
            messages,
            token_limit=None,
            keep=self.config.agent.compaction_keep_messages,
        )
        if replacement is None:
            return False

        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        await graph.aupdate_state(config, {"messages": replacement}, as_node="agent")
        return True

    async def thread_messages(self, session_id: str) -> list[BaseMessage]:
        graph = await self._require_graph()
        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        snapshot = await graph.aget_state(config)
        values = snapshot.values if isinstance(snapshot.values, dict) else {}
        messages = values.get("messages")
        return list(messages) if isinstance(messages, list) else []

    async def _require_graph(self) -> CompiledStateGraph:
        if self._graph is None:
            await self.setup()
        if self._graph is None:
            raise RuntimeError("service not initialized")
        return self._graph

    async def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints and pending writes for a thread (hard reset)."""
        if self._checkpointer is not None:
            await self._checkpointer.adelete_thread(thread_id)

    async def thread_generations(self, key: str) -> tuple[int, int, float] | None:
        """Return the latest generation, highest number and last checkpoint time."""
        if self._db_conn is None:
            return None
        graph = await self._require_graph()
        async with self._db_conn.execute(
            "SELECT thread_id FROM checkpoints WHERE checkpoint_ns = '' AND thread_id GLOB ? "
            "GROUP BY thread_id ORDER BY max(checkpoint_id) DESC",
            (f"{key}:[0-9]*",),
        ) as cursor:
            suffixes = [row[0].removeprefix(f"{key}:") for row in await cursor.fetchall()]
        numbers = [int(s) for s in suffixes if s.isdecimal()]
        if not numbers:
            return None
        latest = numbers[0]
        snapshot = await graph.aget_state({"configurable": {"thread_id": f"{key}:{latest}"}})
        seen = datetime.fromisoformat(snapshot.created_at).timestamp() if snapshot.created_at else 0
        return latest, max(numbers), seen

    async def start_thread(self, thread_id: str) -> None:
        graph = await self._require_graph()
        await graph.aupdate_state(
            {"configurable": {"thread_id": thread_id}}, {"session_id": thread_id}, as_node=START
        )

    async def resume(
        self,
        session_id: str,
        approval_id: str,
        approved: bool,
        *,
        graph: CompiledStateGraph | None = None,
    ) -> AsyncGenerator[Event, None]:
        await self._require_graph()

        command: Command[Any] = Command(
            resume={
                "approval_id": approval_id,
                "approved": approved,
            }
        )

        async for event in self._guard_stream(command, session_id, graph=graph):
            yield event

    async def clear_pending_turn(
        self, session_id: str, *, graph: CompiledStateGraph | None = None
    ) -> None:
        graph = graph or await self._require_graph()
        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        snapshot = await graph.aget_state(config)
        if snapshot.interrupts:
            await graph.aupdate_state(config, None, as_node=END)

    async def pending_approval(self, session_id: str) -> ApprovalRequestEvent | None:
        """Return the approval event currently blocking a session, if any.

        Used by transports (Phase 3) to expose/validate approvals without
        re-running the graph.
        """
        graph = await self._require_graph()
        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        snapshot = await graph.aget_state(config)

        for item in snapshot.interrupts:
            return _approval_event(item)
        return None

    async def _guard_stream(
        self,
        graph_input: Any,
        session_id: str,
        graph: CompiledStateGraph | None = None,
    ) -> AsyncIterator[Event]:
        """Relay one run's events while making other runs in the session barge in.

        The newest message wins: starting a run cancels the one still in flight
        for the same session instead of letting two graph executions race on the
        same thread. The graph is driven by a dedicated task and its events are
        relayed through a queue, so an in-flight run can be cancelled from the
        outside. A cancelled run ends with a ``CancelledEvent`` so transports can
        discard its partial output.
        """
        await self._cancel_active(session_id)

        queue: asyncio.Queue[Event | None] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for event in self._stream_graph(graph_input, session_id, graph=graph):
                    queue.put_nowait(event)
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(produce())
        self._active[session_id] = task

        try:
            while True:
                item = await queue.get()
                if item is None:
                    if task.cancelled():
                        yield CancelledEvent(session_id=session_id)
                    elif (error := task.exception()) is not None:
                        raise error
                    break
                yield item
        finally:
            await _cancel_task(task)
            if self._active.get(session_id) is task:
                del self._active[session_id]

    async def _cancel_active(self, session_id: str) -> None:
        task = self._active.get(session_id)
        if task is None:
            return
        await _cancel_task(task)
        if self._active.get(session_id) is task:
            del self._active[session_id]

    async def _stream_graph(
        self,
        graph_input: Any,
        session_id: str,
        graph: CompiledStateGraph | None = None,
    ) -> AsyncIterator[Event]:
        if graph is None:
            graph = self._graph
        if graph is None:
            raise RuntimeError("service not initialized")

        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        done_seen = False
        started = time.perf_counter()
        metrics, metrics_token = start_run_metrics()
        stream = cast(
            "AsyncGenerator[Any, None]",
            graph.astream(
                graph_input,
                config=config,
                stream_mode="custom",
                durability=self.config.agent.checkpoint_durability,
            ),
        )

        try:
            async for chunk in stream:
                if not isinstance(chunk, dict):
                    continue

                event = chunk.get("event")
                if not isinstance(event, _EVENT_TYPES):
                    continue

                if isinstance(event, DoneEvent):
                    done_seen = True

                await self.bus.publish(f"session:{session_id}", event)
                yield event

            if done_seen:
                return

            snapshot = await graph.aget_state(config)

            if snapshot.interrupts:
                for item in snapshot.interrupts:
                    event = _approval_event(item)
                    await self.bus.publish(f"session:{session_id}", event)
                    yield event
                return

            if self.config.agent.latency_metrics:
                metrics_event = _metrics_event(
                    metrics,
                    snapshot.values,
                    total_ms=int((time.perf_counter() - started) * 1000),
                )
                await self.bus.publish(f"session:{session_id}", metrics_event)
                yield metrics_event

            final_text = _last_assistant_text(snapshot.values)
            done_event = DoneEvent(session_id=session_id, final_text=final_text)
            await self.bus.publish(f"session:{session_id}", done_event)
            yield done_event
        finally:
            with contextlib.suppress(Exception):
                await stream.aclose()
            reset_run_metrics(metrics_token)


async def _cancel_task(task: asyncio.Task[None]) -> None:
    if task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


def _to_messages(
    user_input: str | list[dict[str, Any]] | list[BaseMessage],
) -> list[AnyMessage]:
    if isinstance(user_input, str):
        return [HumanMessage(content=user_input)]
    if user_input and all(isinstance(item, BaseMessage) for item in user_input):
        return cast("list[AnyMessage]", user_input)
    return [HumanMessage(content=cast(Any, user_input))]


def _approval_event(item: Any) -> ApprovalRequestEvent:
    payload = item.value if isinstance(item.value, dict) else {}
    args = payload.get("args")
    return ApprovalRequestEvent(
        approval_id=str(payload.get("approval_id") or item.id),
        tool_call_id=str(payload.get("tool_call_id") or ""),
        name=str(payload.get("name") or ""),
        args=dict(args) if isinstance(args, dict) else {},
    )


def _metrics_event(metrics: RunMetrics, values: Any, *, total_ms: int) -> MetricsEvent:
    iterations = 0
    context_tokens = None
    if isinstance(values, dict):
        history = values.get("messages")
        if history and isinstance(history[-1], AIMessage) and history[-1].usage_metadata:
            context_tokens = history[-1].usage_metadata["total_tokens"]
        value = values.get("iterations")
        if isinstance(value, int):
            iterations = value
    return MetricsEvent(
        iterations=iterations or metrics.llm_calls,
        llm_calls=metrics.llm_calls,
        tool_calls=metrics.tool_calls,
        llm_duration_ms=int(metrics.llm_ms),
        tool_duration_ms=int(metrics.tool_ms),
        total_duration_ms=total_ms,
        prompt_tokens=metrics.prompt_tokens,
        completion_tokens=metrics.completion_tokens,
        context_tokens=context_tokens,
    )


def _last_assistant_text(values: Any) -> str | None:
    if not isinstance(values, dict):
        return None

    messages = values.get("messages")
    if not isinstance(messages, list):
        return None

    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str):
                return content
            return str(content)

    return None
