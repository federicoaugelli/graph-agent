from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt

from graph_agent.config import AppConfig
from graph_agent.core.compaction import compact
from graph_agent.core.messages import INTERRUPTED_TOOL_RESULT, messages_for_model
from graph_agent.core.metrics import current_metrics, measure_llm_call
from graph_agent.core.state import AgentState, resolve_approval_mode
from graph_agent.events import (
    CompactionEvent,
    ErrorEvent,
    FileEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from graph_agent.models.llm import LLMBackend
from graph_agent.tools.base import ToolContext, ToolRegistry
from graph_agent.tools.output import SPILL_DIRNAME, clip_text
from graph_agent.tools.policy import (
    SearchBudgetPolicy,
    SearchDedupPolicy,
    ToolCallInfo,
    ToolPolicyRegistry,
)

WRAP_UP_INSTRUCTION = (
    "[system] The iteration budget for this run is exhausted and tools are disabled. "
    "Respond with text only: state that the iteration limit was reached, summarize what "
    "was accomplished (concrete results and file paths), list what remains unfinished, "
    "and recommend the next step. Do not ask questions or promise future actions."
)


def build_agent_graph(
    backend: LLMBackend,
    registry: ToolRegistry,
    config: AppConfig,
    max_iterations: int | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    resolved_max_iterations = (
        max_iterations if max_iterations is not None else config.agent.max_iterations
    )
    resolved_token_limit = config.agent.context_token_limit
    resolved_keep = config.agent.compaction_keep_messages
    output_limit = config.agent.max_tool_output_chars
    repeat_limit = config.agent.repeat_tool_call_limit
    notice_ratio = config.agent.budget_notice_ratio
    workspace = Path(config.agent.workspace)

    policies = ToolPolicyRegistry()
    search = config.tools.web_search
    if search.dedupe_similarity > 0:
        policies.register(
            SearchDedupPolicy(
                search.dedupe_similarity, max_queries_per_call=search.max_queries_per_call
            )
        )
    if search.max_calls_per_run > 0:
        policies.register(SearchBudgetPolicy(search.max_calls_per_run))

    async def compact_node(state: AgentState) -> dict[str, object]:
        replacement = await compact(
            backend,
            list(state["messages"]),
            token_limit=resolved_token_limit,
            keep=resolved_keep,
        )
        if replacement is None:
            return {}
        get_stream_writer()({"event": CompactionEvent()})
        return {"messages": replacement}

    async def agent_node(state: AgentState) -> dict[str, object]:
        writer = get_stream_writer()
        text_parts: list[str] = []
        tool_calls: list[Any] = []
        finish_reason: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        messages = messages_for_model(list(state["messages"]))

        system_prompt = state.get("system_prompt")
        if system_prompt:
            messages = [SystemMessage(content=system_prompt), *messages]

        try:
            tools = registry.to_openai_schema()
            with measure_llm_call() as metrics:
                async for chunk in backend.astream(messages, tools=tools):
                    if chunk.delta_text:
                        text_parts.append(chunk.delta_text)
                        writer({"event": TokenEvent(delta=chunk.delta_text)})

                    if chunk.tool_calls:
                        tool_calls = list(chunk.tool_calls)
                    if chunk.finish_reason:
                        finish_reason = chunk.finish_reason
                    if chunk.prompt_tokens is not None:
                        prompt_tokens = chunk.prompt_tokens
                    if chunk.completion_tokens is not None:
                        completion_tokens = chunk.completion_tokens

                    if metrics is not None:
                        metrics.record_usage(chunk)

            text = "".join(text_parts)
            if not tool_calls and not text.strip():
                raise ValueError(
                    f"Model returned no text or tool calls (finish_reason={finish_reason!r})."
                )
        except Exception as exc:
            writer({"event": ErrorEvent(message=str(exc), code="llm_error")})
            return {
                "messages": [AIMessage(content=f"LLM error: {exc}")],
                "iterations": state["iterations"] + 1,
            }

        usage_metadata = None
        if prompt_tokens is not None:
            output_tokens = completion_tokens or 0
            usage_metadata = {
                "input_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "total_tokens": prompt_tokens + output_tokens,
            }
        ai_message = AIMessage(
            content=text,
            tool_calls=[
                {
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "args": tool_call.args,
                    "type": "tool_call",
                }
                for tool_call in tool_calls
            ],
            usage_metadata=usage_metadata,
        )

        return {
            "messages": [ai_message],
            "iterations": state["iterations"] + 1,
        }

    async def execute_tool_call(
        request: ToolCallRequest,
        execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Run one tool call, emitting events and enforcing approval/loop guards.

        Executes the registry tool directly (``execute`` is unused: ``ToolNode``
        only provides the parallel scheduling), so file events and error results
        keep the same contract as the hand-written tools node.
        """
        writer = get_stream_writer()
        metrics = current_metrics()

        tool_call = request.tool_call
        call_id = str(tool_call["id"])
        name = str(tool_call["name"])
        args = dict(tool_call.get("args") or {})
        state = request.state if isinstance(request.state, dict) else {}
        manual_mode = resolve_approval_mode(state) == "manual"

        try:
            tool = registry.get(name)
        except KeyError:
            writer({"event": ToolCallEvent(tool_call_id=call_id, name=name, args=args)})
            result = f"unknown tool: {name}"
            writer(
                {
                    "event": ToolResultEvent(
                        tool_call_id=call_id, name=name, result=result, is_error=True
                    )
                }
            )
            return ToolMessage(content=result, tool_call_id=call_id)

        run_state = metrics.policy_state if metrics is not None else None
        if run_state is not None:
            decision = await policies.apply(ToolCallInfo(name=name, args=args), run_state)
            args = decision.args
            if decision.result is not None:
                writer({"event": ToolCallEvent(tool_call_id=call_id, name=name, args=args)})
                writer(
                    {
                        "event": ToolResultEvent(
                            tool_call_id=call_id,
                            name=name,
                            result=decision.result,
                            is_error=decision.is_error,
                        )
                    }
                )
                return ToolMessage(
                    content=_tool_message_content(decision.result, output_limit, workspace),
                    tool_call_id=call_id,
                )

        if tool.spec.requires_approval and manual_mode:
            approval_payload = {
                "approval_id": call_id,
                "tool_call_id": call_id,
                "name": name,
                "args": args,
            }
            decision = interrupt(approval_payload)
            approved = (
                bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
            )
            if not approved:
                result = "user denied tool execution"
                writer(
                    {
                        "event": ToolResultEvent(
                            tool_call_id=call_id, name=name, result=result, is_error=True
                        )
                    }
                )
                return ToolMessage(content=result, tool_call_id=call_id)

        if repeat_limit > 0 and metrics is not None:
            signature = (name, json.dumps(args, sort_keys=True, default=str))
            count = metrics.signatures.get(signature, 0) + 1
            metrics.signatures[signature] = count
            if count > repeat_limit:
                result = (
                    f"repeated tool call: {name} was already called {count - 1} times with "
                    "identical arguments. Do not repeat it; change approach or answer now."
                )
                writer(
                    {
                        "event": ToolResultEvent(
                            tool_call_id=call_id, name=name, result=result, is_error=True
                        )
                    }
                )
                return ToolMessage(content=result, tool_call_id=call_id)

        writer({"event": ToolCallEvent(tool_call_id=call_id, name=name, args=args)})
        if metrics is not None:
            metrics.tool_calls += 1

        started = time.perf_counter()
        is_error = False
        try:
            result = await tool.execute(
                args,
                ToolContext(
                    session_id=str(state.get("session_id", "")),
                    workspace=workspace,
                    config=config,
                    state=run_state,
                    approval_mode=resolve_approval_mode(state),
                ),
            )
        except Exception as exc:
            result = str(exc)
            is_error = True
        finally:
            if metrics is not None:
                metrics.tool_ms += (time.perf_counter() - started) * 1000.0

        if isinstance(result, FileEvent):
            writer({"event": result})
            return ToolMessage(content=f"file sent: {result.path}", tool_call_id=call_id)

        writer(
            {
                "event": ToolResultEvent(
                    tool_call_id=call_id,
                    name=name,
                    result=result,
                    is_error=is_error,
                )
            }
        )
        images: list[dict[str, Any]] = []
        if isinstance(result, list):
            images = [
                part
                for part in result
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            if images:
                result = (
                    "\n".join(
                        str(part.get("text", ""))
                        for part in result
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                    or "The tool returned an image."
                )
        content = _tool_message_content(result, output_limit, workspace)
        used = int(state.get("iterations", 0))
        if (
            notice_ratio > 0
            and metrics is not None
            and not metrics.budget_notice_sent
            and used >= notice_ratio * resolved_max_iterations
        ):
            metrics.budget_notice_sent = True
            content += (
                f"\n\n[iteration budget: {used}/{resolved_max_iterations} used. Checkpoint "
                "durable progress to workspace files now, then continue toward the deliverable.]"
            )
        artifact = {"images": images} if images else None
        return ToolMessage(content=content, tool_call_id=call_id, artifact=artifact)

    async def limit_node(state: AgentState) -> dict[str, object]:
        """Land gracefully at the iteration cap: one toolless wrap-up call.

        The model summarizes done/remaining/next instead of the run ending with
        nothing; a canned notice is the fallback if the wrap-up call fails.
        """
        writer = get_stream_writer()
        outputs: list[BaseMessage] = []
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            for tool_call in last_message.tool_calls:
                outputs.append(
                    ToolMessage(
                        content=INTERRUPTED_TOOL_RESULT,
                        tool_call_id=str(tool_call["id"]),
                    )
                )

        history = messages_for_model([*state["messages"], *outputs])
        system_prompt = state.get("system_prompt")
        if system_prompt:
            history = [SystemMessage(content=system_prompt), *history]
        instruction = HumanMessage(content=WRAP_UP_INSTRUCTION)
        summary = ""
        try:
            with measure_llm_call() as metrics:
                response = await backend.acomplete([*history, instruction])
                if metrics is not None:
                    metrics.record_usage(response)
            summary = response.delta_text.strip()
        except Exception:
            summary = ""
        if not summary:
            summary = (
                f"I stopped after reaching the maximum of {resolved_max_iterations} iterations "
                "without producing a final answer: the last requested tool calls were not "
                "executed. Refine the request, or raise agent.max_iterations."
            )
        writer({"event": TokenEvent(delta=summary)})
        outputs.append(instruction)
        outputs.append(AIMessage(content=summary))
        return {"messages": outputs}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]

        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            if state["iterations"] >= resolved_max_iterations:
                return "limit"
            return "tools"

        return "end"

    tools_node = ToolNode([], awrap_tool_call=execute_tool_call, name="tools")

    builder = StateGraph(AgentState)
    builder.add_node("compact", compact_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("limit", limit_node)
    builder.add_edge(START, "compact")
    builder.add_edge("compact", "agent")
    builder.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "limit": "limit", "end": END},
    )
    builder.add_edge("tools", "compact")
    builder.add_edge("limit", END)

    return builder.compile(checkpointer=checkpointer)


def _tool_message_content(result: Any, max_chars: int, workspace: Path) -> str:
    content = (
        result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    )
    return clip_text(content, max_chars, spill_dir=workspace / SPILL_DIRNAME, label="tool")
