from __future__ import annotations

import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.messages.ai import add_ai_message_chunks
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from graph_agent.config import ModelConfig


@dataclass(slots=True)
class ToolCallRequest:
    id: str
    name: str
    args: dict[str, Any]


@dataclass(slots=True)
class StreamChunk:
    delta_text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMBackend(Protocol):
    async def acomplete(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> StreamChunk: ...

    def astream(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]: ...


def _default_model(config: ModelConfig) -> ChatOpenAI:
    api_key = os.environ.get(config.api_key_env, "unused") if config.api_key_env else "unused"
    return ChatOpenAI(
        model=config.model,
        base_url=config.api_base,
        api_key=SecretStr(api_key),
        temperature=config.temperature,
        max_completion_tokens=config.max_tokens,
        timeout=config.timeout_seconds,
        stream_chunk_timeout=config.timeout_seconds,
        max_retries=config.max_retries,
        stream_usage=True,
    )


class OpenAICompatBackend:
    """Backend for any OpenAI-compatible endpoint (the LiteLLM proxy, vLLM, ...).

    Delegates request building, message conversion and streaming tool-call
    assembly to ``ChatOpenAI``; this class only adapts the result to
    ``StreamChunk`` so the graph stays provider-agnostic.
    """

    def __init__(self, config: ModelConfig, model: ChatOpenAI | None = None) -> None:
        self.config = config
        self.model = model or _default_model(config)

    async def acomplete(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> StreamChunk:
        merged = StreamChunk()
        text_parts: list[str] = []
        async for chunk in self.astream(messages, tools=tools):
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)
            merged.tool_calls.extend(chunk.tool_calls)
            if chunk.finish_reason is not None:
                merged.finish_reason = chunk.finish_reason
            if chunk.prompt_tokens is not None:
                merged.prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens is not None:
                merged.completion_tokens = chunk.completion_tokens
        merged.delta_text = "".join(text_parts)
        return merged

    async def astream(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        runnable = self.model.bind_tools(tools) if tools else self.model
        stream = cast(AsyncIterator[AIMessageChunk], runnable.astream(messages))

        final_chunks: list[AIMessageChunk] = []
        async for chunk in stream:
            if (
                chunk.tool_call_chunks
                or chunk.usage_metadata is not None
                or chunk.response_metadata.get("finish_reason") is not None
            ):
                final_chunks.append(chunk)
            if text := chunk.text:
                yield StreamChunk(delta_text=text)

        if not final_chunks:
            return

        assembled = final_chunks[0]
        if len(final_chunks) > 1:
            assembled = add_ai_message_chunks(assembled, *final_chunks[1:])
        finish_reason = assembled.response_metadata.get("finish_reason")
        tool_calls = assembled.tool_calls
        usage = assembled.usage_metadata
        prompt_tokens = int(usage["input_tokens"]) if usage else None
        completion_tokens = int(usage["output_tokens"]) if usage else None
        if finish_reason is not None or tool_calls or usage:
            yield StreamChunk(
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tool_calls=[
                    ToolCallRequest(
                        id=str(tool_call["id"] or ""),
                        name=str(tool_call["name"]),
                        args=dict(tool_call["args"]),
                    )
                    for tool_call in tool_calls
                ],
            )
