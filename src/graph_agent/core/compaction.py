from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from graph_agent.core.messages import repair_tool_call_pairs
from graph_agent.core.metrics import measure_llm_call
from graph_agent.models.llm import LLMBackend

SUMMARY_INSTRUCTIONS = (
    "Summarize the conversation so far for your own future reference. Preserve "
    "durable facts, user preferences, decisions, open tasks and any detail needed "
    "to continue. Be concise. Reply with the summary only."
)

SUMMARY_PREFIX = "[Conversation summary]\n"


def estimate_context_tokens(messages: list[BaseMessage]) -> int:
    """Estimate the prompt size, anchored on the last provider-reported usage.

    The API's ``input_tokens`` is ground truth for everything up to that call;
    only messages appended afterwards are estimated. Counting the whole history
    approximately overestimates JSON-heavy contexts several-fold and triggers
    compaction far too early.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, AIMessage) or message.usage_metadata is None:
            continue
        input_tokens = message.usage_metadata.get("input_tokens", 0)
        if input_tokens <= 0:
            continue
        anchor = input_tokens + message.usage_metadata.get("output_tokens", 0)
        tail = messages[index + 1 :]
        return anchor + (count_tokens_approximately(tail) if tail else 0)
    return count_tokens_approximately(messages)


def _invalidate_usage_anchors(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drop usage metadata from messages kept across a compaction.

    Their reported ``input_tokens`` refer to the pre-compaction prompt, so they
    would overestimate the new, much smaller history until the next real call.
    """
    return [
        message.model_copy(update={"usage_metadata": None})
        if isinstance(message, AIMessage) and message.usage_metadata is not None
        else message
        for message in messages
    ]


async def compact(
    backend: LLMBackend,
    messages: list[BaseMessage],
    *,
    token_limit: int,
    keep: int,
) -> list[BaseMessage] | None:
    """Summarize the oldest messages once the context exceeds ``token_limit``.

    Older messages are replaced by a single summary (produced by the same model)
    while the last ``keep`` messages are kept verbatim. The split never lands on a
    ``ToolMessage`` so tool calls stay paired with their results. Returns None when
    there is nothing to compact.
    """
    messages = repair_tool_call_pairs(messages)
    if token_limit <= 0 or estimate_context_tokens(messages) <= token_limit:
        return None

    split = len(messages) - max(keep, 0)
    while 0 < split < len(messages) and isinstance(messages[split], ToolMessage):
        split -= 1
    if split <= 0:
        return None

    old, recent = messages[:split], messages[split:]
    with measure_llm_call() as metrics:
        response = await backend.acomplete([SystemMessage(content=SUMMARY_INSTRUCTIONS), *old])
        if metrics is not None:
            metrics.record_usage(response)
    text = response.delta_text.strip()
    if not text:
        return None
    summary = SystemMessage(content=f"{SUMMARY_PREFIX}{text}")
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES), summary, *_invalidate_usage_anchors(recent)]
