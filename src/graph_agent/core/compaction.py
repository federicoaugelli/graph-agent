from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from graph_agent.core.messages import is_context_message, messages_for_model, repair_tool_call_pairs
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
    token_limit: int | None,
    keep: int,
) -> list[BaseMessage] | None:
    """Summarize the oldest messages once the context reaches ``token_limit``.

    Manual requests (None) always preserve the recent messages. Automatic
    compaction can also shorten a few oversized turns, keeping the current
    request intact. Never split a tool call from its results.
    """
    messages = repair_tool_call_pairs(messages)
    if token_limit is not None and (
        token_limit <= 0 or estimate_context_tokens(messages) < token_limit
    ):
        return None

    context = [m for m in messages if is_context_message(m)]
    messages = [m for m in messages if not is_context_message(m)]
    split = len(messages) - max(keep, 0)
    if split <= 0 and token_limit is not None:
        split = next(
            (i for i in reversed(range(len(messages))) if isinstance(messages[i], HumanMessage)),
            0,
        )
    while 0 < split < len(messages) and isinstance(messages[split], ToolMessage):
        split -= 1
    if split <= 0:
        return None

    old, recent = messages[:split], messages[split:]
    if (
        len(old) == 1
        and isinstance(old[0], SystemMessage)
        and old[0].text.startswith(SUMMARY_PREFIX)
    ):
        return None
    with measure_llm_call() as metrics:
        response = await backend.acomplete(
            [SystemMessage(content=SUMMARY_INSTRUCTIONS), *messages_for_model(old)]
        )
        if metrics is not None:
            metrics.record_usage(response)
    text = response.delta_text.strip()
    if not text:
        return None
    summary = SystemMessage(content=f"{SUMMARY_PREFIX}{text}")
    return [
        RemoveMessage(id=REMOVE_ALL_MESSAGES),
        summary,
        *context,
        *_invalidate_usage_anchors(recent),
    ]
