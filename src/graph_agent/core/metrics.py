from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field

from graph_agent.models.llm import StreamChunk
from graph_agent.tools.policy import RunState

_current: ContextVar[RunMetrics | None] = ContextVar("graph_agent_run_metrics", default=None)


@dataclass
class RunMetrics:
    """Per-run latency counters, collected via contextvar during a graph run.

    Nodes and the tool wrapper mutate the instance returned by
    ``start_run_metrics``; ``AgentService`` reads it after the stream to build a
    ``MetricsEvent``. Kept out of ``AgentState`` so nothing non-serializable
    reaches the checkpointer.
    """

    llm_calls: int = 0
    tool_calls: int = 0
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    signatures: dict[tuple[str, str], int] = field(default_factory=dict)
    budget_notice_sent: bool = False
    policy_state: RunState = field(default_factory=RunState)

    def record_usage(self, chunk: StreamChunk) -> None:
        if chunk.prompt_tokens is not None:
            self.prompt_tokens = (self.prompt_tokens or 0) + chunk.prompt_tokens
        if chunk.completion_tokens is not None:
            self.completion_tokens = (self.completion_tokens or 0) + chunk.completion_tokens


def start_run_metrics() -> tuple[RunMetrics, Token[RunMetrics | None]]:
    metrics = RunMetrics()
    return metrics, _current.set(metrics)


def reset_run_metrics(token: Token[RunMetrics | None]) -> None:
    _current.reset(token)


def current_metrics() -> RunMetrics | None:
    return _current.get()


@contextmanager
def measure_llm_call() -> Iterator[RunMetrics | None]:
    metrics = current_metrics()
    started = time.perf_counter()
    try:
        yield metrics
    finally:
        if metrics is not None:
            metrics.llm_calls += 1
            metrics.llm_ms += (time.perf_counter() - started) * 1000
