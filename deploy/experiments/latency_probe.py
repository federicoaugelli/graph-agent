"""Latency probe: run one task in-process and record per-LLM-call and per-tool timings.

Standalone experiment harness: it does not modify the agent or production data.
Run it on the deployment VM with the deployed venv, against a COPIED workspace
and a fresh checkpointer under --workdir:

    PYTHONPATH=/opt/graph-agent/src /opt/graph-agent/.venv/bin/python latency_probe.py \
        --config /opt/graph-agent/config.yaml --workdir /tmp/ga-exp --task-file task.txt

Outputs in --workdir: llm_calls.jsonl (one record per model call, with reasoning
tokens), tools.jsonl (one record per tool execution), events.jsonl, report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from graph_agent.config import AppConfig, ModelConfig, load_config
from graph_agent.core.service import AgentService
from graph_agent.events import (
    DoneEvent,
    ErrorEvent,
    MetricsEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from graph_agent.models.llm import OpenAICompatBackend


def _dump(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    handle.flush()


class RecordingModel(ChatOpenAI):
    """ChatOpenAI that tees one timing/usage record per call into a JSONL sink."""

    probe_label: str = "brain"
    probe_sink: str = ""

    async def astream(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessageChunk]:
        t0 = time.perf_counter()
        ttft: float | None = None
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None
        text_chars = 0
        reasoning_chars = 0
        tool_arg_chars = 0
        n_tool_calls = 0
        context_chars = 0
        n_messages = 0
        if isinstance(input, list):
            n_messages = len(input)
            context_chars = sum(len(str(getattr(m, "content", ""))) for m in input)
        error: str | None = None
        try:
            async for chunk in super().astream(input, config, stop=stop, **kwargs):
                if ttft is None and (
                    chunk.content or chunk.tool_call_chunks or chunk.additional_kwargs
                ):
                    ttft = time.perf_counter() - t0
                if chunk.usage_metadata:
                    usage = dict(chunk.usage_metadata)
                if chunk.response_metadata.get("finish_reason"):
                    finish_reason = chunk.response_metadata["finish_reason"]
                if isinstance(chunk.content, str):
                    text_chars += len(chunk.content)
                reasoning_chars += len(str(chunk.additional_kwargs.get("reasoning_content", "")))
                for tc in chunk.tool_call_chunks or []:
                    n_tool_calls += 1
                    tool_arg_chars += len(tc.get("args") or "")
                yield chunk
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            total = time.perf_counter() - t0
            details = (usage or {}).get("output_token_details") or {}
            record = {
                "label": self.probe_label,
                "t_start": round(t0, 3),
                "ttft_s": round(ttft, 3) if ttft is not None else None,
                "total_s": round(total, 3),
                "prompt_tokens": (usage or {}).get("input_tokens"),
                "completion_tokens": (usage or {}).get("output_tokens"),
                "reasoning_tokens": details.get("reasoning"),
                "cached_tokens": ((usage or {}).get("input_token_details") or {}).get("cache_read"),
                "finish_reason": finish_reason,
                "text_chars": text_chars,
                "reasoning_chars": reasoning_chars,
                "tool_arg_chars": tool_arg_chars,
                "tool_call_chunks": n_tool_calls,
                "n_messages": n_messages,
                "context_chars": context_chars,
                "error": error,
            }
            if self.probe_sink:
                with open(self.probe_sink, "a", encoding="utf-8") as handle:
                    _dump(handle, record)
            print(
                f"[llm:{self.probe_label}] {total:.1f}s ttft={ttft and round(ttft, 2)} "
                f"out={record['completion_tokens']} reason={record['reasoning_tokens']} "
                f"ctx_msgs={n_messages} finish={finish_reason}",
                flush=True,
            )


def make_backend(
    cfg: ModelConfig, label: str, sink: Path, *, no_thinking: bool = False
) -> OpenAICompatBackend:
    api_key = os.environ.get(cfg.api_key_env, "unused") if cfg.api_key_env else "unused"
    model = RecordingModel(
        model=cfg.model,
        base_url=cfg.api_base,
        api_key=SecretStr(api_key),
        temperature=cfg.temperature,
        max_completion_tokens=cfg.max_tokens,
        stream_usage=True,
        extra_body={"enable_thinking": False} if no_thinking else None,
        probe_label=label,
        probe_sink=str(sink),
    )
    return OpenAICompatBackend(cfg, model=model)


def isolated_config(base: AppConfig, workdir: Path) -> AppConfig:
    cfg = base.model_copy(deep=True)
    workspace = workdir / "workspace"
    cfg.agent.workspace = workspace
    cfg.agent.checkpointer_db = workdir / "checkpoints.sqlite"
    cfg.agent.session_ttl_minutes = None
    cfg.agent.latency_metrics = True
    cfg.tools.filesystem.root = workspace
    cfg.sandbox.writable_binds = {}
    cfg.sandbox.mask_paths = [Path("/etc/graph-agent"), Path("/opt/graph-agent/data")]
    return cfg


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round(p * (len(ordered) - 1)))
    return ordered[idx]


async def run_probe(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    llm_sink = workdir / "llm_calls.jsonl"
    tool_sink = workdir / "tools.jsonl"
    event_sink = workdir / "events.jsonl"
    task = Path(args.task_file).read_text(encoding="utf-8")

    cfg = isolated_config(load_config(args.config), workdir)
    brain = make_backend(cfg.models.brain, "brain", llm_sink, no_thinking=args.no_thinking)
    profiles = {
        name: make_backend(
            cfg.models.brain.model_copy(
                update={
                    "model": profile.model,
                    "max_tokens": profile.max_tokens or cfg.models.brain.max_tokens,
                }
            ),
            f"sub:{name}",
            llm_sink,
            no_thinking=args.no_thinking,
        )
        for name, profile in cfg.subagents.profiles.items()
    }
    service = AgentService(cfg)
    await service.setup(backend=brain, profile_backends=profiles)

    pending: dict[str, tuple[float, str]] = {}
    metrics: MetricsEvent | None = None
    final_text: str | None = None
    token_chars = 0
    started = time.perf_counter()
    print(
        f"[probe] task chars={len(task)} model={cfg.models.brain.model} "
        f"max_iterations={cfg.agent.max_iterations}",
        flush=True,
    )
    with (
        open(event_sink, "w", encoding="utf-8") as events,
        open(tool_sink, "w", encoding="utf-8") as tools,
    ):
        try:
            async with asyncio.timeout(args.timeout):
                async for event in service.run(args.session_id, task, approval_mode="auto"):
                    ts = time.perf_counter() - started
                    if isinstance(event, ToolCallEvent):
                        pending[event.tool_call_id] = (ts, event.name)
                        _dump(
                            events,
                            {
                                "t": round(ts, 3),
                                "kind": "tool_call",
                                "name": event.name,
                                "args": str(event.args)[:300],
                            },
                        )
                        print(f"[tool] {event.name} {str(event.args)[:140]}", flush=True)
                    elif isinstance(event, ToolResultEvent):
                        start, name = pending.pop(event.tool_call_id, (ts, event.name))
                        record = {
                            "t_start": round(start, 3),
                            "duration_s": round(ts - start, 3),
                            "name": name,
                            "is_error": event.is_error,
                            "result_chars": len(str(event.result)),
                        }
                        _dump(tools, record)
                        _dump(events, {"t": round(ts, 3), "kind": "tool_result", **record})
                        print(
                            f"[tool] {name} done {ts - start:.1f}s "
                            f"err={event.is_error} chars={record['result_chars']}",
                            flush=True,
                        )
                    elif isinstance(event, ErrorEvent):
                        _dump(
                            events, {"t": round(ts, 3), "kind": "error", "message": event.message}
                        )
                        print(f"[error] {event.message}", flush=True)
                    elif isinstance(event, MetricsEvent):
                        metrics = event
                        _dump(
                            events,
                            {
                                "t": round(ts, 3),
                                "kind": "metrics",
                                "iterations": event.iterations,
                                "llm_calls": event.llm_calls,
                                "tool_calls": event.tool_calls,
                                "llm_ms": event.llm_duration_ms,
                                "tool_ms": event.tool_duration_ms,
                                "prompt_tokens": event.prompt_tokens,
                                "completion_tokens": event.completion_tokens,
                            },
                        )
                    elif isinstance(event, DoneEvent):
                        final_text = event.final_text
                        _dump(events, {"t": round(ts, 3), "kind": "done"})
                    else:
                        token_chars += len(getattr(event, "delta", ""))
        except TimeoutError:
            print(f"[probe] TIMEOUT after {args.timeout}s", flush=True)
        finally:
            await service.shutdown()

    wall = time.perf_counter() - started
    calls = [json.loads(line) for line in llm_sink.read_text().splitlines()]
    tool_records = [json.loads(line) for line in tool_sink.read_text().splitlines()]
    llm_total = sum(c["total_s"] for c in calls)
    tool_total = sum(t["duration_s"] for t in tool_records)
    durations = [c["total_s"] for c in calls]
    reasoning = [c["reasoning_tokens"] or 0 for c in calls]
    completion = [c["completion_tokens"] or 0 for c in calls]
    report = {
        "wall_s": round(wall, 1),
        "llm_calls": len(calls),
        "tool_calls": len(tool_records),
        "llm_total_s": round(llm_total, 1),
        "tool_total_s": round(tool_total, 1),
        "framework_gap_s": round(wall - llm_total - tool_total, 1),
        "llm_duration_p50": round(percentile(durations, 0.5), 2),
        "llm_duration_p90": round(percentile(durations, 0.9), 2),
        "llm_duration_max": round(max(durations, default=0), 2),
        "reasoning_tokens_total": sum(reasoning),
        "reasoning_tokens_p50": percentile(reasoning, 0.5),
        "completion_tokens_total": sum(completion),
        "prompt_tokens_first": calls[0]["prompt_tokens"] if calls else None,
        "prompt_tokens_last": calls[-1]["prompt_tokens"] if calls else None,
        "cached_tokens_total": sum(c["cached_tokens"] or 0 for c in calls),
        "tool_errors": sum(1 for t in tool_records if t["is_error"]),
        "metrics_event": dataclasses.asdict(metrics) if metrics else None,
        "final_text_chars": len(final_text or ""),
        "streamed_token_chars": token_chars,
    }
    (workdir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    if final_text:
        (workdir / "final_text.md").write_text(final_text, encoding="utf-8")
    print("[probe] REPORT " + json.dumps(report, indent=2, default=str), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="/opt/graph-agent/config.yaml")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--session-id", default="exp:sourcing")
    parser.add_argument("--timeout", type=int, default=4200)
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="send extra_body enable_thinking=false on every call",
    )
    args = parser.parse_args()
    asyncio.run(run_probe(args))


if __name__ == "__main__":
    main()
