"""Replay historical bugs with RUN_CODING_BENCH=1 and grade source patches on fresh checkouts."""

from __future__ import annotations

import asyncio
import io
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from graph_agent.config import AppConfig, load_config
from graph_agent.core.service import AgentService
from graph_agent.events import DoneEvent, ErrorEvent, Event, MetricsEvent, ToolCallEvent
from graph_agent.tools.shell import BwrapRunner

ROOT = Path(__file__).resolve().parents[1]
HISTORY = Path(os.environ.get("GRAPH_AGENT_BENCH_HISTORY", ROOT)).resolve()
CASES = [
    (
        "ecdb522",
        "llm_backend",
        "test_acomplete_aggregates",
        "Non-streaming callers lose the provider's input and output token counts. "
        "Fix the backend and preserve text and tool calls.",
    ),
    (
        "ecdb522",
        "tool_policy",
        "test_retry_of_capped_batch_searches_only_the_omitted_query",
        "When a web search batch exceeds its configured cap, retrying it blocks even the "
        "queries that never reached the provider. Send only the omitted queries on retry. "
        "Duplicates, including single words, should not be sent twice.",
    ),
    (
        "53d61d1",
        "telegram_transport",
        "test_working_preview_is_silent_and_final_notifies",
        "Telegram users get a notification for the working preview but miss the final reply. "
        "Make previews silent, remove the preview on completion and send the final reply "
        "as a fresh notifying message. Preserve formatted output and its plain-text fallback.",
    ),
]
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_CODING_BENCH") != "1", reason="opt-in live coding benchmark"),
]


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-c", f"safe.directory={repo}", "-C", repo, *args])


def checkout(workspace: Path, revision: str, suite: str) -> None:
    workspace.mkdir()
    paths = [".gitignore", "src", "tests/conftest.py", f"tests/test_{suite}.py", "pyproject.toml"]
    with tarfile.open(fileobj=io.BytesIO(git(HISTORY, "archive", revision, *paths))) as archive:
        archive.extractall(workspace, filter="data")
    python = shlex.quote(sys.executable)
    check = workspace / "check"
    check.write_text(f'#!/bin/sh\nPYTHONPATH=src exec {python} -m pytest -q "$@"\n')
    check.chmod(0o755)
    git(workspace, "init", "-q")
    git(workspace, "add", ".")
    git(
        workspace,
        "-c",
        "user.name=Benchmark",
        "-c",
        "user.email=bench@localhost",
        "commit",
        "--no-gpg-sign",
        "-qm",
        f"Fixture {revision}",
    )


def install_acceptance_test(workspace: Path, suite: str) -> None:
    shutil.copyfile(ROOT / f"tests/test_{suite}.py", workspace / "tests/test_acceptance.py")


@pytest.mark.parametrize(
    ("revision", "suite", "acceptance", "issue"), CASES, ids=["usage", "search-batch", "telegram"]
)
async def test_fix_historical_bug(
    tmp_path: Path, revision: str, suite: str, acceptance: str, issue: str
) -> None:
    workspace = tmp_path / "work"
    checkout(workspace, revision, suite)
    deployment = load_config(os.getenv("GRAPH_AGENT_BENCH_CONFIG", str(ROOT / "config.yaml")))
    config = AppConfig(models=deployment.models, agent=load_config(ROOT / "config.yaml").agent)
    brain = config.models.brain
    brain.model = os.getenv("GRAPH_AGENT_BENCH_MODEL", brain.model)
    brain.max_tokens = int(os.getenv("GRAPH_AGENT_BENCH_MAX_TOKENS", str(brain.max_tokens)))
    brain.temperature = 0
    config.agent.persona_file = None
    config.agent.system_prompt = None
    config.agent.workspace = config.tools.filesystem.root = workspace
    config.agent.checkpointer_db = tmp_path / "session.sqlite"
    config.agent.max_iterations = int(os.getenv("GRAPH_AGENT_BENCH_MAX_ITERATIONS", "18"))
    config.agent.latency_metrics = True
    config.sandbox.timeout_seconds = 45
    config.sandbox.mask_paths = [
        *deployment.sandbox.mask_paths,
        HISTORY / ".git",
        ROOT / ".git",
        ROOT / "src",
        ROOT / "tests",
        ROOT / ".env",
        ROOT / "config.local.yaml",
        Path.home() / ".ssh",
        *map(Path, filter(None, os.getenv("GRAPH_AGENT_BENCH_MASK_PATHS", "").split(os.pathsep))),
    ]
    config.sandbox.mask_paths = list(
        dict.fromkeys(p for p in config.sandbox.mask_paths if p.exists())
    )
    service = AgentService(config)
    await service.setup()
    prompt = f"{issue} Work only in the current checkout. Use ./check to run its tests."
    started = time.monotonic()
    events: list[Event] = []
    timed_out = False
    try:
        async with asyncio.timeout(int(os.getenv("GRAPH_AGENT_BENCH_WALL_SECONDS", "360"))):
            async for event in service.run("coding", prompt, approval_mode="auto"):
                events.append(event)
    except TimeoutError:
        timed_out = True
    finally:
        await service.shutdown()
    elapsed = time.monotonic() - started
    metrics = next((e for e in events if isinstance(e, MetricsEvent)), None)
    calls = [e for e in events if isinstance(e, ToolCallEvent)]
    edits = sum(e.name == "filesystem" and e.args.get("action") == "edit_file" for e in calls)
    git(workspace, "add", "-N", "--", "src")
    patch = git(workspace, "diff", "--binary", "--no-ext-diff", "--", "src")
    (tmp_path / "agent.diff").write_bytes(patch)

    grade = tmp_path / "grade"
    checkout(grade, revision, suite)
    subprocess.run(
        ["git", "-C", str(grade), "apply", "--allow-empty", "-"], input=patch, check=True
    )
    install_acceptance_test(grade, suite)
    command = f"./check tests/test_acceptance.py::{acceptance}"
    verdict = await BwrapRunner(config.sandbox).run(command, timeout_seconds=60, workspace=grade)
    errors = [e.message for e in events if isinstance(e, ErrorEvent)]
    print(
        f"\n{brain.model} {suite} pass={verdict.exit_code == 0} "
        f"seconds={elapsed:.1f} timed_out={timed_out} llm={metrics.llm_calls if metrics else '?'} "
        f"tools={len(calls)} edits={edits} "
        f"diff={tmp_path / 'agent.diff'}",
        flush=True,
    )
    assert not timed_out, "turn exceeded its wall-clock budget"
    assert not errors, errors
    assert isinstance(events[-1], DoneEvent) and patch, "no completed source change"
    assert verdict.exit_code == 0, (verdict.stdout + verdict.stderr)[-2000:]
