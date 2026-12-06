from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from graph_agent.config import SubagentProfile
from graph_agent.events import ApprovalRequestEvent, DoneEvent, ErrorEvent, Event
from graph_agent.tools.base import ToolContext, ToolSpec

if TYPE_CHECKING:
    from graph_agent.core.state import ApprovalMode


class SubagentRunner(Protocol):
    """The slice of AgentService the delegate tool needs (avoids a circular import)."""

    def run_subagent(
        self,
        profile_name: str,
        task: str,
        *,
        session_id: str,
        approval_mode: ApprovalMode | None = None,
    ) -> AsyncGenerator[Event, None]: ...

    async def get_approval_mode(self, session_id: str) -> ApprovalMode | None: ...

    async def delete_thread(self, thread_id: str) -> None: ...


class DelegateTool:
    """Run a scoped worker subagent on its own thread and return its summary."""

    def __init__(self, runner: SubagentRunner, profiles: dict[str, SubagentProfile]) -> None:
        self._runner = runner
        self._profiles = profiles

    @property
    def spec(self) -> ToolSpec:
        catalog = "\n".join(
            f"- {name}: {profile.description}" for name, profile in self._profiles.items()
        )
        return ToolSpec(
            name="delegate",
            description=(
                "Delegate a clearly separable subtask to a specialized worker and get back "
                "its final summary. Delegation keeps your context small: the worker spends "
                "its own iterations exploring and returns only conclusions. Issue several "
                "independent delegate calls in the SAME turn to run workers in parallel. "
                "The worker sees only the task text you write: make it self-contained "
                "(paths, constraints, what 'done' means). Prefer execute_code for mechanical "
                "multi-step work (sweeps, pagination, batch probes); prefer delegate for "
                "open-ended investigation that needs judgment. Available profiles:\n" + catalog
            ),
            parameters={
                "type": "object",
                "properties": {
                    "profile": {"type": "string", "enum": list(self._profiles)},
                    "task": {
                        "type": "string",
                        "description": "Full, self-contained task description for the worker.",
                    },
                },
                "required": ["profile", "task"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        profile_name = str(args.get("profile", ""))
        task = str(args.get("task", ""))
        profile = self._profiles.get(profile_name)
        if profile is None:
            raise ValueError(f"unknown subagent profile: {profile_name}")
        if not task.strip():
            raise ValueError("task must not be empty")

        child_id = f"{ctx.session_id}:sub:{uuid4().hex[:8]}"
        approval_mode = await self._runner.get_approval_mode(ctx.session_id)
        summary: str | None = None
        failure: str | None = None
        try:
            async with asyncio.timeout(profile.timeout_seconds):
                stream = self._runner.run_subagent(
                    profile_name, task, session_id=child_id, approval_mode=approval_mode
                )
                async with contextlib.aclosing(stream):
                    async for event in stream:
                        if isinstance(event, ApprovalRequestEvent):
                            raise ValueError(
                                f"subagent '{profile_name}' needs approval for '{event.name}'; "
                                "handle this task directly instead"
                            )
                        if isinstance(event, ErrorEvent):
                            failure = event.message
                            break
                        if isinstance(event, DoneEvent):
                            summary = event.final_text
        except TimeoutError:
            raise TimeoutError(
                f"subagent '{profile_name}' timed out after {profile.timeout_seconds}s"
            ) from None
        finally:
            await self._runner.delete_thread(child_id)

        if failure is not None:
            raise ValueError(f"subagent '{profile_name}' failed: {failure}")
        if summary is None or not summary.strip():
            raise ValueError(f"subagent '{profile_name}' returned no summary")
        return summary
