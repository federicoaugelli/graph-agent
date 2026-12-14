from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from graph_agent.config import SandboxConfig
from graph_agent.tools.base import ToolContext, ToolSpec
from graph_agent.tools.output import clip_text
from graph_agent.tools.process import ManagedProcess, ProcessRegistry


@dataclass(slots=True)
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int | None
    process_id: str | None = None


class SandboxRunner(Protocol):
    async def run(
        self,
        command: str,
        *,
        timeout_seconds: int,
        workspace: Path,
        session_id: str = "",
    ) -> ExecResult: ...


class BwrapRunner:
    """Run commands jailed by bubblewrap: no daemon, no images, user namespaces."""

    def __init__(
        self,
        config: SandboxConfig,
        registry: ProcessRegistry | None = None,
        *,
        program_dir: Path | None = None,
    ) -> None:
        self.config = config
        self._registry = registry
        self._program_dir = program_dir

    def _build_argv(self, command: str, workspace: Path) -> list[str]:
        workspace = workspace.resolve()
        ws = str(workspace)
        argv = ["bwrap", "--unshare-all"]
        if self.config.network:
            argv += ["--share-net"]
        if self.config.workspace_only:
            if self.config.writable_binds or workspace == Path("/"):
                raise ValueError("Workspace-only sandbox requires a dedicated workspace")
            paths = [
                "/usr/bin",
                "/usr/lib",
                "/usr/lib64",
                "/bin",
                "/lib",
                "/lib64",
                "/etc/ld.so.cache",
                "/etc/ssl/certs",
                "/usr/share/zoneinfo",
            ]
            if self.config.network:
                paths.extend(["/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf"])
            for system_path in paths:
                argv += ["--ro-bind-try", system_path, system_path]
        else:
            argv += ["--ro-bind", "/", "/"]
        if self._program_dir:
            argv += ["--ro-bind", str(self._program_dir), "/program"]
        argv += [
            "--unshare-user",
            "--disable-userns",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "HOME",
            "/tmp" if self._program_dir else ws,
            "--setenv",
            "PATH",
            "/usr/bin:/bin"
            if self._program_dir
            else f"{ws}/.local/bin:/usr/local/bin:/usr/bin:/bin",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            ws,
            ws,
        ]
        for guest, host in self.config.writable_binds.items():
            source = Path(host).resolve()
            source.mkdir(parents=True, exist_ok=True)
            argv += ["--bind", str(source), str(guest)]
        masks = self.config.mask_paths
        if self.config.workspace_only and (workspace / ".graph-agent").exists():
            masks = [*masks, workspace / ".graph-agent"]
        for path in masks:
            resolved = Path(path).resolve()
            if self.config.workspace_only and not resolved.is_relative_to(workspace):
                continue
            if resolved.is_dir():
                argv += ["--tmpfs", str(resolved)]
            else:
                argv += ["--bind", "/dev/null", str(resolved)]
        argv += [
            "--chdir",
            ws,
            "--",
            "/bin/sh",
            "-c",
            command,
        ]
        return argv

    async def spawn(self, command: str, *, workspace: Path, session_id: str = "") -> ManagedProcess:
        proc = await asyncio.create_subprocess_exec(
            *self._build_argv(command, workspace),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        return ManagedProcess(proc, command, session_id, self.config.process_buffer_bytes)

    async def run(
        self,
        command: str,
        *,
        timeout_seconds: int,
        workspace: Path,
        session_id: str = "",
    ) -> ExecResult:
        handle = await self.spawn(command, workspace=workspace, session_id=session_id)
        if await handle.wait(timeout_seconds):
            return ExecResult(
                stdout=handle.stdout.text(),
                stderr=handle.stderr.text(),
                exit_code=handle.exit_code or 0,
            )

        if self._registry is None:
            handle.kill()
            await handle.wait()
            return ExecResult(
                stdout=handle.stdout.text(),
                stderr=f"command timed out after {timeout_seconds}s\n{handle.stderr.text()}",
                exit_code=-1,
            )

        process_id = self._registry.register(handle)
        return ExecResult(
            stdout=handle.stdout.text(),
            stderr=(
                f"command still running after {timeout_seconds}s: promoted to background "
                f"process '{process_id}'. Use the process tool (poll/log/wait/kill) to "
                f"follow it; do not relaunch the same command.\n{handle.stderr.text()}"
            ),
            exit_code=None,
            process_id=process_id,
        )


class ShellTool:
    """Execute shell commands jailed by bubblewrap."""

    def __init__(
        self,
        config: SandboxConfig,
        runner: SandboxRunner | None = None,
        registry: ProcessRegistry | None = None,
    ) -> None:
        self.config = config
        self._runner = runner
        self._registry = registry
        self._denied: list[re.Pattern[str]] = []
        for pattern in config.deny_patterns:
            try:
                self._denied.append(re.compile(pattern, re.IGNORECASE))
            except re.error as exc:
                raise ValueError(f"shell: invalid deny_patterns regex {pattern!r}: {exc}") from exc

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="shell",
            description=(
                "Execute a shell command inside the bubblewrap sandbox. A command still "
                "running at the timeout is promoted to a background process (process_id "
                "in the result) instead of being killed; follow it with the process tool."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_seconds": {"type": "integer"},
                },
                "required": ["command"],
            },
            requires_approval=self.config.approval_required,
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("shell: command must not be empty")

        for rx in self._denied:
            if rx.search(command):
                raise ValueError(
                    f"shell: command denied by sandbox policy (pattern: {rx.pattern!r})"
                )

        requested = args.get("timeout_seconds")
        timeout = (
            self.config.timeout_seconds
            if requested is None
            else max(1, min(int(requested), self.config.timeout_seconds))
        )

        if self._runner is None:
            self._runner = BwrapRunner(self.config, registry=self._registry)
        result = await self._runner.run(
            command,
            timeout_seconds=timeout,
            workspace=ctx.workspace,
            session_id=ctx.session_id,
        )

        output: dict[str, Any] = {
            "stdout": self._truncate(result.stdout),
            "stderr": self._truncate(result.stderr),
            "exit_code": result.exit_code,
        }
        if result.process_id is not None:
            output["process_id"] = result.process_id
            output["status"] = "running_in_background"
        return output

    def _truncate(self, text: str) -> str:
        return clip_text(text, self.config.max_output_bytes)
