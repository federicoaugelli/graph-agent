from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from typing import Any

from graph_agent.config import ProgramConfig, SandboxConfig
from graph_agent.tools.base import ToolContext, ToolSpec, resolve_within
from graph_agent.tools.shell import BwrapRunner


@dataclass(frozen=True)
class ProgramTool:
    """Expose an operator-installed script in a single workspace and data directory."""

    name: str
    config: ProgramConfig

    @property
    def spec(self) -> ToolSpec:
        properties = {}
        if self.config.accept_items:
            properties["items"] = {"type": "array", "items": {"type": "object"}}
        return ToolSpec(
            name=self.name,
            description=self.config.description,
            parameters={
                "type": "object",
                "properties": properties,
                "additionalProperties": False,
                "required": list(properties),
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        config = self.config
        root = ctx.workspace.resolve()
        if root != config.workspace:
            raise ValueError("Program is unavailable in this workspace")
        directory = resolve_within(root, str(config.directory))
        script = config.script.resolve(strict=True)
        if (
            directory != root / config.directory
            or directory == root
            or not directory.is_dir()
            or not script.is_file()
            or not config.script.is_absolute()
            or script.is_relative_to(root)
            or root.is_relative_to(script.parent)
        ):
            raise ValueError("Program source and data directories must be separate")
        command = shlex.join(
            ["/usr/bin/python3", "-IB", f"/program/{script.name}", *config.arguments]
        )
        if config.accept_items:
            items = args.get("items")
            if (
                set(args) != {"items"}
                or not isinstance(items, list)
                or not all(isinstance(item, dict) for item in items)
            ):
                raise ValueError("Expected a JSON array of items")
            payload = json.dumps(items)
            if len(payload) > 32_000:
                raise ValueError("Program input too large")
            command = f"printf %s {shlex.quote(payload)} | {command}"
        elif args:
            raise ValueError("This program takes no arguments")
        sandbox = SandboxConfig(workspace_only=True, network=config.network)
        runner = BwrapRunner(sandbox, program_dir=script.parent)
        result = await runner.run(
            command, workspace=directory, timeout_seconds=config.timeout_seconds
        )
        if result.exit_code != 0:
            raise RuntimeError(f"{self.name} failed ({result.exit_code}): {result.stderr[:500]}")
        return result.stdout.strip()
