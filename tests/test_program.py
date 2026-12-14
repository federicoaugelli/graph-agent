from __future__ import annotations

from pathlib import Path

import pytest

from conftest import fake_text_response
from graph_agent.config import AppConfig, ProgramConfig
from graph_agent.core.service import AgentService
from graph_agent.tools.base import ToolContext
from graph_agent.tools.program import ProgramTool
from graph_agent.tools.shell import BwrapRunner, ExecResult


def program(root: Path) -> ProgramConfig:
    state = root / "reports"
    state.mkdir(parents=True)
    source = root.parent / "installed"
    source.mkdir()
    (source / "report.py").touch()
    return ProgramConfig(
        workspace=root,
        directory=Path("reports"),
        script=source / "report.py",
        description="Collect reports.",
        arguments=["test"],
        accept_items=True,
    )


async def test_installed_program_uses_fixed_source_and_isolated_state(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = app_config.agent.workspace
    spec = program(root)
    data = [{"title": "a'b", "url": "https://example.org"}]
    ctx = ToolContext("one", root, app_config)

    async def record(
        self: BwrapRunner, command: str, *, workspace: Path, timeout_seconds: int
    ) -> ExecResult:
        argv = self._build_argv(command, workspace)
        assert workspace == root / "reports"
        assert "--share-net" not in argv
        assert str(spec.script.parent) in argv
        assert argv[argv.index(str(spec.script.parent)) - 1] == "--ro-bind"
        assert "/program/report.py" in command
        assert "a'b" not in command
        return ExecResult("ok", "", 0)

    monkeypatch.setattr(BwrapRunner, "run", record)
    tool = ProgramTool("report", spec)
    assert await tool.execute({"items": data}, ctx) == "ok"
    with pytest.raises(ValueError):
        await tool.execute({"command": "false"}, ctx)
    with pytest.raises(ValueError):
        await tool.execute({"items": data}, ToolContext("x", root.parent, app_config))
    (root / "reports").rmdir()
    (root / "reports").symlink_to(root.parent)
    with pytest.raises(ValueError):
        await tool.execute({"items": data}, ctx)


async def test_program_registration_is_limited_to_one_workspace(app_config: AppConfig) -> None:
    config = program(app_config.agent.workspace)
    app_config.tools.programs = {
        "report": config,
        "hidden": config.model_copy(update={"workspace": Path("/elsewhere")}),
    }
    service = AgentService(app_config)
    await service.setup(fake_text_response("ok"))
    try:
        assert "report" in service.registry.names()
        assert "hidden" not in service.registry.names()
    finally:
        await service.shutdown()
