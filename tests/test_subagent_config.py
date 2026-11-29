from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from conftest import MINIMAL_CONFIG_YAML
from graph_agent.config import AppConfig, SubagentProfile, SubagentsConfig, load_config


def test_defaults_are_disabled_and_empty(minimal_config: AppConfig) -> None:
    assert minimal_config.subagents.enabled is False
    assert minimal_config.subagents.profiles == {}
    assert minimal_config.subagents.max_depth == 1


def test_profile_parses_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        MINIMAL_CONFIG_YAML
        + """
subagents:
  enabled: true
  profiles:
    research:
      description: Search the web and summarize findings for long research tasks.
      model: flash
      tools: [web_search, web_fetch]
      max_iterations: 10
"""
    )
    config = load_config(config_file)
    assert config.subagents.enabled is True
    profile = config.subagents.profiles["research"]
    assert profile.description.startswith("Search the web")
    assert profile.model == "flash"
    assert profile.tools == ["web_search", "web_fetch"]
    assert profile.max_iterations == 10


def test_profile_defaults(tmp_path: Path) -> None:
    profile = SubagentProfile(description="Summarize text.", model="nano")
    assert profile.tools == []
    assert profile.max_iterations == 15
    assert profile.timeout_seconds == 300
    assert profile.max_tokens is None


def test_description_is_required() -> None:
    with pytest.raises(ValidationError):
        SubagentProfile.model_validate({"model": "flash"})


def test_model_is_required_and_non_empty() -> None:
    with pytest.raises(ValidationError):
        SubagentProfile.model_validate({"description": "Do things."})
    with pytest.raises(ValidationError):
        SubagentProfile(description="Do things.", model="")


def test_delegate_tool_is_rejected_in_profiles() -> None:
    with pytest.raises(ValidationError):
        SubagentProfile(description="Recursive worker.", model="flash", tools=["delegate"])


def test_limits_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        SubagentProfile(description="Worker.", model="flash", max_iterations=0)
    with pytest.raises(ValidationError):
        SubagentProfile(description="Worker.", model="flash", timeout_seconds=0)


def test_local_override_adds_profile(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        MINIMAL_CONFIG_YAML
        + """
subagents:
  enabled: true
  profiles:
    research:
      description: Research task.
      model: flash
"""
    )
    local_file = tmp_path / "config.local.yaml"
    local_file.write_text(
        """
subagents:
  profiles:
    research:
      model: pro
    summarize:
      description: Summarize long documents.
      model: nano
"""
    )
    config = load_config(config_file)
    assert config.subagents.profiles["research"].model == "pro"
    assert config.subagents.profiles["research"].description == "Research task."
    assert config.subagents.profiles["summarize"].model == "nano"


def test_subagents_config_standalone() -> None:
    parsed = SubagentsConfig.model_validate(
        {
            "enabled": True,
            "max_depth": 2,
            "profiles": {"code": {"description": "Fix code.", "model": "max"}},
        }
    )
    assert parsed.max_depth == 2
    assert isinstance(parsed.profiles["code"], SubagentProfile)


def test_unknown_profile_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SubagentProfile.model_validate(
            {"description": "Worker.", "model": "flash", "modle": "typo"}
        )


@pytest.mark.parametrize("value", [None, "", "   "])
def test_blank_description_is_rejected(value: Any) -> None:
    with pytest.raises(ValidationError):
        SubagentProfile(description=value, model="flash")
