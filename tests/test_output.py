from __future__ import annotations

from pathlib import Path

from graph_agent.tools.output import clip_text


def test_short_text_untouched() -> None:
    assert clip_text("hello", 100) == "hello"


def test_zero_limit_disables_clipping() -> None:
    text = "x" * 1000
    assert clip_text(text, 0) == text


def test_clip_keeps_head_and_tail() -> None:
    text = "HEAD" + "m" * 5000 + "TAIL"

    clipped = clip_text(text, 500)

    assert clipped.startswith("HEAD")
    assert clipped.endswith("TAIL")
    assert "chars truncated" in clipped
    assert len(clipped) <= 500


def test_clip_reports_omitted_count() -> None:
    text = "x" * 10_000

    clipped = clip_text(text, 1000)

    head, rest = clipped.split("\n[... ", 1)
    omitted = int(rest.split(" chars truncated", 1)[0])
    tail = clipped.rsplit("]\n", 1)[1]
    assert omitted == len(text) - len(head) - len(tail)
    assert len(clipped) <= 1000


def test_spill_saves_full_text_and_marker_points_to_it(tmp_path: Path) -> None:
    text = "HEAD" + "m" * 5000 + "TAIL"
    spill_dir = tmp_path / ".tool-output"

    clipped = clip_text(text, 500, spill_dir=spill_dir, label="tool")

    files = list(spill_dir.glob("tool-*.txt"))
    assert len(files) == 1
    assert files[0].read_text() == text
    assert str(files[0]) in clipped
    assert len(clipped) <= 500


def test_no_spill_file_when_under_limit(tmp_path: Path) -> None:
    spill_dir = tmp_path / ".tool-output"

    clip_text("short", 500, spill_dir=spill_dir)

    assert not spill_dir.exists()


def test_tiny_limit_still_returns_marker() -> None:
    clipped = clip_text("x" * 1000, 10)

    assert len(clipped) <= 10
