from __future__ import annotations

from pathlib import Path
from uuid import uuid4

HEAD_SHARE = 0.4
SPILL_DIRNAME = ".tool-output"


def clip_text(
    text: str,
    max_chars: int,
    *,
    spill_dir: Path | None = None,
    label: str = "output",
) -> str:
    """Clip ``text`` to ``max_chars`` keeping head and tail, dropping the middle.

    Errors and final results usually live at the end of an output, so a
    head-only cut loses exactly what matters. When ``spill_dir`` is given, the
    full text is saved there and the marker points at it, so nothing is lost.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    spill_note = ""
    if spill_dir is not None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        spill_path = spill_dir / f"{label}-{uuid4().hex[:12]}.txt"
        spill_path.write_text(text, encoding="utf-8")
        spill_note = f"; full output saved to {spill_path}"

    marker = _marker(len(text), spill_note)
    available = max_chars - len(marker)
    if available <= 0:
        return marker[:max_chars]
    head = int(available * HEAD_SHARE)
    tail = available - head
    marker = _marker(len(text) - head - tail, spill_note)
    kept = text[:head] + marker
    if tail:
        kept += text[len(text) - tail :]
    return kept


def _marker(omitted: int, spill_note: str) -> str:
    return f"\n[... {omitted} chars truncated{spill_note}]\n"
