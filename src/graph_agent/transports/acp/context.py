from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from graph_agent.core.messages import context_message

SNAPSHOTS = (
    "openbot-developer-instructions",
    "openbot_saved_memories",
    "openbot_section_teammates",
)


def routine_name(text: str) -> str | None:
    """Recognize an OpenBot routine envelope solely to narrow the tool set."""
    header, separator, _ = text.rpartition("\n--- routine task ---")
    if not separator:
        return None
    _, marker, details = header.rpartition("Execute one run of an existing OpenBot routine now.")
    if not marker:
        return None
    match = re.search(r"^Routine name: (.+)$", details, re.MULTILINE)
    return match.group(1).strip() if match else None


def session_input(parts: list[dict[str, Any]], *, openbot: bool) -> list[BaseMessage]:
    """Only complete host snapshots before the request have stable message IDs."""
    messages: list[BaseMessage] = []
    if openbot:
        for part in parts[:-1]:
            text = part.get("text", "").strip()
            tag = next(
                (
                    name
                    for name in SNAPSHOTS
                    if text.startswith(f"<{name}>") and text.endswith(f"</{name}>")
                ),
                None,
            )
            if tag is None:
                break
            messages.append(context_message(tag, text))
    body = parts[len(messages) :]
    if len(body) == 1 and body[0]["type"] == "text":
        messages.append(HumanMessage(content=body[0]["text"]))
    else:
        messages.append(HumanMessage(content=[*body]))
    return messages
