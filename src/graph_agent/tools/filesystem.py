from __future__ import annotations

import asyncio
import shutil
from difflib import unified_diff
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

from graph_agent.tools.base import ToolContext, ToolSpec, resolve_within


class FilesystemTool:
    """Filesystem operations confined to an allowed root."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._lock = Lock()

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="filesystem",
            description="Read, write and manage files and directories inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "read_file",
                            "write_file",
                            "edit_file",
                            "list_dir",
                            "mkdir",
                            "move",
                            "delete",
                        ],
                    },
                    "path": {"type": "string"},
                    "destination": {"type": "string"},
                    "content": {"type": "string"},
                    "old_text": {
                        "type": "string",
                        "description": "For edit_file: exact nonempty text occurring once.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "For edit_file: replacement text. An empty string deletes.",
                    },
                },
                "required": ["action", "path"],
            },
            requires_approval=False,
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        return await asyncio.to_thread(self._execute, args)

    def _execute(self, args: dict[str, Any]) -> Any:
        action = args.get("action")
        with self._lock:
            path = resolve_within(self.root, args.get("path", "."))
            if action == "read_file":
                return path.read_text()
            if action == "list_dir":
                if not path.is_dir():
                    raise ValueError(f"not a directory: {path}")
                return sorted(entry.name for entry in path.iterdir())
            if action == "edit_file":
                return self._edit_file(path, args.get("old_text"), args.get("new_text"))
            if action == "write_file":
                content = args.get("content")
                if content is None:
                    raise ValueError("write_file requires 'content'")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
                return str(path.relative_to(self.root))
            if action == "mkdir":
                path.mkdir(parents=True, exist_ok=True)
            elif action == "move":
                destination = resolve_within(self.root, args["destination"])
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(destination))
            elif action == "delete":
                if path.is_dir():
                    raise ValueError(f"cannot delete directory: {path}")
                path.unlink()
            else:
                raise ValueError(f"unknown action: {action}")

    def _edit_file(self, path: Path, old: object, new: object) -> str:
        if not isinstance(old, str) or not old:
            raise ValueError("edit_file requires nonempty old_text")
        if not isinstance(new, str):
            raise ValueError("edit_file requires a string new_text")

        source = path.read_bytes().decode("utf-8")
        if "\r\n" in source and "\n" not in source.replace("\r\n", ""):
            old = old.replace("\r\n", "\n").replace("\n", "\r\n")
            new = new.replace("\r\n", "\n").replace("\n", "\r\n")
        start = source.find(old)
        if start < 0 or source.find(old, start + 1) >= 0:
            raise ValueError("old_text must match exactly once; read the file and retry")
        updated = source[:start] + new + source[start + len(old) :]
        relative = path.relative_to(self.root).as_posix()
        if updated == source:
            return f"Unchanged: {relative}"
        with TemporaryDirectory(dir=path.parent) as tmp:
            replacement = Path(tmp) / path.name
            replacement.write_bytes(updated.encode("utf-8"))
            shutil.copymode(path, replacement)
            replacement.replace(path)

        diff = unified_diff(
            source.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{relative}",
            tofile=f"b/{relative}",
            n=2,
        )
        lines = [line.rstrip("\r\n") for line in islice(diff, 41)]
        preview = "\n".join(lines[:40])
        if len(lines) > 40 or len(preview) > 4000:
            return preview[:4000] + "\n[diff truncated]"
        return preview
