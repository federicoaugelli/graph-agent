from __future__ import annotations

import json
import re
from typing import Any

from graph_agent.tools.base import Tool, ToolContext, ToolRegistry, ToolSpec

MAX_MATCHES = 4


class ToolSearch:
    """Select schemas for the next model call. Execution stays in the registry."""

    def __init__(self, tools: list[Tool]) -> None:
        self._index = {
            tool.spec.name: (tool.spec.name.lower(), tool.spec.description.lower())
            for tool in tools
        }
        self.selected: list[str] = []

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="search_tools",
            description=(
                "Find and enable up to four MCP tools by name or English keywords. "
                "Search before using an unlisted tool. Call the returned tools directly. "
                "Examples: " + ", ".join(list(self._index)[:20])[:600]
            ),
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> list[str]:
        query = str(args.get("query", "")).strip().lower()
        terms = set(re.findall(r"[a-z0-9]+", query))
        if not terms:
            raise ValueError("Provide a tool name or keywords")

        def score(name: str) -> int:
            key, description = self._index[name]
            return sum(3 if word in key else int(word in description) for word in terms)

        exact = [k for k in self._index if k.lower() == query or k.lower().endswith("__" + query)]
        ranked = sorted(self._index, key=score, reverse=True) if not exact else []
        matches = exact[:MAX_MATCHES] or [name for name in ranked[:MAX_MATCHES] if score(name)]
        if matches:
            self.selected = matches
        return matches


class SessionRegistry(ToolRegistry):
    """Expose small tool sets directly, and large catalogs on demand per session."""

    def __init__(self, base: ToolRegistry, tools: list[Tool], *, schema_budget: int) -> None:
        super().__init__()
        self._always = base.names()
        for name in self._always:
            self.register(base.get(name))
        for tool in tools:
            self.register(tool)
            if not tool.spec.name.startswith("mcp__"):
                self._always.append(tool.spec.name)
        catalog = [tool for tool in tools if tool.spec.name not in self._always]
        self._search: ToolSearch | None = None
        if schema_budget and catalog:
            size = sum(
                len(t.spec.description) + len(json.dumps(t.spec.parameters)) for t in catalog
            )
            if size > schema_budget:
                self._search = ToolSearch(catalog)
                self.register(self._search)
                self._always.append(self._search.spec.name)

    def to_openai_schema(self) -> list[dict[str, Any]]:
        if self._search is None:
            return super().to_openai_schema()
        return self.subset(self._always + self._search.selected).to_openai_schema()
