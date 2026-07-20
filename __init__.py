"""Cognee memory plugin for Hermes (embedded SQLite + LanceDB + Kuzu, in-process)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

DATASET = "hermes"       # where memories are stored
MAX_RESULTS = 5          # how many results a search returns


# The two tools we expose to the model.
STORE_SCHEMA = {
    "name": "cognee_store",
    "description": "Save information to long-term memory for future recall.",
    "parameters": {
        "type": "object",
        "properties": {"content": {"type": "string", "description": "The information to remember."}},
        "required": ["content"],
    },
}

SEARCH_SCHEMA = {
    "name": "cognee_search",
    "description": "Search long-term memory (knowledge graph + vectors).",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to look for."}},
        "required": ["query"],
    },
}


class CogneeMemoryProvider(MemoryProvider):
    def __init__(self) -> None:
        self._cognee = None
        self._search_type = None
        self._active = False

    @property
    def name(self) -> str:
        return "cognee"

    def is_available(self) -> bool:
        # We just need an LLM key for embeddings + graph extraction.
        return bool(os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"))

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [{
            "key": "llm_api_key",
            "description": "LLM API key for Cognee (e.g. OpenAI)",
            "secret": True, "required": True, "env_var": "LLM_API_KEY",
            "url": "https://platform.openai.com/api-keys",
        }]

    def initialize(self, session_id: str, **kwargs) -> None:
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return  # not configured — stay inactive

        # Cognee 1.2.2 turns on multi-user access control by default, which
        # blocks simple single-user use. Turn it off BEFORE importing cognee.
        os.environ.setdefault("ENABLE_BACKEND_ACCESS_CONTROL", "false")
        os.environ["LLM_API_KEY"] = api_key

        import cognee
        from cognee import SearchType

        # Keep all data inside the Hermes profile folder.
        from hermes_constants import get_hermes_home
        root = Path(kwargs.get("hermes_home") or str(get_hermes_home())) / "cognee"
        (root / "data").mkdir(parents=True, exist_ok=True)
        cognee.config.system_root_directory(str(root))
        cognee.config.data_root_directory(str(root / "data"))

        self._cognee = cognee
        self._search_type = SearchType
        self._active = True

    def system_prompt_block(self) -> str:
        if not self._active:
            return ""
        return ("# Cognee\n"
                "Long-term memory is active. Use cognee_store to remember and "
                "cognee_search to recall.")

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        # Return schemas unconditionally so the manager's routing table
        # (_tool_to_provider), built in add_provider() BEFORE initialize()
        # sets _active, still indexes these tools. Readiness is guarded in
        # handle_tool_call(). Gating here would leave the tools visible to
        # the model but unroutable ("Unknown tool: cognee_store").
        return [STORE_SCHEMA, SEARCH_SCHEMA]

    # --- the core: two async helpers, run synchronously ---------------------

    async def _store(self, content: str) -> None:
        await self._cognee.add(content, dataset_name=DATASET)
        await self._cognee.cognify(datasets=[DATASET])

    async def _search(self, query: str) -> str:
        results = await self._cognee.search(
            query_text=query,
            query_type=self._search_type.GRAPH_COMPLETION,
            datasets=[DATASET],
            top_k=MAX_RESULTS,
        )
        # Cognee returns SearchResult objects — read the .search_result field.
        lines = [str(r.search_result).strip() for r in results if str(r.search_result).strip()]
        return "\n".join(f"- {ln}" for ln in lines)

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if not self._active:
            return tool_error("Cognee is not configured")

        if tool_name == "cognee_store":
            content = str(args.get("content") or "").strip()
            if not content:
                return tool_error("content is required")
            asyncio.run(self._store(content))
            return json.dumps({"saved": True})

        if tool_name == "cognee_search":
            query = str(args.get("query") or "").strip()
            if not query:
                return tool_error("query is required")
            body = asyncio.run(self._search(query))
            return json.dumps({"results": body, "found": bool(body)})

        return tool_error(f"Unknown tool: {tool_name}")


def register(ctx):
    ctx.register_memory_provider(CogneeMemoryProvider())
