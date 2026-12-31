"""Read-only probe of the Alumnx Jobs MCP server. Costs NO Gemini credit.

Run from the project root:   python scripts/mcp_probe.py

It does three things:
  1. Connects with JOBS_MCP_URL from .env (the URL is never printed).
  2. Lists the tools the server offers and shows the exact input fields each one expects.
  3. Runs ONE keyword search so we can see the real shape of a job result.

Security rule #4: only the two search tools are ever callable. `post_job` is blocked
in code by ALLOWED_TOOLS below, so even a typo here cannot create a real submission.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

# Allow `python scripts/mcp_probe.py` to import config.py from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp import Client  # noqa: E402

from config import get_settings  # noqa: E402

# The ONLY tools our agent may ever call.
ALLOWED_TOOLS = {"search_jobs_by_resume", "search_jobs_by_keyword"}
SAMPLE_KEYWORD = "AI Engineer"


def _shape(value: Any, depth: int = 0) -> str:
    """Describe the structure of parsed JSON (keys / list length) without dumping everything."""
    pad = "  " * depth
    if isinstance(value, dict):
        return "{\n" + "".join(f"{pad}  {k}: {_shape(v, depth + 1)}\n" for k, v in list(value.items())[:25]) + pad + "}"
    if isinstance(value, list):
        inner = _shape(value[0], depth + 1) if value else "empty"
        return f"list[{len(value)}] of {inner}"
    text = repr(value)
    return f"{type(value).__name__} {text[:60]}"


async def main() -> int:
    url = get_settings().jobs_mcp_url
    if not url:
        print("CONFIG ERROR: JOBS_MCP_URL is not set in .env")
        return 2

    try:
        async with Client(url, read_timeout_seconds=60) as client:
            # ---- 1) list tools ----------------------------------------------------------
            listing = await client.list_tools()
            tools = {t.name: t for t in listing.tools}
            print(f"Server offers {len(tools)} tool(s):\n")
            for name, tool in tools.items():
                flag = "ALLOWED" if name in ALLOWED_TOOLS else "BLOCKED (we never call this)"
                print(f"- {name}   [{flag}]")
                print(f"    description: {(tool.description or '').strip()[:300]!r}")
                schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
                required = set(schema.get("required", []))
                for prop, spec in (schema.get("properties") or {}).items():
                    req = "required" if prop in required else "optional"
                    print(f"    input  {prop}: {spec.get('type')} ({req}) {str(spec.get('description', ''))[:120]!r}")

            # ---- 2) one keyword search (read-only) ----------------------------------------
            name = "search_jobs_by_keyword"
            if name not in tools:
                print(f"\n{name} not found; skipping the sample search.")
                return 1
            assert name in ALLOWED_TOOLS  # belt and braces
            schema = getattr(tools[name], "input_schema", None) or getattr(tools[name], "inputSchema", None) or {}
            args: dict[str, Any] = {}
            for prop in schema.get("required", []):
                if (schema["properties"][prop].get("type") == "string"):
                    args[prop] = SAMPLE_KEYWORD
            print(f"\nSample call: {name} with argument names {list(args)} (value '{SAMPLE_KEYWORD}')")

            result = await client.call_tool(name, args)
            is_error = getattr(result, "is_error", None)
            if is_error is None:
                is_error = getattr(result, "isError", None)
            print(f"is_error: {is_error}")

            texts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
            print(f"content blocks: {len(result.content)} (text blocks: {len(texts)})")
            body = "\n".join(texts)
            print(f"text length: {len(body)} chars")
            try:
                parsed = json.loads(body)
                print("\nPARSED JSON SHAPE:\n" + _shape(parsed))
            except json.JSONDecodeError:
                print("\n(not JSON) first 1500 chars:\n" + body[:1500])
            print("\nFIRST 1200 CHARS OF RAW RESULT (untrusted data, shown for inspection only):")
            print(body[:1200])
    except Exception as exc:  # noqa: BLE001 - a probe must report, not crash
        print(f"\nFAILED: {type(exc).__name__}: {str(exc).replace(url, '<MCP_URL>')[:500]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
