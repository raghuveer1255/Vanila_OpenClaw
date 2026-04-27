"""
MCP server that routes requests through the local Claude CLI binary.
No API keys required — inference is handled by `claude -p` subprocess.

Response is formatted to match the Anthropic Messages API shape so callers
can treat it like a real API response.
"""

import asyncio
import json
import subprocess
import time
import uuid

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

app = Server("ai-proxy")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="ask_model",
            description=(
                "Send a chat request through the local Claude CLI. "
                "No API key needed. Returns a response shaped like the "
                "Anthropic Messages API JSON."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "messages": {
                        "type": "array",
                        "description": "Conversation turns (role + content).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {
                                    "type": "string",
                                    "enum": ["user", "assistant"],
                                },
                                "content": {"type": "string"},
                            },
                            "required": ["role", "content"],
                        },
                    },
                    "system": {
                        "type": "string",
                        "description": "Optional system prompt prepended to the conversation.",
                    },
                    "model": {
                        "type": "string",
                        "description": "Model label to echo in the response (informational only).",
                        "default": "claude-cli",
                    },
                },
                "required": ["messages"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "ask_model":
        return await _call_via_claude_cli(arguments)
    raise ValueError(f"Unknown tool: {name}")


async def _call_via_claude_cli(args: dict) -> list[types.TextContent]:
    messages: list[dict] = args["messages"]
    system: str = args.get("system", "")
    model: str = args.get("model", "claude-cli")

    # Build a single prompt string from the conversation history.
    # claude -p expects a plain text prompt on stdin or as an argument.
    parts: list[str] = []
    if system:
        parts.append(f"<system>\n{system}\n</system>")
    for msg in messages:
        tag = "human" if msg["role"] == "user" else "assistant"
        parts.append(f"<{tag}>\n{msg['content']}\n</{tag}>")

    prompt = "\n\n".join(parts)

    t0 = time.monotonic()

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: subprocess.run(
            ["claude", "-p", prompt],
            capture_output=True,
            text=True,
            timeout=120,
        ),
    )

    elapsed_ms = int((time.monotonic() - t0) * 1000)

    if result.returncode != 0:
        err = result.stderr.strip() or "claude CLI exited with non-zero status"
        raise RuntimeError(f"Claude CLI error: {err}")

    output_text = result.stdout.strip()

    # Rough token estimates (no tokenizer available here).
    input_tokens = len(prompt.split())
    output_tokens = len(output_text.split())

    # Shape the response to match the Anthropic Messages API.
    response = {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": output_text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
        "_meta": {
            "backend": "claude-cli",
            "duration_ms": elapsed_ms,
        },
    }

    return [types.TextContent(type="text", text=json.dumps(response, indent=2))]


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
