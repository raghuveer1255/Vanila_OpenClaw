"""
Local HTTP server that mimics both the Anthropic Messages API and the
OpenAI Chat Completions API (same format ollama uses).

Backends:
  - claude-cli  : local Claude CLI binary — no Anthropic API key required
  - gemini-*    : Google Gemini API — requires GEMINI_API_KEY in .env

Routing: model name in the request determines the backend.
  "claude-cli"         → Claude CLI subprocess
  "gemini-2.0-flash"   → Gemini API
  "gemini-1.5-pro"     → Gemini API
  (any "gemini-*")     → Gemini API

Configure any Anthropic-compatible client:
  Base URL : http://localhost:8000
  API Key  : value printed on startup (also saved to .env as OUR_API_KEY)

Configure any OpenAI-compatible client (ollama-style):
  Base URL : http://localhost:8000
  API Key  : same key above

Endpoints:
  POST /v1/messages            — Anthropic Messages API (with SSE streaming)
  POST /v1/chat/completions    — OpenAI Chat Completions API (with SSE streaming)
  GET  /v1/models              — list available models
  GET  /health                 — liveness check
"""

import json
import logging
import os
import secrets
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logging.basicConfig(
    filename=str(Path(__file__).parent / "debug.log"),
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

load_dotenv(Path(__file__).parent / ".env")

app = FastAPI(title="Multi-Backend AI Proxy", version="3.0.0")

# ---------------------------------------------------------------------------
# API key — generated once, saved to .env, reused on every restart
# ---------------------------------------------------------------------------

_ENV_FILE = Path(__file__).parent / ".env"


def _get_or_create_api_key() -> str:
    key = os.getenv("OUR_API_KEY", "").strip()
    if key:
        return key
    key = "sk-local-" + secrets.token_urlsafe(32)
    with _ENV_FILE.open("a") as f:
        f.write(f"\nOUR_API_KEY={key}\n")
    return key


API_KEY: str = _get_or_create_api_key()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]


def _is_gemini(model: str) -> bool:
    return model.startswith("gemini-")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class MessageParam(BaseModel):
    role: str
    content: str | list[Any]


class MessagesRequest(BaseModel):
    model: str = "claude-cli"
    max_tokens: int = 1024
    messages: list[MessageParam]
    system: str | list[Any] | None = None
    stream: bool = False


class OpenAIMessage(BaseModel):
    role: str
    content: str | list[Any] | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "claude-cli"
    messages: list[OpenAIMessage]
    max_tokens: int | None = None
    stream: bool = False
    temperature: float | None = None


# ---------------------------------------------------------------------------
# Auth helper
# ---------------------------------------------------------------------------

def _require_api_key(x_api_key: str | None, authorization: str | None) -> None:
    provided: str | None = None
    if x_api_key:
        provided = x_api_key
    elif authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:]

    if provided != API_KEY:
        raise HTTPException(
            status_code=401,
            detail={"type": "authentication_error", "message": "Invalid API key."},
        )


# ---------------------------------------------------------------------------
# Shared content helpers
# ---------------------------------------------------------------------------

def _content_to_str(content: str | list[Any] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return " ".join(
        block["text"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


# ---------------------------------------------------------------------------
# Claude CLI backend
# ---------------------------------------------------------------------------

def _build_prompt_anthropic(messages: list[MessageParam], system: str | list[Any] | None) -> str:
    parts: list[str] = []
    if system:
        system_text = _content_to_str(system) if isinstance(system, list) else system
        parts.append(f"<system>\n{system_text}\n</system>")
    for msg in messages:
        text = _content_to_str(msg.content)
        tag = "human" if msg.role == "user" else "assistant"
        parts.append(f"<{tag}>\n{text}\n</{tag}>")
    return "\n\n".join(parts)


def _build_prompt_openai(messages: list[OpenAIMessage]) -> str:
    parts: list[str] = []
    system_msgs = [m for m in messages if m.role == "system"]
    other_msgs = [m for m in messages if m.role != "system"]

    if system_msgs:
        combined_system = " ".join(_content_to_str(m.content) for m in system_msgs)
        parts.append(f"<system>\n{combined_system}\n</system>")

    for msg in other_msgs:
        text = _content_to_str(msg.content)
        tag = "human" if msg.role == "user" else "assistant"
        parts.append(f"<{tag}>\n{text}\n</{tag}>")

    return "\n\n".join(parts)


def _run_claude(prompt: str) -> tuple[str, int, int]:
    result = subprocess.run(
        ["claude", "-p", prompt],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        err = result.stderr.strip() or "claude CLI returned non-zero exit code"
        raise RuntimeError(err)
    output = result.stdout.strip()
    return output, max(1, len(prompt.split())), max(1, len(output.split()))


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def _build_gemini_contents(messages: list, system_text: str | None = None) -> tuple[list, str | None]:
    """Convert messages to Gemini contents format. Returns (contents, system_instruction)."""
    contents = []
    for msg in messages:
        role = msg.role
        text = _content_to_str(msg.content)
        if role == "system":
            continue
        gemini_role = "user" if role == "user" else "model"
        contents.append({"role": gemini_role, "parts": [{"text": text}]})
    return contents, system_text


def _run_gemini(model: str, contents: list, system_instruction: str | None, max_tokens: int) -> tuple[str, int, int]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set in .env")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_API_KEY)

    config = types.GenerateContentConfig(
        max_output_tokens=max_tokens,
        system_instruction=system_instruction,
    )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )

    output = response.text or ""
    input_tokens = response.usage_metadata.prompt_token_count or max(1, sum(
        len(_content_to_str(c.get("parts", [{}])[0].get("text", ""))) for c in contents
    ))
    output_tokens = response.usage_metadata.candidates_token_count or max(1, len(output.split()))

    return output, input_tokens, output_tokens


# ---------------------------------------------------------------------------
# Unified inference dispatcher
# ---------------------------------------------------------------------------

def _infer(model: str, prompt_or_contents: str | list, max_tokens: int = 1024,
           system: str | None = None) -> tuple[str, int, int]:
    if _is_gemini(model):
        contents = prompt_or_contents if isinstance(prompt_or_contents, list) else [
            {"role": "user", "parts": [{"text": prompt_or_contents}]}
        ]
        return _run_gemini(model, contents, system, max_tokens)
    else:
        prompt = prompt_or_contents if isinstance(prompt_or_contents, str) else str(prompt_or_contents)
        return _run_claude(prompt)


# ---------------------------------------------------------------------------
# SSE streaming helpers
# ---------------------------------------------------------------------------

async def _stream_anthropic(output: str, model: str, input_tokens: int, output_tokens: int) -> AsyncIterator[str]:
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    yield sse("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    })

    yield sse("content_block_start", {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    })

    chunk_size = 20
    for i in range(0, len(output), chunk_size):
        yield sse("content_block_delta", {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": output[i:i + chunk_size]},
        })

    yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    })
    yield sse("message_stop", {"type": "message_stop"})


async def _stream_openai(output: str, model: str, completion_id: str) -> AsyncIterator[str]:
    created = int(time.time())

    def chunk(delta: dict, finish_reason: str | None = None) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    yield chunk({"role": "assistant", "content": ""})

    chunk_size = 20
    for i in range(0, len(output), chunk_size):
        yield chunk({"content": output[i:i + chunk_size]})

    yield chunk({}, finish_reason="stop")
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Anthropic endpoint
# ---------------------------------------------------------------------------

@app.post("/v1/messages")
async def create_message(
    request: Request,
    body: MessagesRequest,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
):
    _require_api_key(x_api_key, authorization)

    raw = await request.body()
    log.debug("ANTHROPIC_RAW_REQUEST: %s", raw.decode())

    system_text = _content_to_str(body.system) if isinstance(body.system, list) else body.system

    if _is_gemini(body.model):
        contents, _ = _build_gemini_contents(body.messages, system_text)
        infer_args = (body.model, contents, body.max_tokens, system_text)
    else:
        prompt = _build_prompt_anthropic(body.messages, body.system)
        infer_args = (body.model, prompt, body.max_tokens, None)

    log.debug("BACKEND: %s", "gemini" if _is_gemini(body.model) else "claude-cli")

    try:
        output_text, input_tokens, output_tokens = _infer(*infer_args)
    except Exception as exc:
        log.error("BACKEND_ERROR: %s", exc)
        status = 429 if "429" in str(exc) or "Too Many Requests" in str(exc) else 500
        raise HTTPException(status_code=status, detail={"type": "api_error", "message": str(exc)})

    log.debug("OUTPUT: %s", output_text[:500])

    if body.stream:
        return StreamingResponse(
            _stream_anthropic(output_text, body.model, input_tokens, output_tokens),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": body.model,
        "content": [{"type": "text", "text": output_text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


# ---------------------------------------------------------------------------
# OpenAI-compatible endpoint (same format as ollama)
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
):
    _require_api_key(x_api_key, authorization)

    raw = await request.body()
    log.debug("OPENAI_RAW_REQUEST: %s", raw.decode())

    max_tokens = body.max_tokens or 1024

    if _is_gemini(body.model):
        system_msgs = [m for m in body.messages if m.role == "system"]
        system_text = " ".join(_content_to_str(m.content) for m in system_msgs) or None
        contents, _ = _build_gemini_contents(body.messages, system_text)
        infer_args = (body.model, contents, max_tokens, system_text)
    else:
        prompt = _build_prompt_openai(body.messages)
        infer_args = (body.model, prompt, max_tokens, None)

    log.debug("BACKEND: %s", "gemini" if _is_gemini(body.model) else "claude-cli")

    try:
        output_text, input_tokens, output_tokens = _infer(*infer_args)
    except Exception as exc:
        log.error("BACKEND_ERROR: %s", exc)
        status = 429 if "429" in str(exc) or "Too Many Requests" in str(exc) else 500
        raise HTTPException(status_code=status, detail={"error": {"message": str(exc), "type": "api_error"}})

    log.debug("OUTPUT: %s", output_text[:500])

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if body.stream:
        return StreamingResponse(
            _stream_openai(output_text, body.model, completion_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": body.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": output_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


# ---------------------------------------------------------------------------
# Shared endpoints
# ---------------------------------------------------------------------------

@app.get("/v1/models")
async def list_models(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    _require_api_key(x_api_key, authorization)
    models = [
        {"id": "claude-cli", "object": "model", "created": 1700000000, "owned_by": "local"},
    ]
    if GEMINI_API_KEY:
        for m in GEMINI_MODELS:
            models.append({"id": m, "object": "model", "created": 1700000000, "owned_by": "google"})
    return {"object": "list", "data": models}


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "backends": {
            "claude-cli": "available",
            "gemini": "available" if GEMINI_API_KEY else "no key",
        },
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Multi-Backend AI Proxy  (Claude CLI + Gemini)")
    print("=" * 60)
    print(f"  Base URL : http://localhost:8000")
    print(f"  API Key  : {API_KEY}")
    print()
    print("  Backends:")
    print("    claude-cli        → local Claude CLI")
    if GEMINI_API_KEY:
        for m in GEMINI_MODELS:
            print(f"    {m:<22} → Google Gemini API")
    else:
        print("    gemini-*          → NOT available (GEMINI_API_KEY missing)")
    print()
    print("  Endpoints:")
    print("    POST /v1/messages           (Anthropic format)")
    print("    POST /v1/chat/completions   (OpenAI/ollama format)")
    print("    GET  /v1/models")
    print("    GET  /health")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
