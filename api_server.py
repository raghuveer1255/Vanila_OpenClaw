"""
Local HTTP server that mimics both the Anthropic Messages API and the
OpenAI Chat Completions API (same format ollama uses).

Backends:
  - gemini-*    : Google Gemini API (primary, with auto-fallback chain)
  - claude-cli  : local Claude CLI binary (final fallback, no API key needed)

Fallback chain (on 429 quota exhaustion):
  gemini-2.5-flash → gemini-2.0-flash → gemini-2.0-flash-lite → claude-cli

Default model for all requests: gemini-2.5-flash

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

app = FastAPI(title="Multi-Backend AI Proxy", version="4.0.0")

# ---------------------------------------------------------------------------
# Config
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

# Fallback chain — tried in order on 429; claude-cli is the final safety net
GEMINI_FALLBACK_CHAIN = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "claude-cli",
]

# Models exposed in /v1/models
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]

DEFAULT_MODEL = "gemini-2.5-flash"


def _is_gemini(model: str) -> bool:
    return model.startswith("gemini-")


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "Too Many Requests" in msg


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class MessageParam(BaseModel):
    role: str
    content: str | list[Any]


class MessagesRequest(BaseModel):
    model: str = DEFAULT_MODEL
    max_tokens: int = 1024
    messages: list[MessageParam]
    system: str | list[Any] | None = None
    stream: bool = False


class OpenAIMessage(BaseModel):
    role: str
    content: str | list[Any] | None = None


class ChatCompletionRequest(BaseModel):
    model: str = DEFAULT_MODEL
    messages: list[OpenAIMessage]
    max_tokens: int | None = None
    stream: bool = False
    temperature: float | None = None


# ---------------------------------------------------------------------------
# Auth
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
# Content helpers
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

def _build_prompt_from_anthropic(messages: list[MessageParam], system: str | list[Any] | None) -> str:
    parts: list[str] = []
    if system:
        system_text = _content_to_str(system) if isinstance(system, list) else system
        parts.append(f"<system>\n{system_text}\n</system>")
    for msg in messages:
        tag = "human" if msg.role == "user" else "assistant"
        parts.append(f"<{tag}>\n{_content_to_str(msg.content)}\n</{tag}>")
    return "\n\n".join(parts)


def _build_prompt_from_openai(messages: list[OpenAIMessage]) -> str:
    parts: list[str] = []
    system_msgs = [m for m in messages if m.role == "system"]
    if system_msgs:
        combined = " ".join(_content_to_str(m.content) for m in system_msgs)
        parts.append(f"<system>\n{combined}\n</system>")
    for msg in [m for m in messages if m.role != "system"]:
        tag = "human" if msg.role == "user" else "assistant"
        parts.append(f"<{tag}>\n{_content_to_str(msg.content)}\n</{tag}>")
    return "\n\n".join(parts)


def _run_claude(prompt: str) -> tuple[str, int, int]:
    result = subprocess.run(
        ["claude", "-p", prompt],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "claude CLI returned non-zero exit code")
    output = result.stdout.strip()
    return output, max(1, len(prompt.split())), max(1, len(output.split()))


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def _build_gemini_contents(messages: list, skip_system: bool = True) -> list:
    contents = []
    for msg in messages:
        if skip_system and msg.role == "system":
            continue
        gemini_role = "user" if msg.role == "user" else "model"
        contents.append({"role": gemini_role, "parts": [{"text": _content_to_str(msg.content)}]})
    return contents


def _run_gemini(model: str, contents: list, system_instruction: str | None, max_tokens: int) -> tuple[str, int, int]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set in .env")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_API_KEY)
    config = types.GenerateContentConfig(
        max_output_tokens=max_tokens,
        system_instruction=system_instruction or None,
    )
    response = client.models.generate_content(model=model, contents=contents, config=config)
    output = response.text or ""
    input_tokens = response.usage_metadata.prompt_token_count or max(1, len(str(contents).split()))
    output_tokens = response.usage_metadata.candidates_token_count or max(1, len(output.split()))
    return output, input_tokens, output_tokens


# ---------------------------------------------------------------------------
# Unified inference with auto-fallback
# ---------------------------------------------------------------------------

def _infer_with_fallback(
    requested_model: str,
    contents_or_prompt: list | str,
    system_text: str | None,
    max_tokens: int,
) -> tuple[str, int, int, str]:
    """
    Run inference with automatic fallback on quota exhaustion.
    Returns (output, input_tokens, output_tokens, model_used).

    Fallback chain:
      - If requested model is Gemini: try it first, then walk GEMINI_FALLBACK_CHAIN on 429
      - If requested model is claude-cli: run directly, no fallback needed
    """
    if not _is_gemini(requested_model):
        prompt = contents_or_prompt if isinstance(contents_or_prompt, str) else str(contents_or_prompt)
        output, i, o = _run_claude(prompt)
        return output, i, o, "claude-cli"

    # Build fallback chain starting from the requested model
    chain = [requested_model]
    for m in GEMINI_FALLBACK_CHAIN:
        if m not in chain:
            chain.append(m)

    last_exc: Exception | None = None

    for model in chain:
        try:
            if model == "claude-cli":
                # Convert contents back to prompt for claude-cli
                if isinstance(contents_or_prompt, list):
                    parts = []
                    if system_text:
                        parts.append(f"<system>\n{system_text}\n</system>")
                    for c in contents_or_prompt:
                        tag = "human" if c["role"] == "user" else "assistant"
                        text = c["parts"][0]["text"] if c.get("parts") else ""
                        parts.append(f"<{tag}>\n{text}\n</{tag}>")
                    prompt = "\n\n".join(parts)
                else:
                    prompt = contents_or_prompt
                log.info("FALLBACK: using claude-cli (all Gemini models exhausted)")
                output, i, o = _run_claude(prompt)
            else:
                contents = contents_or_prompt if isinstance(contents_or_prompt, list) else [
                    {"role": "user", "parts": [{"text": contents_or_prompt}]}
                ]
                if model != requested_model:
                    log.info("FALLBACK: %s → %s (quota exhausted)", requested_model, model)
                output, i, o = _run_gemini(model, contents, system_text, max_tokens)

            log.debug("INFERENCE_OK model=%s input=%d output=%d", model, i, o)
            return output, i, o, model

        except Exception as exc:
            last_exc = exc
            if _is_quota_error(exc):
                log.warning("QUOTA_EXHAUSTED model=%s, trying next in chain", model)
                continue
            # Non-quota error — don't try fallback
            raise

    raise RuntimeError(f"All backends exhausted. Last error: {last_exc}")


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
            "id": msg_id, "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    })
    yield sse("content_block_start", {
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "text", "text": ""},
    })
    chunk_size = 20
    for i in range(0, len(output), chunk_size):
        yield sse("content_block_delta", {
            "type": "content_block_delta", "index": 0,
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
        return f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}]})}\n\n"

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

    system_text = (_content_to_str(body.system) if isinstance(body.system, list) else body.system) or None

    if _is_gemini(body.model):
        contents = _build_gemini_contents(body.messages)
    else:
        contents = _build_prompt_from_anthropic(body.messages, body.system)

    try:
        output_text, input_tokens, output_tokens, model_used = _infer_with_fallback(
            body.model, contents, system_text, body.max_tokens
        )
    except Exception as exc:
        log.error("INFERENCE_ERROR: %s", exc)
        status = 429 if _is_quota_error(exc) else 500
        raise HTTPException(status_code=status, detail={"type": "api_error", "message": str(exc)})

    if body.stream:
        return StreamingResponse(
            _stream_anthropic(output_text, model_used, input_tokens, output_tokens),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message", "role": "assistant", "model": model_used,
        "content": [{"type": "text", "text": output_text}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


# ---------------------------------------------------------------------------
# OpenAI-compatible endpoint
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
    system_msgs = [m for m in body.messages if m.role == "system"]
    system_text = (" ".join(_content_to_str(m.content) for m in system_msgs)) or None

    if _is_gemini(body.model):
        contents = _build_gemini_contents(body.messages)
    else:
        contents = _build_prompt_from_openai(body.messages)

    try:
        output_text, input_tokens, output_tokens, model_used = _infer_with_fallback(
            body.model, contents, system_text, max_tokens
        )
    except Exception as exc:
        log.error("INFERENCE_ERROR: %s", exc)
        status = 429 if _is_quota_error(exc) else 500
        raise HTTPException(status_code=status, detail={"error": {"message": str(exc), "type": "api_error"}})

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    if body.stream:
        return StreamingResponse(
            _stream_openai(output_text, model_used, completion_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return {
        "id": completion_id, "object": "chat.completion",
        "created": int(time.time()), "model": model_used,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": output_text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens, "total_tokens": input_tokens + output_tokens},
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
    models = [{"id": "claude-cli", "object": "model", "created": 1700000000, "owned_by": "local"}]
    if GEMINI_API_KEY:
        for m in GEMINI_MODELS:
            models.append({"id": m, "object": "model", "created": 1700000000, "owned_by": "google"})
    return {"object": "list", "data": models}


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "default_model": DEFAULT_MODEL,
        "fallback_chain": GEMINI_FALLBACK_CHAIN,
        "backends": {
            "gemini": "available" if GEMINI_API_KEY else "no key",
            "claude-cli": "available",
        },
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Multi-Backend AI Proxy  (Gemini-first + Claude CLI fallback)")
    print("=" * 60)
    print(f"  Base URL     : http://localhost:8000")
    print(f"  API Key      : {API_KEY}")
    print(f"  Default Model: {DEFAULT_MODEL}")
    print()
    print("  Fallback chain (on quota exhaustion):")
    for i, m in enumerate(GEMINI_FALLBACK_CHAIN):
        arrow = "→" if i < len(GEMINI_FALLBACK_CHAIN) - 1 else "(final)"
        print(f"    {m} {arrow}")
    print()
    print("  Gemini API key:", "set" if GEMINI_API_KEY else "MISSING — add GEMINI_API_KEY to .env")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
