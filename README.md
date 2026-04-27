# mcp-ai-proxy — Setup Guide

Local HTTP server that mimics the Anthropic and OpenAI Chat APIs.
Backend: Claude CLI — no Anthropic API key required.

---

## Prerequisites

Install these on the target machine before anything else.

### 1. Claude CLI

```bash
npm install -g @anthropic-ai/claude-code
```

Verify:
```bash
claude --version
```

Authenticate (one-time, opens browser):
```bash
claude
```

Complete the login flow. Once done, test it works:
```bash
claude -p "hello"
```

### 2. Python 3.10+

```bash
python3 --version
```

If missing, install via Homebrew (macOS):
```bash
brew install python
```

### 3. Node.js 18+ (for OpenClaw)

```bash
node --version
```

If missing:
```bash
brew install node
```

---

## Step 1 — Clone and Install

```bash
git clone <your-repo-url> mcp-ai-proxy
cd mcp-ai-proxy
pip3 install -r requirements.txt
```

---

## Step 2 — Start the API Server

```bash
python3 api_server.py
```

On first run it prints:

```
============================================================
  Claude CLI API Proxy  (Anthropic + OpenAI/Ollama format)
============================================================
  Base URL : http://localhost:8000
  API Key  : sk-local-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
============================================================
```

**Save the API Key** — you will need it to configure OpenClaw.

The key is also saved to `.env` as `OUR_API_KEY` and reused on every restart.

To run in background:
```bash
python3 api_server.py &
```

---

## Step 3 — Validate the Server

Run each check in order. All must pass before moving on.

### Health check
```bash
curl http://localhost:8000/health
```
Expected: `{"status":"ok","backend":"claude-cli"}`

### Models list
```bash
source .env
curl http://localhost:8000/v1/models -H "Authorization: Bearer $OUR_API_KEY"
```
Expected: `{"object":"list","data":[{"id":"claude-cli",...}]}`

### Anthropic format (no streaming)
```bash
source .env && KEY=$OUR_API_KEY
curl -s -X POST http://localhost:8000/v1/messages -H "Content-Type: application/json" -H "x-api-key: $KEY" -d '{"model":"claude-cli","messages":[{"role":"user","content":"Say: validation OK"}],"stream":false}'
```
Expected: JSON with `"role":"assistant"` and `"text":"validation OK"` in content.

### Anthropic format (streaming)
```bash
source .env && KEY=$OUR_API_KEY
curl -sN -X POST http://localhost:8000/v1/messages -H "Content-Type: application/json" -H "x-api-key: $KEY" -d '{"model":"claude-cli","messages":[{"role":"user","content":"Say: streaming OK"}],"stream":true}'
```
Expected: SSE events starting with `event: message_start`, ending with `event: message_stop`.

### OpenAI / ollama format (streaming)
```bash
source .env && KEY=$OUR_API_KEY
curl -sN -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -H "Authorization: Bearer $KEY" -d '{"model":"claude-cli","messages":[{"role":"user","content":"Say: openai format OK"}],"stream":true}'
```
Expected: `data: {...}` chunks ending with `data: [DONE]`.

---

## Step 4 — Install OpenClaw

```bash
npm install -g openclaw
openclaw --version
```

---

## Step 5 — Configure OpenClaw

```bash
source .env

openclaw onboard \
  --auth-choice custom-api-key \
  --custom-base-url "http://localhost:8000/v1" \
  --custom-api-key "$OUR_API_KEY" \
  --custom-compatibility openai \
  --custom-model-id "claude-cli" \
  --custom-provider-id "claude-local" \
  --non-interactive \
  --accept-risk \
  --skip-health \
  --skip-channels \
  --skip-skills \
  --skip-search \
  --skip-ui
```

### Increase context window (prevents compaction delays)

Edit `~/.openclaw/openclaw.json` — find both `claude-local` and `custom-localhost-8000` provider entries and set:

```json
"contextWindow": 100000,
"maxTokens": 8192
```

---

## Step 6 — Install Gateway as a Service

```bash
openclaw gateway install
```

### Disable bonjour plugin (prevents crash loop on macOS)

Edit `~/Library/LaunchAgents/ai.openclaw.gateway.plist`.
Inside the `EnvironmentVariables` dict, add:

```xml
<key>OPENCLAW_DISABLE_BONJOUR</key>
<string>1</string>
```

Reload the service:
```bash
launchctl unload ~/Library/LaunchAgents/ai.openclaw.gateway.plist
launchctl load ~/Library/LaunchAgents/ai.openclaw.gateway.plist
```

Verify it stays up after 35 seconds:
```bash
sleep 35 && openclaw gateway status
```
Expected: `Connectivity probe: ok`

---

## Step 7 — Test End-to-End via OpenClaw

```bash
openclaw infer model run \
  --model claude-local/claude-cli \
  --prompt "Say: openclaw works"
```

Expected output: `openclaw works`

---

## Step 8 — Open the Dashboard

```bash
openclaw dashboard
```

Opens `http://127.0.0.1:18789/__openclaw__/canvas/` in your browser.

If the gateway is not running:
```bash
OPENCLAW_DISABLE_BONJOUR=1 openclaw gateway run
```

Keep that terminal open while using the dashboard.

---

## API Endpoints Reference

| Endpoint | Format | Use with |
|---|---|---|
| `POST /v1/messages` | Anthropic (SSE) | OpenClaw `anthropic-messages`, any Anthropic client |
| `POST /v1/chat/completions` | OpenAI (SSE) | OpenClaw `openai`, ollama clients, LM Studio, etc. |
| `GET /v1/models` | OpenAI | Any client model listing |
| `GET /health` | — | Liveness check |

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `address already in use` on port 8000 | Old server still running | `pkill -f api_server.py` then restart |
| `Invalid HTTP request received` | Shell split multi-line curl | Set `KEY=$OUR_API_KEY` first, use single-line curl |
| OpenClaw chat no response | Gateway crashed (bonjour) | Add `OPENCLAW_DISABLE_BONJOUR=1` to plist, reload service |
| `low context window` warning | `contextWindow` too low | Set `contextWindow: 100000` in `~/.openclaw/openclaw.json` |
| Dashboard shows `read-only` | Gateway token mismatch | Kill gateway, restart with `OPENCLAW_DISABLE_BONJOUR=1 openclaw gateway run` |
| Slow first response | Claude CLI cold start | Normal — 5-15s per turn |

---

## Files

```
mcp-ai-proxy/
├── api_server.py      # FastAPI proxy server
├── requirements.txt   # Python dependencies
├── README.md          # This file
├── .env               # Auto-generated API key (git-ignored)
└── debug.log          # Request/response debug log (git-ignored)
```

### .gitignore

Create this file to avoid committing secrets:

```
.env
debug.log
__pycache__/
*.pyc
```
