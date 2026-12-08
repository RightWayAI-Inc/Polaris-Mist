"""Zero-dependency Stdio MCP Server + MCP App UI (`ui://polaris-mist/shield.html`) for Antigravity.

Provides a native Antigravity Side-Pane auto-redacting prompt composer ("Polaris-Mist 脱敏输入"):
  - Users paste raw sensitive prompts (API keys, contracts, PII, source secrets) into the Side Pane
    and press Cmd/Ctrl+Enter.
  - The app-only tool `app_redact_prompt` (invisible to cloud LLMs) calls `127.0.0.1:8787/local/redact`
    locally and returns `[KIND_12hex]` pseudonymized text to the iframe.
  - The iframe calls `app.sendMessage(...)` to push ONLY the pseudonymized `[KIND_12hex]` text into
    the active conversation — zero red-box errors, zero manual copy-paste, and zero plaintext stored
    in `transcript.jsonl`.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

APP_URI = "ui://polaris-mist/shield.html"
APP_MIME = "text/html;profile=mcp-app"
PLACEHOLDER_RE = re.compile(r"\[~*([A-Z_]+)_[0-9a-f]{12}\]")
SUPPORTED_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")


def _shield_url() -> str:
    env_url = os.environ.get("POLARIS_MIST_SHIELD_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    sessions_file = Path.home() / ".polaris-mist" / "antigravity_sessions.json"
    if sessions_file.is_file():
        try:
            data = json.loads(sessions_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("shield_url"):
                return str(data["shield_url"]).rstrip("/")
        except Exception:
            pass
    return "http://127.0.0.1:8787"


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_app_html() -> str:
    override = os.environ.get("POLARIS_MIST_APP_HTML", "").strip()
    if override and Path(override).is_file():
        return Path(override).read_text(encoding="utf-8")
    here = Path(__file__).with_name("antigravity_app.html")
    if here.is_file():
        return here.read_text(encoding="utf-8")
    return "<html><body>Missing antigravity_app.html</body></html>"


def _tools_manifest() -> list[dict[str, Any]]:
    pane_meta = {
        "ui/resourceUri": APP_URI,
        "ui": {
            "resourceUri": APP_URI,
            "visibility": ["model", "app"],
        },
        "com.google.antigravity/ui": {
            "entrypoints": [
                {"type": "aux_pane", "title": "Polaris-Mist 脱敏输入"},
                {"type": "global", "title": "Polaris-Mist 脱敏面板"},
            ]
        },
    }
    app_only_meta = {
        "ui": {
            "visibility": ["app"],
        }
    }
    return [
        {
            "name": "open_privacy_box",
            "title": "Polaris-Mist 脱敏输入",
            "description": (
                "Open the Polaris-Mist Privacy Shield side-pane input box so the user can paste "
                "sensitive prompts (API keys, credentials, contracts, PII) and automatically redact "
                "them into [KIND_12hex] placeholders before sending to the conversation."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "initial_text": {
                        "type": "string",
                        "description": "Optional draft text to pre-fill in the composer.",
                    }
                },
                "additionalProperties": False,
            },
            "_meta": pane_meta,
        },
        {
            "name": "app_get_status",
            "title": "Check local Polaris-Mist daemon status",
            "description": "App-only health check and background weight warmup.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            "_meta": app_only_meta,
        },
        {
            "name": "app_redact_prompt",
            "title": "Locally redact prompt before sending",
            "description": "App-only local redaction via 127.0.0.1:8787/local/redact.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
            "_meta": app_only_meta,
        },
        {
            "name": "app_restore_text",
            "title": "Locally restore [KIND_12hex] placeholders",
            "description": "App-only local rehydration via 127.0.0.1:8787/local/restore.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
            "_meta": app_only_meta,
        },
    ]


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    base = _shield_url()

    if name == "open_privacy_box":
        try:
            _http_json("POST", f"{base}/local/warmup", {}, timeout=1.5)
        except Exception:
            pass
        init_txt = str(args.get("initial_text") or "")
        return {
            "content": [
                {
                    "type": "text",
                    "text": "Polaris-Mist 脱敏输入面板已打开。用户可直接在右侧面板粘贴敏感指令并按 Cmd/Ctrl+Enter 自动脱敏发送。",
                }
            ],
            "structuredContent": {"initial_text": init_txt},
        }

    if name == "app_get_status":
        try:
            h = _http_json("GET", f"{base}/health", None, timeout=2.0)
            try:
                _http_json("POST", f"{base}/local/warmup", {}, timeout=1.0)
            except Exception:
                pass
            return {
                "content": [{"type": "text", "text": "online"}],
                "structuredContent": {
                    "online": True,
                    "shield_url": base,
                    "model": h.get("model", "RightWayAI/Polaris-Mist"),
                    "device": h.get("device", "mps"),
                    "total_spans_redacted": h.get("total_spans_redacted", 0),
                },
            }
        except Exception:
            return {
                "content": [{"type": "text", "text": "offline"}],
                "structuredContent": {"online": False, "shield_url": base},
            }

    if name == "app_redact_prompt":
        raw_text = str(args.get("text") or "")
        if not raw_text.strip():
            return {
                "content": [{"type": "text", "text": "empty"}],
                "structuredContent": {"redacted_text": "", "mappings": [], "latency_ms": 0},
            }
        try:
            red = _http_json(
                "POST",
                f"{base}/local/redact",
                {
                    "text": raw_text,
                    "session_id": "agy_sidepane",
                    "protocol": "antigravity_sidepane",
                },
                timeout=65.0,
            )
        except Exception as exc:
            return {
                "content": [{"type": "text", "text": "error"}],
                "structuredContent": {
                    "error": f"本地 Polaris-Mist 引擎未响应 ({base}): {exc}。请先在终端运行 polaris-mist enable"
                },
            }

        redacted_text = str(red.get("redacted_text") or raw_text)
        seen_tokens: list[tuple[str, str]] = []
        seen_set: set[str] = set()
        for m in PLACEHOLDER_RE.finditer(redacted_text):
            tok = m.group(0)
            kind = m.group(1).lower()
            if not tok.startswith("[~") and tok not in seen_set:
                seen_set.add(tok)
                seen_tokens.append((tok, kind))

        mappings: list[dict[str, str]] = []
        for tok, kind in seen_tokens:
            quote = tok
            try:
                res = _http_json(
                    "POST",
                    f"{base}/local/restore",
                    {"text": tok, "session_id": "agy_sidepane", "sink": "INTERNAL_AUTHORIZED"},
                    timeout=3.0,
                )
                quote = str(res.get("restored_text") or tok)
            except Exception:
                pass
            mappings.append({"token": tok, "kind": kind, "quote": quote})

        return {
            "content": [{"type": "text", "text": f"Redacted {len(mappings)} span(s) locally."}],
            "structuredContent": {
                "redacted_text": redacted_text,
                "mappings": mappings,
                "latency_ms": red.get("latency_ms", 0),
            },
        }

    if name == "app_restore_text":
        raw_text = str(args.get("text") or "")
        tokens_before = PLACEHOLDER_RE.findall(raw_text)
        try:
            res = _http_json(
                "POST",
                f"{base}/local/restore",
                {"text": raw_text, "session_id": "agy_sidepane", "sink": "INTERNAL_AUTHORIZED"},
                timeout=10.0,
            )
            restored = str(res.get("restored_text") or raw_text)
            tokens_after = PLACEHOLDER_RE.findall(restored)
            restored_count = max(0, len(tokens_before) - len(tokens_after))
            if restored != raw_text and restored_count == 0:
                restored_count = 1
            return {
                "content": [{"type": "text", "text": f"Restored {restored_count} placeholder(s)."}],
                "structuredContent": {
                    "restored_text": restored,
                    "restored_count": restored_count,
                },
            }
        except Exception as exc:
            return {
                "content": [{"type": "text", "text": "error"}],
                "structuredContent": {"error": f"本地还原失败: {exc}"},
            }

    return {
        "isError": True,
        "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
    }


def _handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no `id` and must not emit a response.
    if req_id is None:
        return None

    if method == "initialize":
        client_proto = str(params.get("protocolVersion") or "2025-03-26")
        proto = client_proto if client_proto in SUPPORTED_PROTOCOLS else "2025-03-26"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "polaris-mist-shield",
                    "version": "2.4.1",
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _tools_manifest()}}

    if method == "tools/call":
        t_name = str(params.get("name") or "")
        t_args = dict(params.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": req_id, "result": _call_tool(t_name, t_args)}

    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {
                        "uri": APP_URI,
                        "name": "Polaris-Mist 脱敏输入",
                        "description": "Side-pane auto-redacting prompt composer and local placeholder restorer",
                        "mimeType": APP_MIME,
                        "_meta": {"ui": {"prefersBorder": False}},
                    }
                ]
            },
        }

    if method == "resources/templates/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resourceTemplates": []}}

    if method == "resources/read":
        uri = str(params.get("uri") or "")
        if uri != APP_URI:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "contents": [
                    {
                        "uri": APP_URI,
                        "mimeType": APP_MIME,
                        "text": _load_app_html(),
                    }
                ]
            },
        }

    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer

    while True:
        line = stdin_buf.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        use_framing = False
        if stripped.lower().startswith(b"content-length:"):
            use_framing = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin_buf.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw_body = stdin_buf.read(length)
        else:
            raw_body = stripped

        try:
            msg = json.loads(raw_body.decode("utf-8"))
        except Exception:
            continue

        if isinstance(msg, list):
            responses = [r for item in msg if isinstance(item, dict) for r in [_handle_rpc(item)] if r is not None]
            out_obj: Any = responses if responses else None
        elif isinstance(msg, dict):
            out_obj = _handle_rpc(msg)
        else:
            out_obj = None

        if out_obj is not None:
            payload = json.dumps(out_obj, ensure_ascii=False).encode("utf-8")
            if use_framing:
                stdout_buf.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
            else:
                stdout_buf.write(payload + b"\n")
            stdout_buf.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
