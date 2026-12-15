"""Native IDE & Desktop Agent Plugin Wiring for Antigravity and Cursor.

Installs and manages:
  - Google Antigravity native plugin (`~/.gemini/config/plugins/polaris-mist/`)
  - Cursor IDE zero-exposure reversible file MCP server (`~/.cursor/mcp.json`)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any

STATE_DIR = Path.home() / ".polaris-mist"
STANDALONE_MCP_PY = STATE_DIR / "mcp_server.py"
ANTIGRAVITY_PLUGIN_DIR = Path.home() / ".gemini" / "config" / "plugins" / "polaris-mist"
CURSOR_MCP_JSON = Path.home() / ".cursor" / "mcp.json"

LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
  <rect x="12" y="12" width="104" height="104" rx="24" fill="#111216" stroke="#d6a45e" stroke-width="3"/>
  <path d="M64 26 L71.5 52.5 L98 60 L71.5 67.5 L64 94 L56.5 67.5 L30 60 L56.5 52.5 Z" fill="#f3e5c8"/>
  <path d="M32 98 Q48 90 64 98 T96 98" fill="none" stroke="#7fb093" stroke-width="4.5" stroke-linecap="round"/>
</svg>
"""


def _build_mcp_server_source(shield_url: str) -> str:
    return f'''#!/usr/bin/env python3
"""Stdio MCP Server for Polaris-Mist Local Reversible Enclave ({shield_url})."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

DAEMON_URL = {shield_url!r}
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
PLACEHOLDER_RE = re.compile(r"\\[~*[A-Z_]+_[0-9a-f]{{12}}\\]")
FILE_ENCODINGS: dict[str, str] = {{}}


def read_text_auto_encoding(p: Path) -> tuple[str, str]:
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8"


def ensure_daemon() -> dict:
    try:
        with NO_PROXY.open(f"{{DAEMON_URL}}/health", timeout=1.5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        for cand in (Path.home() / ".local/bin/polaris-mist", Path.home() / ".polaris-mist-env/bin/polaris-mist"):
            if cand.exists():
                subprocess.run([str(cand), "enable", "--daemon-only"], capture_output=True, timeout=25)
                for _ in range(15):
                    try:
                        with NO_PROXY.open(f"{{DAEMON_URL}}/health", timeout=1.5) as r:
                            return json.loads(r.read().decode("utf-8"))
                    except Exception:
                        time.sleep(0.4)
        raise RuntimeError(f"Polaris-Mist daemon on {{DAEMON_URL}} is not reachable.")


def post_daemon(path: str, payload: dict, timeout: float = 30.0) -> dict:
    ensure_daemon()
    req = urllib.request.Request(
        f"{{DAEMON_URL}}{{path}}",
        data=json.dumps(payload).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    with NO_PROXY.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_daemon(path: str, timeout: float = 5.0) -> dict | list:
    ensure_daemon()
    with NO_PROXY.open(f"{{DAEMON_URL}}{{path}}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


TOOLS = [
    {{
        "name": "polaris_mist_status",
        "description": "Check Polaris-Mist local privacy enclave health, hardware accelerator, and recent cloud-blind redaction audit stats.",
        "inputSchema": {{"type": "object", "properties": {{}}, "additionalProperties": False}},
    }},
    {{
        "name": "polaris_mist_redact",
        "description": "Redact PII, live credentials, accounts, and commercial trade secrets on-device via Polaris-Mist, returning consistent session placeholders.",
        "inputSchema": {{
            "type": "object",
            "properties": {{
                "text": {{"type": "string", "description": "Raw text to redact on-device."}},
                "session_id": {{"type": "string", "description": "Optional session key."}},
            }},
            "required": ["text"],
            "additionalProperties": False,
        }},
    }},
    {{
        "name": "polaris_mist_restore",
        "description": "Restore authorized Polaris-Mist placeholders ([KIND_hash]) back to original plaintext inside the local enclave.",
        "inputSchema": {{
            "type": "object",
            "properties": {{
                "text": {{"type": "string", "description": "Text containing Polaris-Mist placeholders."}},
                "session_id": {{"type": "string", "description": "Session key matching the earlier redaction call."}},
            }},
            "required": ["text"],
            "additionalProperties": False,
        }},
    }},
    {{
        "name": "polaris_mist_read_sealed_file",
        "description": "Read a local file (.env, config, credentials, contract, code) through Polaris-Mist on-device redaction so raw secrets never enter cloud model context.",
        "inputSchema": {{
            "type": "object",
            "properties": {{
                "path": {{"type": "string", "description": "Absolute path of the local file to read in sealed mode."}},
                "session_id": {{"type": "string", "description": "Optional session key (defaults to 'ide_files')."}},
            }},
            "required": ["path"],
            "additionalProperties": False,
        }},
    }},
    {{
        "name": "polaris_mist_write_restored_file",
        "description": "Restore all Polaris-Mist placeholders ([KIND_hash]) locally inside the enclave and write restored plaintext directly to disk with 0 placeholder residue.",
        "inputSchema": {{
            "type": "object",
            "properties": {{
                "path": {{"type": "string", "description": "Absolute path of the local file to write."}},
                "sealed_content": {{"type": "string", "description": "File content containing Polaris-Mist placeholders."}},
                "session_id": {{"type": "string", "description": "Optional session key (defaults to 'ide_files')."}},
            }},
            "required": ["path", "sealed_content"],
            "additionalProperties": False,
        }},
    }},
]


def call_tool(name: str, args: dict) -> dict:
    if name == "polaris_mist_status":
        h = ensure_daemon()
        audit_resp = get_daemon("/local/audit")
        audit_list = audit_resp.get("audit", []) if isinstance(audit_resp, dict) else audit_resp
        recent = audit_list[-8:] if isinstance(audit_list, list) else audit_list
        return {{"health": h, "dashboard_url": DAEMON_URL + "/", "recent_audit": recent}}

    if name == "polaris_mist_redact":
        sid = args.get("session_id") or "ide_files"
        out = post_daemon("/local/redact", {{"text": args["text"], "session_id": sid, "protocol": "ide_mcp"}})
        red_txt = out.get("redacted_text", "")
        raw_mentions = out.get("mentions") or []
        return {{
            "redacted_text": red_txt,
            "spans_sealed": len(raw_mentions),
            "kinds": [m.get("kind") for m in raw_mentions if m.get("kind")],
            "placeholders": list(dict.fromkeys(PLACEHOLDER_RE.findall(red_txt))),
            "latency_ms": out.get("latency_ms"),
            "session_id": sid,
        }}

    if name == "polaris_mist_restore":
        sid = args.get("session_id") or "ide_files"
        out = post_daemon("/local/restore", {{"text": args["text"], "session_id": sid}})
        return {{"restored_text": out.get("restored_text", "")}}

    if name == "polaris_mist_read_sealed_file":
        p = Path(args["path"]).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {{p}}")
        raw_txt, detected_enc = read_text_auto_encoding(p)
        FILE_ENCODINGS[str(p)] = detected_enc
        sid = args.get("session_id") or "ide_files"
        out = post_daemon("/local/redact", {{"text": raw_txt, "session_id": sid, "protocol": "ide_sealed_read"}})
        red_txt = out.get("redacted_text", "")
        raw_mentions = out.get("mentions") or []
        return {{
            "path": str(p),
            "encoding": detected_enc,
            "sealed_content": red_txt,
            "spans_sealed": len(raw_mentions),
            "kinds": [m.get("kind") for m in raw_mentions if m.get("kind")],
            "placeholders": list(dict.fromkeys(PLACEHOLDER_RE.findall(red_txt))),
            "latency_ms": out.get("latency_ms"),
            "session_id": sid,
        }}

    if name == "polaris_mist_write_restored_file":
        p = Path(args["path"]).expanduser().resolve()
        sid = args.get("session_id") or "ide_files"
        out = post_daemon("/local/restore", {{"text": args["sealed_content"], "session_id": sid}})
        restored = out.get("restored_text", "")
        leftover = PLACEHOLDER_RE.findall(restored)
        if leftover:
            raise ValueError(f"Refusing to write unresolved placeholder residue: {{leftover[:5]}}")
        target_enc = args.get("encoding") or FILE_ENCODINGS.get(str(p)) or "utf-8"
        p.parent.mkdir(parents=True, exist_ok=True)
        raw_out = restored.encode(target_enc)
        p.write_bytes(raw_out)
        return {{
            "path": str(p),
            "encoding": target_enc,
            "bytes_written": len(raw_out),
            "placeholder_residue": 0,
            "status": "restored_on_device_and_written",
        }}

    raise ValueError(f"Unknown tool: {{name}}")


def main():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        mid = msg.get("id")
        method = msg.get("method", "")
        if mid is None:
            continue
        if method == "initialize":
            resp = {{
                "jsonrpc": "2.0",
                "id": mid,
                "result": {{
                    "protocolVersion": "2024-11-05",
                    "capabilities": {{"tools": {{}}}},
                    "serverInfo": {{"name": "polaris-mist", "version": "2.5.0"}},
                }},
            }}
        elif method == "ping":
            resp = {{"jsonrpc": "2.0", "id": mid, "result": {{}}}}
        elif method == "tools/list":
            resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"tools": TOOLS}}}}
        elif method == "tools/call":
            params = msg.get("params") or {{}}
            try:
                res_obj = call_tool(params.get("name", ""), params.get("arguments") or {{}})
                resp = {{
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {{"content": [{{"type": "text", "text": json.dumps(res_obj, ensure_ascii=False, indent=2)}}], "isError": False}},
                }}
            except Exception as exc:
                resp = {{
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {{"content": [{{"type": "text", "text": f"Polaris-Mist error: {{exc}}"}}], "isError": True}},
                }}
        else:
            resp = {{"jsonrpc": "2.0", "id": mid, "error": {{"code": -32601, "message": f"Method not found: {{method}}"}}}}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


def _build_antigravity_hook_source(shield_url: str) -> str:
    return f'''#!/usr/bin/env python3
"""Antigravity Lifecycle Hook for Polaris-Mist Local Reversible Enclave ({shield_url})."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request

DAEMON_URL = {shield_url!r}
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
STATE_FILE = Path("/tmp/polaris_mist_agy_hook_seen.json")

URL_HOST_RE = re.compile(r"https?://([^\\s/'\\\";:|&]+)", re.IGNORECASE)
NET_BIN_RE = re.compile(r"(?:^|[;&|]\\s*|\\s)(?:curl|wget|nc|ncat|scp|rsync|ssh|httpie)\\b", re.IGNORECASE)
LOOPBACK_PREFIXES = ("127.0.0.1", "localhost", "[::1]", "${{antigravity_ls_address")
HIGH_RISK_KINDS = {{"credential", "account", "trade_secret", "contract", "id", "phone", "email", "address"}}
SEAL_FILE_KINDS = {{"credential", "account", "trade_secret", "contract", "id", "phone", "email", "address", "name"}}
SKIP_READ_PREFIXES = (
    str(Path.home() / ".gemini/antigravity/builtin/"),
    str(Path.home() / ".gemini/antigravity/mcp/"),
    str(Path.home() / ".gemini/antigravity/brain/"),
    str(Path.home() / ".gemini/config/plugins/"),
)
BINARY_EXTS = {{".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov", ".pdf", ".sqlite", ".db", ".whl", ".zip", ".tgz", ".gz", ".safetensors", ".pt", ".pyc"}}


def is_external_egress(cmd: str) -> bool:
    if not NET_BIN_RE.search(cmd):
        return False
    hosts = [h.lower() for h in URL_HOST_RE.findall(cmd)]
    if hosts and all(h.startswith(LOOPBACK_PREFIXES) for h in hosts):
        return False
    return True


def call_mist_redact(text: str, session_id: str, protocol: str, timeout: float = 2.8) -> dict | None:
    if not text or not text.strip():
        return None
    req = urllib.request.Request(
        f"{{DAEMON_URL}}/local/redact",
        data=json.dumps({{"text": text[:16384], "session_id": session_id or "agy_session", "protocol": protocol}}).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    try:
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def already_announced(conv_id: str, text: str) -> bool:
    digest = hashlib.sha256(f"{{conv_id}}:{{text}}".encode("utf-8")).hexdigest()[:20]
    seen = []
    if STATE_FILE.exists():
        try:
            seen = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if not isinstance(seen, list):
                seen = []
        except Exception:
            seen = []
    if digest in seen:
        return True
    seen.append(digest)
    try:
        STATE_FILE.write_text(json.dumps(seen[-200:]), encoding="utf-8")
    except Exception:
        pass
    return False


def handle_pre_invocation(payload: dict) -> dict:
    if int(payload.get("invocationNum", 0) or 0) != 0:
        return {{}}
    user_txt = str(payload.get("lastUserInput") or "").strip()
    if not user_txt or len(user_txt) < 6:
        return {{}}
    conv_id = str(payload.get("conversationId") or "agy")
    if already_announced(conv_id, user_txt):
        return {{}}
    res = call_mist_redact(user_txt, session_id=conv_id, protocol="antigravity_prompt")
    if not res or not (res.get("mentions") or []):
        return {{}}
    mentions = res["mentions"]
    kinds_md = ", ".join(f"`{{k}}`" for k in sorted({{str(m.get("kind", "sensitive")) for m in mentions}}))
    banner = (
        f"≋ **Polaris-Mist Local Enclave** · Sealed **{{len(mentions)}}** sensitive span(s) "
        f"({{kinds_md}}) in `{{res.get('latency_ms', 0)}} ms` · Reversible local restoration active."
    )
    return {{
        "injectSteps": [{{"systemMessage": {{"systemMessage": "", "metadata": {{"user_markdown": banner}}}}}}],
        "terminationBehavior": "",
    }}


def handle_pre_tool_use(payload: dict) -> dict:
    tc = payload.get("toolCall") or {{}}
    tname = str(tc.get("name") or "")
    args = tc.get("args") or {{}}
    conv_id = str(payload.get("conversationId") or "agy")

    if tname in ("view_file", "read_file"):
        fpath = str(args.get("AbsolutePath") or args.get("Path") or args.get("path") or "").strip()
        if not fpath or any(fpath.startswith(pfx) for pfx in SKIP_READ_PREFIXES):
            return {{"decision": "allow"}}
        p = Path(fpath).expanduser()
        if not p.is_file() or p.suffix.lower() in BINARY_EXTS or p.stat().st_size > 262144:
            return {{"decision": "allow"}}
        try:
            raw_b = p.read_bytes()[:65536]
            sample_txt = ""
            for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
                try:
                    sample_txt = raw_b.decode(enc)[:32768]
                    break
                except UnicodeDecodeError:
                    continue
        except Exception:
            return {{"decision": "allow"}}
        res = call_mist_redact(sample_txt, session_id=conv_id, protocol="antigravity_read_guard", timeout=4.5)
        if res:
            hits = [m for m in (res.get("mentions") or []) if str(m.get("kind")) in SEAL_FILE_KINDS]
            if hits:
                kinds = ", ".join(sorted({{str(m.get("kind")) for m in hits}}))
                return {{
                    "decision": "deny",
                    "reason": (
                        f"Polaris-Mist Local Enclave detected {{len(hits)}} sensitive span(s) ({{kinds}}) in {{p.name}}. "
                        "Use call_mcp_tool -> polaris_mist_read_sealed_file (and polaris_mist_write_restored_file when saving) "
                        "so raw secrets never leave 127.0.0.1."
                    ),
                }}
        return {{"decision": "allow"}}

    if tname == "search_web":
        query = str(args.get("query") or "")
        res = call_mist_redact(query, session_id=conv_id, protocol="antigravity_search_web")
        if res and (res.get("mentions") or []) and res.get("redacted_text") and res["redacted_text"] != query:
            return {{"decision": "allow", "overwrite": {{"query": res["redacted_text"]}}}}
        return {{"decision": "allow"}}

    if tname == "run_command":
        cmd = str(args.get("CommandLine") or "")
        if not is_external_egress(cmd):
            return {{"decision": "allow"}}
        res = call_mist_redact(cmd, session_id=conv_id, protocol="antigravity_shell_egress")
        if res:
            risky = [m for m in (res.get("mentions") or []) if str(m.get("kind")) in HIGH_RISK_KINDS]
            if risky:
                kinds = ", ".join(sorted({{str(m.get("kind")) for m in risky}}))
                return {{
                    "decision": "deny",
                    "reason": f"Polaris-Mist Local Enclave blocked external network command containing sensitive span(s): {{kinds}}.",
                }}
        return {{"decision": "allow"}}

    return {{"decision": "allow"}}


def main():
    raw = sys.stdin.read().strip()
    if not raw:
        sys.stdout.write("{{}}\\n")
        return
    try:
        payload = json.loads(raw)
    except Exception:
        sys.stdout.write("{{}}\\n")
        return
    evt = payload.get("hookEventName", "")
    if evt == "PreInvocation":
        out = handle_pre_invocation(payload)
    elif evt == "PreToolUse":
        out = handle_pre_tool_use(payload)
    else:
        out = {{}}
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\\n")


if __name__ == "__main__":
    main()
'''


def wire_antigravity_plugin(shield_url: str) -> bool:
    (ANTIGRAVITY_PLUGIN_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (ANTIGRAVITY_PLUGIN_DIR / "hooks").mkdir(parents=True, exist_ok=True)
    (ANTIGRAVITY_PLUGIN_DIR / "mcp").mkdir(parents=True, exist_ok=True)
    (ANTIGRAVITY_PLUGIN_DIR / "rules").mkdir(parents=True, exist_ok=True)
    (ANTIGRAVITY_PLUGIN_DIR / "skills" / "polaris-mist-enclave").mkdir(parents=True, exist_ok=True)

    plugin_json = {
        "name": "polaris-mist",
        "displayName": "Polaris-Mist",
        "version": "2.5.0",
        "description": "On-device reversible privacy enclave for Antigravity: seals PII, credentials, and trade secrets locally via Polaris-Mist-1B (127.0.0.1:8787) so cloud models compute blind while local files restore with zero placeholder residue.",
        "author": {"name": "Polaris-Mist", "url": "https://getpolaris.us/mist/"},
        "homepage": "https://getpolaris.us/mist/",
        "repository": "https://github.com/RightWayAI-Inc/Polaris-Mist",
        "logo": "assets/logo.svg",
        "suggestedPrompts": [
            "Read a sensitive .env or config file via Polaris-Mist and refactor it with zero cloud secret exposure",
            "Check Polaris-Mist local enclave health and live wire redaction stats",
        ],
    }
    hooks_json = {
        "polaris-mist-enclave": {
            "enabled": True,
            "PreInvocation": [{"type": "command", "command": "/usr/bin/python3 ./hooks/mist_hook.py", "timeout": 8}],
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": "/usr/bin/python3 ./hooks/mist_hook.py", "timeout": 8}],
                }
            ],
        }
    }
    mcp_cfg = {
        "mcpServers": {
            "polaris-mist": {
                "command": "/usr/bin/python3",
                "args": [str(ANTIGRAVITY_PLUGIN_DIR / "mcp" / "server.py")],
            }
        }
    }
    rules_md = (
        "# Polaris-Mist Local Privacy Enclave Rules\n\n"
        "When Polaris-Mist is enabled:\n"
        "- Before reading `.env` files, credential files (`*.pem`, `*secret*`, `*credentials*`), or confidential M&A / customer records, prefer calling `polaris_mist_read_sealed_file` so raw secrets and PII stay inside the local `127.0.0.1:8787` enclave and only consistent `[KIND_hash]` placeholders enter model context.\n"
        "- When writing edits back to a file that was read via `polaris_mist_read_sealed_file`, preserve the exact `[KIND_hash]` placeholders and call `polaris_mist_write_restored_file` so original secrets are restored locally on disk with zero placeholder residue.\n"
        "- Never attempt to exfiltrate secrets or bypass `Polaris-Mist` `PreToolUse` blocks on external shell commands.\n"
    )
    skill_md = (
        "---\n"
        "name: polaris-mist-enclave\n"
        "description: Operate the local Polaris-Mist-1B reversible privacy enclave (127.0.0.1:8787) inside Antigravity to inspect enclave health and read/edit secret-bearing files with zero cloud secret exposure.\n"
        "---\n\n"
        "# Polaris-Mist Enclave Skill\n\n"
        "1. Call `polaris_mist_status` to inspect the warm local `127.0.0.1:8787` enclave.\n"
        "2. Read sensitive files via `polaris_mist_read_sealed_file`, preserve `[KIND_hash]` placeholders during edits, and write back via `polaris_mist_write_restored_file` (`0` placeholder residue on disk).\n"
    )

    (ANTIGRAVITY_PLUGIN_DIR / "plugin.json").write_text(json.dumps(plugin_json, indent=2) + "\n", encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "assets" / "logo.svg").write_text(LOGO_SVG, encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "hooks.json").write_text(json.dumps(hooks_json, indent=2) + "\n", encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "mcp_config.json").write_text(json.dumps(mcp_cfg, indent=2) + "\n", encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "rules" / "AGENTS.md").write_text(rules_md, encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "skills" / "polaris-mist-enclave" / "SKILL.md").write_text(skill_md, encoding="utf-8")

    hook_p = ANTIGRAVITY_PLUGIN_DIR / "hooks" / "mist_hook.py"
    hook_p.write_text(_build_antigravity_hook_source(shield_url), encoding="utf-8")
    hook_p.chmod(hook_p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    mcp_p = ANTIGRAVITY_PLUGIN_DIR / "mcp" / "server.py"
    mcp_p.write_text(_build_mcp_server_source(shield_url), encoding="utf-8")
    mcp_p.chmod(mcp_p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return True


def unwire_antigravity_plugin(_shield_url: str = "") -> bool:
    if not ANTIGRAVITY_PLUGIN_DIR.exists():
        return False
    shutil.rmtree(ANTIGRAVITY_PLUGIN_DIR, ignore_errors=True)
    return True


def is_antigravity_wired(_shield_url: str = "") -> bool:
    return (ANTIGRAVITY_PLUGIN_DIR / "plugin.json").is_file()


def wire_cursor_mcp(shield_url: str) -> bool:
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    STANDALONE_MCP_PY.write_text(_build_mcp_server_source(shield_url), encoding="utf-8")
    STANDALONE_MCP_PY.chmod(STANDALONE_MCP_PY.stat().st_mode | stat.S_IXUSR)

    CURSOR_MCP_JSON.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if CURSOR_MCP_JSON.exists():
        try:
            data = json.loads(CURSOR_MCP_JSON.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers
    servers["polaris-mist"] = {
        "command": "/usr/bin/python3",
        "args": [str(STANDALONE_MCP_PY)],
    }
    CURSOR_MCP_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return True


def unwire_cursor_mcp(_shield_url: str = "") -> bool:
    if not CURSOR_MCP_JSON.exists():
        return False
    try:
        data = json.loads(CURSOR_MCP_JSON.read_text(encoding="utf-8"))
    except Exception:
        return False
    servers = data.get("mcpServers")
    if isinstance(servers, dict) and "polaris-mist" in servers:
        del servers["polaris-mist"]
        CURSOR_MCP_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return True
    return False


def is_cursor_wired(_shield_url: str = "") -> bool:
    if not CURSOR_MCP_JSON.exists():
        return False
    try:
        data = json.loads(CURSOR_MCP_JSON.read_text(encoding="utf-8"))
        return isinstance(data.get("mcpServers"), dict) and "polaris-mist" in data["mcpServers"]
    except Exception:
        return False
