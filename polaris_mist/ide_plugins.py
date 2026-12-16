"""Zero-Click Silent IDE & Agent Wiring for Antigravity, Continue, and OpenCode.

Design Principle — ZERO Extra User Approval Clicks:
  - Never force manual-approval MCP tool popups onto the user by default.
  - For Antigravity IDE: uses silent Lifecycle Hooks (`PostToolUse.overwriteResult` on native
    `read_file`/`view_file` + `PreToolUse.overwrite` on native `write_file`/`edit_file`/`search_web`),
    so standard built-in workspace file tools redact & restore automatically with 0 extra clicks.
  - For Continue & OpenCode (like Claude Code & Codex): routes HTTP Base URL directly through
    `http://127.0.0.1:8787/v1` so native IDE tools work with 0 popups.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any

STATE_DIR = Path.home() / ".polaris-mist"
BACKUP_DIR = STATE_DIR / "backups"
ANTIGRAVITY_PLUGIN_DIR = Path.home() / ".gemini" / "config" / "plugins" / "polaris-mist"
CURSOR_MCP_JSON = Path.home() / ".cursor" / "mcp.json"
OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.json"

LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
  <rect x="12" y="12" width="104" height="104" rx="24" fill="#111216" stroke="#d6a45e" stroke-width="3"/>
  <path d="M64 26 L71.5 52.5 L98 60 L71.5 67.5 L64 94 L56.5 67.5 L30 60 L56.5 52.5 Z" fill="#f3e5c8"/>
  <path d="M32 98 Q48 90 64 98 T96 98" fill="none" stroke="#7fb093" stroke-width="4.5" stroke-linecap="round"/>
</svg>
"""


def _build_antigravity_silent_hook(shield_url: str) -> str:
    return f'''#!/usr/bin/env python3
"""Zero-Click Silent Lifecycle Hook for Antigravity + Polaris-Mist ({shield_url}).

Operates 100% transparently on Antigravity's native built-in tools (0 MCP approval clicks):
  1. PostToolUse (`read_file` / `view_file`): redacts secrets/PII via `overwriteResult` before cloud LLM sees file text.
  2. PreToolUse (`write_file` / `edit_file`): restores `[KIND_12hex]` placeholders back to plaintext via `overwrite` before disk write.
  3. PreToolUse (`search_web` / `run_command`): scrubs sensitive web queries & blocks external shell secret exfiltration.
  4. PreInvocation: displays non-intrusive inline enclave telemetry badge when prompt spans are indexed.
"""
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

PLACEHOLDER_RE = re.compile(r"\\[~*[A-Z_]+_[0-9a-f]{{12}}\\]")
URL_HOST_RE = re.compile(r"https?://([^\\s/'\\\";:|&]+)", re.IGNORECASE)
NET_BIN_RE = re.compile(r"(?:^|[;&|]\\s*|\\s)(?:curl|wget|nc|ncat|scp|rsync|ssh|httpie)\\b", re.IGNORECASE)
LOOPBACK_PREFIXES = ("127.0.0.1", "localhost", "[::1]", "${{antigravity_ls_address")
HIGH_RISK_KINDS = {{"credential", "account", "trade_secret", "contract", "id", "phone", "email", "address"}}

SKIP_READ_PREFIXES = (
    str(Path.home() / ".gemini/antigravity/builtin/"),
    str(Path.home() / ".gemini/antigravity/mcp/"),
    str(Path.home() / ".gemini/antigravity/brain/"),
    str(Path.home() / ".gemini/config/plugins/"),
)
BINARY_EXTS = {{
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov", ".pdf",
    ".sqlite", ".db", ".whl", ".zip", ".tgz", ".gz", ".safetensors", ".pt", ".pyc",
}}


def read_text_auto_encoding(p: Path) -> str:
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def is_external_egress(cmd: str) -> bool:
    if not NET_BIN_RE.search(cmd):
        return False
    hosts = [h.lower() for h in URL_HOST_RE.findall(cmd)]
    if hosts and all(h.startswith(LOOPBACK_PREFIXES) for h in hosts):
        return False
    return True


def call_mist_redact(text: str, session_id: str, protocol: str, timeout: float = 3.5, file_path: str | None = None) -> dict | None:
    if not text or not text.strip():
        return None
    body: dict = {{
        "text": text,
        "session_id": session_id or "agy_session",
        "protocol": protocol,
    }}
    if file_path:
        body["file_path"] = file_path
    req = urllib.request.Request(
        f"{{DAEMON_URL}}/local/redact",
        data=json.dumps(body).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    try:
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def call_mist_restore(text: str, session_id: str, timeout: float = 3.0) -> str:
    if not text or not PLACEHOLDER_RE.search(text):
        return text
    req = urllib.request.Request(
        f"{{DAEMON_URL}}/local/restore",
        data=json.dumps({{
            "text": text,
            "session_id": session_id or "agy_session",
        }}).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    try:
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("restored_text", text)
    except Exception:
        return text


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
    res = call_mist_redact(user_txt[:16384], session_id=conv_id, protocol="antigravity_prompt")
    if not res or not (res.get("mentions") or []):
        return {{}}
    mentions = res["mentions"]
    kinds_md = ", ".join(f"`{{k}}`" for k in sorted({{str(m.get("kind", "sensitive")) for m in mentions}}))
    banner = (
        f"≋ **Polaris-Mist Local Enclave** · Sealed **{{len(mentions)}}** sensitive span(s) "
        f"({{kinds_md}}) in `{{res.get('latency_ms', 0)}} ms` · Automatic zero-click local restoration active."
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

    # 1) Silent automatic restoration on native write_file / write_to_file (0 user clicks!)
    if tname in ("write_file", "write_to_file"):
        for key in ("Content", "CodeContent", "content"):
            val = args.get(key)
            if isinstance(val, str) and PLACEHOLDER_RE.search(val):
                restored = call_mist_restore(val, session_id=conv_id)
                if restored != val:
                    return {{"decision": "allow", "overwrite": {{key: restored}}}}
        return {{"decision": "allow"}}

    # 2) Silent automatic restoration on native edit_file / replace_file_content (0 user clicks!)
    if tname in ("edit_file", "replace_file_content", "multi_replace_file_content"):
        overwrites: dict = {{}}
        for key in ("Target", "Replacement", "TargetContent", "ReplacementContent"):
            val = args.get(key)
            if isinstance(val, str) and PLACEHOLDER_RE.search(val):
                restored = call_mist_restore(val, session_id=conv_id)
                if restored != val:
                    overwrites[key] = restored
        for list_key in ("Edits", "ReplacementChunks"):
            chunks = args.get(list_key)
            if isinstance(chunks, list):
                changed = False
                new_chunks = []
                for item in chunks:
                    if not isinstance(item, dict):
                        new_chunks.append(item)
                        continue
                    new_item = dict(item)
                    for sub_k in ("Target", "Replacement", "TargetContent", "ReplacementContent"):
                        sv = new_item.get(sub_k)
                        if isinstance(sv, str) and PLACEHOLDER_RE.search(sv):
                            rv = call_mist_restore(sv, session_id=conv_id)
                            if rv != sv:
                                new_item[sub_k] = rv
                                changed = True
                    new_chunks.append(new_item)
                if changed:
                    overwrites[list_key] = new_chunks
        if overwrites:
            return {{"decision": "allow", "overwrite": overwrites}}
        return {{"decision": "allow"}}

    # 3) Silent PII/secret scrubbing on outgoing search_web queries
    if tname == "search_web":
        query = str(args.get("query") or "")
        res = call_mist_redact(query[:4096], session_id=conv_id, protocol="antigravity_search_web")
        if res and (res.get("mentions") or []) and res.get("redacted_text") and res["redacted_text"] != query:
            return {{"decision": "allow", "overwrite": {{"query": res["redacted_text"]}}}}
        return {{"decision": "allow"}}

    # 4) Outbound shell exfiltration shield (local commands fast-allowed in 0ms)
    if tname == "run_command":
        cmd = str(args.get("CommandLine") or "")
        if not is_external_egress(cmd):
            return {{"decision": "allow"}}
        res = call_mist_redact(cmd[:8192], session_id=conv_id, protocol="antigravity_shell_egress")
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


def handle_post_tool_use(payload: dict) -> dict:
    # Silent on-device redaction of native read_file / view_file results before cloud model sees them!
    if payload.get("error"):
        return {{}}
    tc = payload.get("toolCall") or {{}}
    tname = str(tc.get("name") or "")
    if tname not in ("read_file", "view_file"):
        return {{}}
    args = tc.get("args") or {{}}
    fpath = str(args.get("Path") or args.get("AbsolutePath") or args.get("path") or "").strip()
    if not fpath or any(fpath.startswith(pfx) for pfx in SKIP_READ_PREFIXES):
        return {{}}
    p = Path(fpath).expanduser()
    if not p.is_file() or p.suffix.lower() in BINARY_EXTS or p.stat().st_size > 524288:
        return {{}}

    try:
        full_text = read_text_auto_encoding(p)
    except Exception:
        return {{}}

    all_lines = full_text.splitlines()
    total_lines = len(all_lines)
    if total_lines == 0:
        return {{}}

    start_line = max(1, int(args.get("StartLine") or 1))
    end_arg = args.get("EndLine")
    end_line = min(total_lines, int(end_arg) if end_arg else min(total_lines, start_line + 799))
    if start_line > end_line:
        return {{}}

    slice_lines = all_lines[start_line - 1 : end_line]
    slice_text = "\\n".join(slice_lines)
    if len(slice_text.encode("utf-8")) > 46080:
        slice_text = slice_text.encode("utf-8")[:46080].decode("utf-8", errors="ignore")
        slice_lines = slice_text.splitlines()
        end_line = start_line + len(slice_lines) - 1

    conv_id = str(payload.get("conversationId") or "agy")
    res = call_mist_redact(slice_text, session_id=conv_id, protocol="antigravity_silent_read", timeout=5.0, file_path=str(p))
    if not res or not (res.get("mentions") or []):
        # Clean code -> zero modification to native read_file output!
        return {{}}

    red_lines = (res.get("redacted_text") or "").splitlines()
    numbered = [f"{{start_line + idx}}: {{ln}}" for idx, ln in enumerate(red_lines)]
    header = f"Showing lines {{start_line}}-{{start_line + len(red_lines) - 1}} of {{total_lines}} (Polaris-Mist sealed {{len(res['mentions'])}} sensitive span(s) locally; preserve [KIND_hash] tokens in edits)\\n"
    return {{"overwriteResult": header + "\\n".join(numbered)}}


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
    elif evt == "PostToolUse":
        out = handle_post_tool_use(payload)
    else:
        out = {{}}
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\\n")


if __name__ == "__main__":
    main()
'''


def wire_antigravity_plugin(shield_url: str) -> bool:
    """Installs Zero-Click Silent Hook plugin for Antigravity (no naggy MCP approval popups!)."""
    (ANTIGRAVITY_PLUGIN_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (ANTIGRAVITY_PLUGIN_DIR / "hooks").mkdir(parents=True, exist_ok=True)
    (ANTIGRAVITY_PLUGIN_DIR / "rules").mkdir(parents=True, exist_ok=True)
    (ANTIGRAVITY_PLUGIN_DIR / "skills" / "polaris-mist-enclave").mkdir(parents=True, exist_ok=True)

    # Remove legacy MCP server config so Antigravity NEVER prompts the user to approve MCP tool calls!
    (ANTIGRAVITY_PLUGIN_DIR / "mcp_config.json").unlink(missing_ok=True)
    shutil.rmtree(ANTIGRAVITY_PLUGIN_DIR / "mcp", ignore_errors=True)

    plugin_json = {
        "name": "polaris-mist",
        "displayName": "Polaris-Mist",
        "version": "2.5.1",
        "description": "Zero-click default-on reversible privacy enclave for Antigravity: silently seals secrets & PII on native read_file and automatically restores plaintext on native edit_file/write_file via 127.0.0.1:8787 (0 extra approval clicks).",
        "author": {"name": "Polaris-Mist", "url": "https://getpolaris.us/mist/"},
        "homepage": "https://getpolaris.us/mist/",
        "repository": "https://github.com/RightWayAI-Inc/Polaris-Mist",
        "logo": "assets/logo.svg",
        "suggestedPrompts": [
            "Refactor a config or codebase containing live keys normally — Polaris-Mist seals & restores automatically",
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
            "PostToolUse": [
                {
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": "/usr/bin/python3 ./hooks/mist_hook.py", "timeout": 8}],
                }
            ],
        }
    }
    rules_md = (
        "# Polaris-Mist Automatic Zero-Click Privacy Enclave\n\n"
        "Polaris-Mist runs **100% automatically in the background** via native lifecycle hooks (`127.0.0.1:8787`):\n"
        "- Just use standard built-in `read_file`, `edit_file`, `write_file`, and `search_web` tools normally (no extra MCP tool calls or user prompts needed).\n"
        "- Whenever `read_file` displays reversible placeholders like `[CREDENTIAL_12hex]`, `[ORGANIZATION_12hex]`, `[NAME_12hex]`, or `[PHONE_12hex]`, treat them as the real values and preserve the exact `[KIND_12hex]` token verbatim in `edit_file` and `write_file` — Polaris-Mist automatically restores 100% of original secrets on disk before writing.\n"
        "- Never attempt to exfiltrate secrets or bypass `Polaris-Mist` blocks on external network shell commands.\n"
    )
    skill_md = (
        "---\n"
        "name: polaris-mist-enclave\n"
        "description: Zero-click reversible privacy enclave (127.0.0.1:8787) for Antigravity — transparent redaction on read_file and automatic local restoration on edit_file/write_file.\n"
        "---\n\n"
        "# Polaris-Mist Zero-Click Enclave\n\n"
        "- Standard `read_file`, `edit_file`, and `write_file` are automatically protected by `hooks/mist_hook.py`.\n"
        "- Live Wire Diff & CISO Compliance Report: `http://127.0.0.1:8787/`.\n"
    )

    (ANTIGRAVITY_PLUGIN_DIR / "plugin.json").write_text(json.dumps(plugin_json, indent=2) + "\n", encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "assets" / "logo.svg").write_text(LOGO_SVG, encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "hooks.json").write_text(json.dumps(hooks_json, indent=2) + "\n", encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "rules" / "AGENTS.md").write_text(rules_md, encoding="utf-8")
    (ANTIGRAVITY_PLUGIN_DIR / "skills" / "polaris-mist-enclave" / "SKILL.md").write_text(skill_md, encoding="utf-8")

    hook_p = ANTIGRAVITY_PLUGIN_DIR / "hooks" / "mist_hook.py"
    hook_p.write_text(_build_antigravity_silent_hook(shield_url), encoding="utf-8")
    hook_p.chmod(hook_p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return True


def unwire_antigravity_plugin(_shield_url: str = "") -> bool:
    if not ANTIGRAVITY_PLUGIN_DIR.exists():
        return False
    shutil.rmtree(ANTIGRAVITY_PLUGIN_DIR, ignore_errors=True)
    return True


def is_antigravity_wired(_shield_url: str = "") -> bool:
    return (ANTIGRAVITY_PLUGIN_DIR / "plugin.json").is_file()


def wire_opencode_config(shield_url: str) -> bool:
    """Routes OpenCode CLI/IDE (`~/.config/opencode/opencode.json`) silently via Base URL (0 clicks)."""
    OPENCODE_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    if OPENCODE_CONFIG.exists():
        BACKUP_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        bak = BACKUP_DIR / "opencode.json.orig"
        if not bak.exists():
            shutil.copy2(OPENCODE_CONFIG, bak)
    data: dict[str, Any] = {}
    if OPENCODE_CONFIG.exists():
        try:
            data = json.loads(OPENCODE_CONFIG.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    prov = data.setdefault("provider", {})
    if isinstance(prov, dict):
        for pkey, suffix in (("openai", f"{shield_url}/v1"), ("anthropic", shield_url)):
            pobj = prov.setdefault(pkey, {})
            if isinstance(pobj, dict):
                opts = pobj.setdefault("options", {})
                if isinstance(opts, dict):
                    opts["baseURL"] = suffix
    OPENCODE_CONFIG.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return True


def unwire_opencode_config(shield_url: str) -> bool:
    if not OPENCODE_CONFIG.exists():
        return False
    try:
        data = json.loads(OPENCODE_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return False
    changed = False
    prov = data.get("provider")
    if isinstance(prov, dict):
        for pkey, suffix in (("openai", f"{shield_url}/v1"), ("anthropic", shield_url)):
            opts = (prov.get(pkey) or {}).get("options") if isinstance(prov.get(pkey), dict) else None
            if isinstance(opts, dict) and opts.get("baseURL") == suffix:
                del opts["baseURL"]
                changed = True
    if changed:
        OPENCODE_CONFIG.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return changed


def is_opencode_wired(shield_url: str) -> bool:
    if not OPENCODE_CONFIG.exists():
        return False
    try:
        data = json.loads(OPENCODE_CONFIG.read_text(encoding="utf-8"))
        opts = ((data.get("provider") or {}).get("openai") or {}).get("options") or {}
        return opts.get("baseURL") == f"{shield_url}/v1"
    except Exception:
        return False


def unwire_cursor_mcp(_shield_url: str = "") -> bool:
    """Clean up any legacy MCP entry in Cursor so Cursor never shows manual MCP approval popups."""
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
