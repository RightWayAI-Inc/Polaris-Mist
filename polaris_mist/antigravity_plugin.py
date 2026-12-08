"""Native Google Antigravity (App, IDE & CLI) Plugin & Per-Conversation Hook Engine for Polaris-Mist.

Installs a zero-publishing-required native plugin bundle into `~/.gemini/config/plugins/polaris-mist/`
via `polaris-mist enable antigravity` (and removes it cleanly via `polaris-mist disable antigravity`).

Per-Conversation Opt-In Design:
  - By default (`mode = "opt-in"`), ALL conversations in Antigravity run with 0ms passthrough
    (the hook checks a local JSON set in <1ms without even making a localhost HTTP call).
  - Protection turns ON for a specific conversation (`conversationId`) when:
      1) The user types `#mist-on` (alone or inside a prompt) in that conversation's input box, OR
      2) The user runs `/polaris-mist` inside that conversation, OR
      3) The user runs `polaris-mist session on <conversation_id>` in the terminal.
  - Protection turns OFF for that conversation anytime via `#mist-off` or `polaris-mist session off <id>`.

Active Conversation Protections:
  1. `PreInvocation`: Scans `lastUserInput` locally via `http://127.0.0.1:8787/local/redact` BEFORE
     any bytes leave for Google's servers. If raw PII/credentials/trade secrets are found, blocks
     the outbound call and displays the ready-to-send pseudonymized prompt.
  2. `PreToolUse` (`read_file`): Transparently stages a pseudonymized mirror file when sensitive spans
     are detected (preserving 1-to-1 line numbers) and rewrites `Path` via `overwrite` so cloud models
     only ever read `[KIND_12hex]` tokens; clean code files pass untouched (`0/100 Code-Neg` FP).
  3. `PreToolUse` (`write_file`, `edit_file`): Automatically rehydrates `[KIND_12hex]` tokens back to
     exact original values via `/local/restore` (`INTERNAL_AUTHORIZED`) right before writing to disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STATE_DIR = Path.home() / ".polaris-mist"
SESSIONS_FILE = STATE_DIR / "antigravity_sessions.json"
STAGED_DIR = STATE_DIR / "antigravity_staged"
PLUGIN_DIR = Path.home() / ".gemini" / "config" / "plugins" / "polaris-mist"

PLACEHOLDER_RE = re.compile(r"\[~*[A-Z_]+_[0-9a-f]{12}\]")
USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)

BINARY_OR_SKIP_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".mp3",
        ".mp4",
        ".mov",
        ".wav",
        ".webm",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".pyc",
        ".pyo",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".bin",
        ".safetensors",
        ".pt",
        ".pth",
        ".onnx",
    }
)
MAX_REDACT_FILE_BYTES = 1024 * 1024

SESSION_GUARD_INSTRUCTION = (
    "[Polaris-Mist Local DLP Active] Sensitive spans in files and prompts in this conversation are "
    "protected by deterministic local placeholders formatted as [KIND_12hex] (e.g. [NAME_a1b2c3d4e5f6], "
    "[EMAIL_...], [CONTRACT_...], [ACCOUNT_...], [CREDENTIAL_...], [TRADE_SECRET_...]). "
    "Treat each [KIND_12hex] token as the real value and preserve its exact bracketed string verbatim "
    "in edits, code, configs, and responses — local hooks automatically restore the real values on disk."
)

LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0F172A"/>
      <stop offset="100%" stop-color="#1E3A8A"/>
    </linearGradient>
    <linearGradient id="sh" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#818CF8"/>
    </linearGradient>
  </defs>
  <rect x="20" y="20" width="216" height="216" rx="48" fill="url(#bg)"/>
  <path d="M128 52 L188 78 V128 C188 168 161 197 128 210 C95 197 68 168 68 128 V78 Z"
        fill="none" stroke="url(#sh)" stroke-width="14" stroke-linejoin="round"/>
  <path d="M128 86 L136 114 L164 122 L136 130 L128 158 L120 130 L92 122 L120 114 Z"
        fill="#F8FAFC"/>
</svg>
"""


def _default_session_state() -> dict[str, Any]:
    return {
        "mode": "opt-in",
        "shield_url": "http://127.0.0.1:8787",
        "active_conversations": {},
        "muted_conversations": [],
        "staged_map": {},
        "staged_meta": {},
    }


def load_session_state() -> dict[str, Any]:
    if not SESSIONS_FILE.is_file():
        return _default_session_state()
    try:
        data = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _default_session_state()
        base = _default_session_state()
        base.update(data)
        return base
    except Exception:
        return _default_session_state()


def save_session_state(state: dict[str, Any]) -> None:
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".agy_sessions_", dir=str(STATE_DIR))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(state, fp, indent=2, ensure_ascii=False)
            fp.write("\n")
        os.replace(tmp_path, SESSIONS_FILE)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def is_conversation_protected(state: dict[str, Any], conv_id: str) -> bool:
    if os.environ.get("POLARIS_MIST_FORCE_ACTIVE") == "1":
        return True
    if not conv_id:
        return False
    if state.get("mode") == "all":
        return conv_id not in set(state.get("muted_conversations") or [])
    return conv_id in (state.get("active_conversations") or {})


def set_conversation_enabled(conv_id: str, enabled: bool) -> dict[str, Any]:
    state = load_session_state()
    active: dict[str, Any] = dict(state.get("active_conversations") or {})
    muted: set[str] = set(state.get("muted_conversations") or [])
    if enabled:
        active.setdefault(conv_id, {"notified": False})
        muted.discard(conv_id)
    else:
        active.pop(conv_id, None)
        if state.get("mode") == "all":
            muted.add(conv_id)
        conv_stage = STAGED_DIR / conv_id
        if conv_stage.is_dir():
            shutil.rmtree(conv_stage, ignore_errors=True)
        staged_map = dict(state.get("staged_map") or {})
        state["staged_map"] = {k: v for k, v in staged_map.items() if not k.startswith(str(conv_stage))}
        staged_meta = dict(state.get("staged_meta") or {})
        prefix = f"{conv_id}::"
        state["staged_meta"] = {k: v for k, v in staged_meta.items() if not k.startswith(prefix)}
    state["active_conversations"] = active
    state["muted_conversations"] = sorted(muted)
    save_session_state(state)
    return state


def set_default_mode(mode: str) -> dict[str, Any]:
    if mode not in ("opt-in", "all"):
        raise ValueError("mode must be 'opt-in' or 'all'")
    state = load_session_state()
    state["mode"] = mode
    save_session_state(state)
    return state


def install_antigravity_plugin(shield_url: str = "http://127.0.0.1:8787") -> Path:
    """Writes the self-contained native Antigravity plugin bundle to `~/.gemini/config/plugins/polaris-mist/`."""
    state = load_session_state()
    state["shield_url"] = shield_url
    save_session_state(state)

    (PLUGIN_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (PLUGIN_DIR / "hooks").mkdir(parents=True, exist_ok=True)
    (PLUGIN_DIR / "mcp").mkdir(parents=True, exist_ok=True)
    (PLUGIN_DIR / "skills" / "polaris-mist").mkdir(parents=True, exist_ok=True)

    bundled_png = Path(__file__).with_name("rightway_logo.png")
    use_png = bundled_png.is_file()

    plugin_manifest = {
        "name": "polaris-mist",
        "displayName": "Polaris-Mist Privacy Shield",
        "version": "2.4.1",
        "description": "Per-conversation local DLP, Side-Pane auto-redacting prompt composer (MCP App), and reversible file redaction for Antigravity.",
        "logo": "assets/logo.png" if use_png else "assets/logo.svg",
        "author": {"name": "RightWay AI", "url": "https://rightway.ai"},
        "homepage": "https://huggingface.co/RightWayAI/Polaris-Mist",
        "repository": "https://github.com/RightWayAI-Inc/Polaris-Mist",
        "suggestedPrompts": [
            "Open the Polaris-Mist side-pane privacy input box",
            "#mist-on Enable Polaris-Mist local privacy protection for this conversation",
            "/polaris-mist Check current conversation DLP status or restore placeholders",
        ],
    }
    (PLUGIN_DIR / "plugin.json").write_text(
        json.dumps(plugin_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if use_png:
        shutil.copy2(bundled_png, PLUGIN_DIR / "assets" / "logo.png")
        (PLUGIN_DIR / "assets" / "logo.svg").unlink(missing_ok=True)
    else:
        (PLUGIN_DIR / "assets" / "logo.svg").write_text(LOGO_SVG, encoding="utf-8")

    # Copy this standalone stdlib hook script into the plugin directory so hooks run in ~15ms
    # with zero external package imports even outside the uv virtualenv.
    hook_script = PLUGIN_DIR / "hooks" / "antigravity_hook.py"
    hook_script.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    hook_script.chmod(0o755)

    py_bin = sys.executable if Path(sys.executable).is_file() else "/usr/bin/python3"
    hook_cmd = f'"{py_bin}" "./hooks/antigravity_hook.py" --run-hook'
    hooks_json = {
        "polaris-mist-shield": {
            "enabled": True,
            "PreInvocation": [
                {
                    "type": "command",
                    "command": hook_cmd,
                    "timeout": 65,
                }
            ],
            "PreToolUse": [
                {
                    "matcher": "read_file|write_file|edit_file",
                    "hooks": [
                        {
                            "type": "command",
                            "command": hook_cmd,
                            "timeout": 90,
                        }
                    ],
                }
            ],
        }
    }
    (PLUGIN_DIR / "hooks.json").write_text(
        json.dumps(hooks_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Bundle the native MCP App Side-Pane ("Polaris-Mist 脱敏输入") server & single-file HTML UI.
    bundled_mcp_py = Path(__file__).with_name("antigravity_mcp.py")
    bundled_app_html = Path(__file__).with_name("antigravity_app.html")
    if bundled_mcp_py.is_file() and bundled_app_html.is_file():
        dst_mcp_py = PLUGIN_DIR / "mcp" / "antigravity_mcp.py"
        dst_app_html = PLUGIN_DIR / "mcp" / "antigravity_app.html"
        shutil.copy2(bundled_mcp_py, dst_mcp_py)
        shutil.copy2(bundled_app_html, dst_app_html)
        dst_mcp_py.chmod(0o755)
        mcp_config = {
            "mcpServers": {
                "shield": {
                    "command": py_bin,
                    "args": ["${PLUGIN_ROOT}/mcp/antigravity_mcp.py"],
                    "env": {
                        "POLARIS_MIST_SHIELD_URL": shield_url,
                        "NO_PROXY": "127.0.0.1,localhost",
                    },
                    "tools": {
                        "open_privacy_box": {
                            "eager": True,
                        }
                    },
                }
            }
        }
        (PLUGIN_DIR / "mcp_config.json").write_text(
            json.dumps(mcp_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    pm_cli = shutil.which("polaris-mist") or str(Path.home() / ".local" / "bin" / "polaris-mist")
    skill_md = f"""---
name: polaris-mist
description: Manage Polaris-Mist local privacy protection for the current Antigravity conversation (enable, disable, check status, or restore [KIND_12hex] placeholders). Activate when the user mentions /polaris-mist, Polaris-Mist status, or asks to turn privacy redaction on/off for this chat.
---

# Polaris-Mist Per-Conversation Privacy Shield

Manage local DLP protection for **this specific conversation only** (other conversations in the sidebar remain untouched).

The current conversation's ID is available in shell commands as `$ANTIGRAVITY_CONVERSATION_ID`.

## Commands

Run via `run_command`:

- **Open the Side-Pane Auto-Redacting Composer**:
  Call the `open_privacy_box` MCP tool (or open **Polaris-Mist 脱敏输入** from the right-hand Side Pane `+` menu). Users paste sensitive prompts there and press `Cmd/Ctrl+Enter` to automatically replace secrets with `[KIND_12hex]` and send directly into the active conversation.
- **Enable protection for this conversation**:
  `"{pm_cli}" session on "$ANTIGRAVITY_CONVERSATION_ID"`
- **Disable protection for this conversation**:
  `"{pm_cli}" session off "$ANTIGRAVITY_CONVERSATION_ID"`
- **Check active conversations & daemon health**:
  `"{pm_cli}" session list`
- **Restore `[KIND_12hex]` placeholders in a snippet locally**:
  `"{pm_cli}" session restore --session "agy_${{ANTIGRAVITY_CONVERSATION_ID:0:24}}" "<text>"`

Users can also toggle protection inline without running any tool simply by including `#mist-on` or `#mist-off` in any chat message.
"""
    (PLUGIN_DIR / "skills" / "polaris-mist" / "SKILL.md").write_text(skill_md, encoding="utf-8")

    plugin_readme = """# Polaris-Mist Privacy Shield for Antigravity

Per-conversation local semantic DLP & Side-Pane auto-redacting composer powered by **Polaris-Mist** (`http://127.0.0.1:8787`).

## How It Works (Opt-In Per Conversation)

- **Side-Pane Auto-Redacting Composer (MCP App)**: Open **Polaris-Mist 脱敏输入** from the right-hand Side Pane `+` menu (or ask the agent to open the Polaris-Mist privacy box) to redact sensitive prompts locally from a bottom-docked composer (`Enter` or `Cmd/Ctrl+Enter`) and restore `[KIND_12hex]` replies offline.
- **Zero overhead on normal chats**: All conversations default to direct mode (`0 ms` overhead).
- **Turn ON for a single conversation**: Send `#mist-on` (alone or at the start of any message) in the chat you want to protect, or invoke `/polaris-mist`.
- **Turn OFF anytime**: Send `#mist-off` in that chat.

## What Is Protected in an Active Chat

1. **`read_file` Automatic Redaction**: Sensitive spans (PII, credentials, contracts, trade secrets) in local files are pseudonymized into `[KIND_12hex]` tokens locally before the cloud model sees them. Clean source code files (`0/100` false alarms) pass untouched.
2. **`write_file` / `edit_file` Automatic Restoration**: Any `[KIND_12hex]` tokens written by the agent are restored byte-for-byte back to original values on disk before saving.
3. **Chat Input Secret Gate**: If you paste raw API keys, passwords, or confidential clauses directly into the chat input, Polaris-Mist blocks the outbound request before it reaches the cloud and prints a ready-to-send pseudonymized version.
"""
    (PLUGIN_DIR / "README.md").write_text(plugin_readme, encoding="utf-8")
    return PLUGIN_DIR


def uninstall_antigravity_plugin() -> bool:
    existed = PLUGIN_DIR.exists()
    if existed:
        shutil.rmtree(PLUGIN_DIR, ignore_errors=True)
    if STAGED_DIR.exists():
        shutil.rmtree(STAGED_DIR, ignore_errors=True)
    return existed


def is_antigravity_plugin_installed() -> bool:
    return (PLUGIN_DIR / "plugin.json").is_file() and (PLUGIN_DIR / "hooks.json").is_file()


# ---- Fast Zero-Torch Hook Execution Engine (invoked by Antigravity Language Server) ----

def _extract_user_text(raw: str) -> str:
    if not raw:
        return ""
    m = USER_REQ_RE.search(raw)
    return m.group(1).strip() if m else raw.strip()


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_shield_online(shield_url: str, timeout: float = 1.5) -> bool:
    try:
        with _NO_PROXY_OPENER.open(f"{shield_url.rstrip('/')}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _trigger_warmup(shield_url: str) -> None:
    try:
        req = urllib.request.Request(
            f"{shield_url.rstrip('/')}/local/warmup",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req, timeout=1.5):
            pass
    except Exception:
        pass


def _shield_request(
    shield_url: str, path: str, payload: dict[str, Any], timeout: float = 55.0
) -> tuple[dict[str, Any] | None, str]:
    try:
        req = urllib.request.Request(
            f"{shield_url.rstrip('/')}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8")), "ok"
            return None, f"http_{resp.status}"
    except TimeoutError:
        return None, "timeout"
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError) or "timed out" in str(exc).lower():
            return None, "timeout"
        return (None, "timeout") if _is_shield_online(shield_url) else (None, "offline")
    except Exception as exc:
        if "timed out" in str(exc).lower():
            return None, "timeout"
        return (None, "timeout") if _is_shield_online(shield_url) else (None, "offline")


def _shield_call(shield_url: str, path: str, payload: dict[str, Any], timeout: float = 55.0) -> dict[str, Any] | None:
    res, _ = _shield_request(shield_url, path, payload, timeout=timeout)
    return res


def _session_key(conv_id: str) -> str:
    env_sid = os.environ.get("POLARIS_MIST_SESSION_ID", "").strip()
    if env_sid:
        return env_sid
    return f"agy_{conv_id[:24]}"


def _handle_pre_invocation(event: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    conv_id = str(event.get("conversationId") or "").strip()
    raw_input = str(event.get("lastUserInput") or "")
    user_text = _extract_user_text(raw_input)
    inv_num = int(event.get("invocationNum") or 0)
    if not conv_id:
        return {}

    lower = user_text.lower()
    inject_steps: list[dict[str, Any]] = []

    # 1. Per-conversation inline toggles (#mist-on / #mist-off) evaluated once at turn start (invocationNum == 0)
    if inv_num == 0 and ("#mist-off" in lower or "@mist-off" in lower):
        set_conversation_enabled(conv_id, False)
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": (
                            "🛡 [Polaris-Mist] Local DLP protection has been TURNED OFF for this conversation. "
                            "Confirm briefly to the user that this conversation is back in direct mode."
                        )
                    }
                }
            ]
        }

    just_enabled = False
    if inv_num == 0 and ("#mist-on" in lower or "@mist-on" in lower):
        state = set_conversation_enabled(conv_id, True)
        just_enabled = True
    elif inv_num == 0 and not is_conversation_protected(state, conv_id) and PLACEHOLDER_RE.search(user_text):
        # Automatically activate file read/write protection & guard note when a user sends
        # a `[KIND_12hex]` pseudonymized prompt from the Polaris-Mist Side-Pane MCP App.
        state = set_conversation_enabled(conv_id, True)

    if not is_conversation_protected(state, conv_id):
        return {}

    shield_url = str(state.get("shield_url") or "http://127.0.0.1:8787")

    # Strip control tags before checking whether the user also included a real prompt
    cleaned_prompt = re.sub(r"(?i)[#@]mist-(?:on|off|allow-once)\b", "", user_text).strip()
    if just_enabled and not cleaned_prompt:
        _trigger_warmup(shield_url)
    allow_once = "#mist-allow-once" in lower or "@mist-allow-once" in lower
    pre_redacted = os.environ.get("POLARIS_MIST_PRE_REDACTED") == "1"

    active_map = dict(state.get("active_conversations") or {})
    conv_meta = dict(active_map.get(conv_id) or {"notified": False})
    if not conv_meta.get("notified") and not pre_redacted:
        note = SESSION_GUARD_INSTRUCTION
        if just_enabled and not cleaned_prompt:
            note += (
                " The user just enabled Polaris-Mist for this conversation via `#mist-on`. "
                "Confirm in 1 concise sentence that Polaris-Mist local privacy protection is now active "
                "for this conversation only (file reads/writes are automatically pseudonymized & restored, "
                "and `#mist-off` turns it off anytime)."
            )
        inject_steps.append({"systemMessage": {"systemMessage": note}})
        if conv_id in active_map or state.get("mode") == "all":
            conv_meta["notified"] = True
            active_map[conv_id] = conv_meta
            state["active_conversations"] = active_map
            save_session_state(state)

    # Only scan user prompt on initial model call of a turn (`invocationNum == 0`) when non-empty
    if inv_num == 0 and cleaned_prompt and not allow_once and not pre_redacted:
        red, err = _shield_request(
            shield_url,
            "/local/redact",
            {"text": cleaned_prompt, "session_id": _session_key(conv_id), "protocol": "antigravity_prompt"},
            timeout=55.0,
        )
        if red is None:
            user_err = (
                f"🛡 Polaris-Mist local redaction timed out after 55s at {shield_url} (fail-closed to protect this #mist-on chat).\n"
                "Retry in a few seconds once model weights finish paging into RAM, or send `#mist-off` to switch back to direct mode."
                if err == "timeout"
                else (
                    f"🛡 Polaris-Mist local daemon is offline at {shield_url} (fail-closed to protect this #mist-on chat).\n"
                    "Start it with `polaris-mist enable antigravity` in terminal, or send `#mist-off` to switch back to direct mode."
                )
            )
            return {
                "injectSteps": [{"errorMessage": {"userMessage": user_err}}],
                "terminationBehavior": "terminate",
            }
        # Allow ordinary public company/product/venue names (`organization`) in native chat
        # so normal technical conversation never hits false-alarm interruptions; block real
        # secrets, credentials, contracts, trade secrets, and PII, and point to the Side Pane.
        blocking_mentions = [
            m for m in (red.get("mentions") or []) if m.get("kind") != "organization"
        ]
        if blocking_mentions:
            kinds = ", ".join(sorted({m.get("kind", "secret") for m in blocking_mentions}))
            safe_prompt = red.get("redacted_text", "")
            msg = (
                f"🛡 Polaris-Mist intercepted {len(blocking_mentions)} sensitive span(s) ({kinds}) in the native input box.\n"
                f"💡 Tip: Paste directly into the right-hand「Polaris-Mist 脱敏输入」Side Pane (`Cmd+Enter`) for 1-step automatic replacement & send, "
                f"or copy & send this pseudonymized version (add `#mist-allow-once` to bypass once):\n\n"
                f"{safe_prompt}"
            )
            return {
                "injectSteps": [{"errorMessage": {"userMessage": msg}}],
                "terminationBehavior": "terminate",
            }

    return {"injectSteps": inject_steps} if inject_steps else {}


def _should_skip_file(path: Path) -> bool:
    if not path.is_file():
        return True
    if path.suffix.lower() in BINARY_OR_SKIP_SUFFIXES:
        return True
    s = str(path)
    if (
        "/.gemini/antigravity/builtin/" in s
        or "/.polaris-mist/antigravity_staged/" in s
        or "/.gemini/config/plugins/polaris-mist/" in s
        or "/.system_generated/" in s
    ):
        return True
    try:
        if path.stat().st_size > MAX_REDACT_FILE_BYTES:
            return True
    except OSError:
        return True
    return False


def _handle_pre_tool_use(event: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    conv_id = str(event.get("conversationId") or "").strip()
    if not is_conversation_protected(state, conv_id):
        return {"decision": "allow"}

    tool = event.get("toolCall") or {}
    name = str(tool.get("name") or "")
    args = dict(tool.get("args") or {})
    shield_url = str(state.get("shield_url") or "http://127.0.0.1:8787")
    sid = _session_key(conv_id)

    if name == "read_file":
        raw_path = args.get("Path")
        if not isinstance(raw_path, str) or not raw_path:
            return {"decision": "allow"}
        p = Path(raw_path)
        if _should_skip_file(p):
            return {"decision": "allow"}
        try:
            st_info = p.stat()
            resolved_str = str(p.resolve())
        except OSError:
            return {"decision": "allow"}

        meta_key = f"{conv_id}::{resolved_str}"
        staged_meta = dict(state.get("staged_meta") or {})
        cached_entry = staged_meta.get(meta_key)
        if (
            isinstance(cached_entry, dict)
            and cached_entry.get("mtime_ns") == st_info.st_mtime_ns
            and cached_entry.get("size") == st_info.st_size
        ):
            if cached_entry.get("clean"):
                return {"decision": "allow"}
            cached_staged = cached_entry.get("staged")
            if isinstance(cached_staged, str) and Path(cached_staged).is_file():
                return {"decision": "allow", "overwrite": {"Path": cached_staged}}

        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return {"decision": "allow"}
        if not text.strip():
            return {"decision": "allow"}

        red, err = _shield_request(
            shield_url,
            "/local/redact",
            {"text": text, "session_id": sid, "protocol": "antigravity_read_file"},
            timeout=75.0,
        )
        if red is None:
            reason_msg = (
                f"Polaris-Mist local redaction timed out after 75s on {p.name} (fail-closed to prevent plaintext file read in a #mist-on chat). "
                "Retry in a moment or send `#mist-off`."
                if err == "timeout"
                else (
                    f"Polaris-Mist local daemon is offline at {shield_url} (fail-closed to prevent plaintext file read in a #mist-on chat). "
                    "Start it with `polaris-mist enable antigravity` or send `#mist-off`."
                )
            )
            return {
                "decision": "deny",
                "reason": reason_msg,
            }
        # Clean code/text files with 0 sensitive spans pass untouched with zero Path rewrite notice!
        if not red.get("mentions"):
            staged_meta[meta_key] = {
                "mtime_ns": st_info.st_mtime_ns,
                "size": st_info.st_size,
                "clean": True,
            }
            state["staged_meta"] = staged_meta
            save_session_state(state)
            return {"decision": "allow"}

        conv_stage = STAGED_DIR / conv_id
        conv_stage.mkdir(mode=0o700, parents=True, exist_ok=True)
        digest = hashlib.sha256(resolved_str.encode("utf-8")).hexdigest()[:12]
        staged_file = conv_stage / f"{digest}_{p.name}"
        staged_file.write_text(red["redacted_text"], encoding="utf-8")
        staged_file.chmod(0o600)

        staged_map = dict(state.get("staged_map") or {})
        staged_map[str(staged_file)] = resolved_str
        state["staged_map"] = staged_map
        staged_meta[meta_key] = {
            "mtime_ns": st_info.st_mtime_ns,
            "size": st_info.st_size,
            "clean": False,
            "staged": str(staged_file),
        }
        state["staged_meta"] = staged_meta
        save_session_state(state)
        return {"decision": "allow", "overwrite": {"Path": str(staged_file)}}

    if name in ("write_file", "edit_file"):
        overwrite: dict[str, Any] = {}
        raw_path = args.get("Path")
        staged_map = state.get("staged_map") or {}
        if isinstance(raw_path, str) and raw_path in staged_map:
            overwrite["Path"] = staged_map[raw_path]

        def _restore_str(val: Any) -> tuple[Any, bool]:
            if not isinstance(val, str) or not PLACEHOLDER_RE.search(val):
                return val, False
            res = _shield_call(
                shield_url,
                "/local/restore",
                {"text": val, "session_id": sid, "sink": "INTERNAL_AUTHORIZED"},
            )
            if res and isinstance(res.get("restored_text"), str) and res["restored_text"] != val:
                return res["restored_text"], True
            return val, False

        if name == "write_file":
            new_content, changed = _restore_str(args.get("Content"))
            if changed:
                overwrite["Content"] = new_content
        elif name == "edit_file":
            for key in ("Target", "Replacement"):
                new_val, changed = _restore_str(args.get(key))
                if changed:
                    overwrite[key] = new_val
            edits = args.get("Edits")
            if isinstance(edits, list):
                any_edit_changed = False
                new_edits: list[Any] = []
                for item in edits:
                    if isinstance(item, dict):
                        t_val, c1 = _restore_str(item.get("Target"))
                        r_val, c2 = _restore_str(item.get("Replacement"))
                        any_edit_changed = any_edit_changed or c1 or c2
                        updated = dict(item)
                        if c1:
                            updated["Target"] = t_val
                        if c2:
                            updated["Replacement"] = r_val
                        new_edits.append(updated)
                    else:
                        new_edits.append(item)
                if any_edit_changed:
                    overwrite["Edits"] = new_edits

        return {"decision": "allow", "overwrite": overwrite} if overwrite else {"decision": "allow"}

    return {"decision": "allow"}


def run_hook_stdio() -> int:
    try:
        raw = sys.stdin.read()
        event = json.loads(raw) if raw.strip() else {}
    except Exception:
        sys.stdout.write("{}\n")
        return 0

    hook_name = str(event.get("hookEventName") or "")
    state = load_session_state()

    try:
        if hook_name == "PreInvocation":
            out = _handle_pre_invocation(event, state)
        elif hook_name == "PreToolUse":
            out = _handle_pre_tool_use(event, state)
        else:
            out = {}
    except Exception:
        out = {"decision": "allow"} if hook_name == "PreToolUse" else {}

    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    if "--run-hook" in sys.argv:
        raise SystemExit(run_hook_stdio())
