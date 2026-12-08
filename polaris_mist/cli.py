"""Unified `polaris-mist` CLI: Per-Agent Local Desktop Shield + Single-Pass Redaction CLI.

Subcommands:
  polaris-mist agents                       Discover installed local AI agents and their shield routing status.
  polaris-mist enable [agents...]           Start background shield & wire selected agents (default: codex, claude,
                                            plus native Antigravity per-chat plugin when Antigravity is installed).
                                            Examples:
                                              polaris-mist enable
                                              polaris-mist enable antigravity
                                              polaris-mist enable --only antigravity
                                              polaris-mist enable claude
                                              polaris-mist enable --daemon-only
  polaris-mist disable [agents...]          Unwire selected agents (keeping daemon up) or stop everything.
                                            Examples:
                                              polaris-mist disable codex
                                              polaris-mist disable antigravity
                                              polaris-mist disable --keep-daemon
                                              polaris-mist disable
  polaris-mist session <action>             Manage per-conversation Antigravity protection (`list`, `on`, `off`,
                                            `mode <opt-in|all>`, `restore`). Users can also toggle `#mist-on` / `#mist-off`
                                            directly inside any Antigravity chat box.
  polaris-mist run <cmd> [args...]          Run a single agent session through the shield without modifying global
                                            config files (`claude`, `codex`, `agy`, `aider`, `opencode`).
  polaris-mist wrap <cli> [args...]         Wrap closed-protocol headless CLIs (`agy -p`, `gemini -p`) via warm ~45ms
                                            prompt redaction & response restoration.
  polaris-mist env                          Print shell export statements (`eval "$(polaris-mist env)"`).
  polaris-mist status                       Show daemon health, protected desktop agents, and redacted span count.
  polaris-mist audit                        Inspect recent redacted turns (zero plaintext secrets stored).
  polaris-mist serve                        Run the local shield proxy server in the foreground.
  polaris-mist --text "..." --redact        Legacy single-pass CLI (100% backward compatible).
"""
from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from polaris_mist.antigravity_plugin import (
    PLUGIN_DIR as ANTIGRAVITY_PLUGIN_DIR,
    install_antigravity_plugin,
    is_antigravity_plugin_installed,
    load_session_state,
    set_conversation_enabled,
    set_default_mode,
    uninstall_antigravity_plugin,
)

STATE_DIR = Path.home() / ".polaris-mist"
BACKUP_DIR = STATE_DIR / "backups"
PID_FILE = STATE_DIR / "shield.pid"
LOG_FILE = STATE_DIR / "shield.log"

LAUNCH_AGENT_LABEL = "ai.rightway.polaris-mist"
LAUNCH_AGENT_PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"
SYSTEMD_UNIT_PATH = Path.home() / ".config" / "systemd" / "user" / "polaris-mist.service"

CODEX_CONFIG = Path.home() / ".codex" / "config.toml"
CLAUDE_SETTINGS = Path.home() / ".claude" / "settings.json"
AIDER_CONFIG = Path.home() / ".aider.conf.yml"

MIST_MANAGED_COMMENT = "# [polaris-mist-shield] managed line"
MIST_TOML_COMMENT = MIST_MANAGED_COMMENT

WIRABLE_AGENTS = ("codex", "claude", "antigravity", "aider")
DEFAULT_ENABLE_AGENTS = ("codex", "claude")

WRAP_GUARD_NOTE = (
    "[Polaris-Mist Local DLP] Tokens formatted as [KIND_12hex] (e.g. [NAME_a1b2c3d4e5f6], "
    "[EMAIL_...], [CONTRACT_...], [ACCOUNT_...], [CREDENTIAL_...], [TRADE_SECRET_...]) are "
    "reversible local privacy placeholders. Treat each token as the real value and preserve "
    "its exact [KIND_12hex] string verbatim in responses, code, shell commands, and tool arguments.\n\n"
)


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _shield_url(host: str = "127.0.0.1", port: int = 8787) -> str:
    return f"http://{host}:{port}"


def _get_health(host: str = "127.0.0.1", port: int = 8787, timeout: float = 1.0) -> dict[str, Any] | None:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    try:
        with _NO_PROXY_OPENER.open(f"{_shield_url(check_host, port)}/health", timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def _post_shield_json(host: str, port: int, path: str, payload: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{_shield_url(check_host, port)}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _is_port_in_use(host: str = "127.0.0.1", port: int = 8787, timeout: float = 0.4) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    try:
        with socket.create_connection((check_host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _can_bind_port(host: str = "127.0.0.1", port: int = 8787) -> bool:
    if _is_port_in_use(host, port):
        return False
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        return True
    except OSError:
        return False


def _clean_env_path() -> str:
    raw = os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    seen: set[str] = set()
    kept: list[str] = []
    for entry in raw.split(os.pathsep):
        if not entry or entry in seen or entry.startswith("/var/folders/"):
            continue
        seen.add(entry)
        kept.append(entry)
    return os.pathsep.join(kept) or "/usr/bin:/bin:/usr/sbin:/sbin"


def _stop_pid_file_daemon() -> None:
    if not PID_FILE.exists():
        return
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        if pid > 1 and pid != os.getpid():
            os.kill(pid, signal.SIGTERM)
            for _ in range(20):
                time.sleep(0.1)
                try:
                    os.kill(pid, 0)
                except OSError:
                    break
    except Exception:
        pass
    PID_FILE.unlink(missing_ok=True)


def _stop_orphan_shield_on_port(port: int) -> None:
    if sys.platform not in ("darwin", "linux") and not sys.platform.startswith("linux"):
        return
    try:
        res = subprocess.run(
            ["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        for token in res.stdout.split():
            if not token.isdigit():
                continue
            pid = int(token)
            if pid <= 1 or pid == os.getpid():
                continue
            cmd_res = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, timeout=2)
            if "polaris_mist" in cmd_res.stdout or "polaris-mist" in cmd_res.stdout:
                os.kill(pid, signal.SIGTERM)
    except Exception:
        pass


def _backup_once(src: Path, name: str) -> None:
    if not src.exists():
        return
    BACKUP_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    dst = BACKUP_DIR / f"{name}.orig"
    if not dst.exists():
        shutil.copy2(src, dst)


# ---- Per-Agent Config Wiring (Codex, Claude Code, Aider) ----

def wire_codex_config(shield_url: str) -> bool:
    """Sets top-level `openai_base_url` in `~/.codex/config.toml` before any `[table]` header."""
    CODEX_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    _backup_once(CODEX_CONFIG, "codex_config.toml")
    raw = CODEX_CONFIG.read_text(encoding="utf-8") if CODEX_CONFIG.exists() else ""

    lines = raw.splitlines()
    cleaned: list[str] = []
    in_root = True
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            in_root = False
        if MIST_MANAGED_COMMENT in line:
            continue
        if in_root and re.match(r"^openai_base_url\s*=", stripped):
            continue
        cleaned.append(line)

    target_line = f'openai_base_url = "{shield_url}/v1"  {MIST_MANAGED_COMMENT}'
    new_text = "\n".join([target_line, *cleaned]).rstrip() + "\n"
    CODEX_CONFIG.write_text(new_text, encoding="utf-8")
    return True


def unwire_codex_config() -> bool:
    if not CODEX_CONFIG.exists():
        return False
    lines = CODEX_CONFIG.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if MIST_MANAGED_COMMENT not in ln]
    if len(kept) == len(lines):
        return False
    CODEX_CONFIG.write_text("\n".join(kept).rstrip() + "\n", encoding="utf-8")
    return True


def is_codex_wired(shield_url: str) -> bool:
    if not CODEX_CONFIG.exists():
        return False
    txt = CODEX_CONFIG.read_text(encoding="utf-8")
    return f'openai_base_url = "{shield_url}/v1"' in txt


def wire_claude_settings(shield_url: str) -> bool:
    """Merges `env.ANTHROPIC_BASE_URL` into `~/.claude/settings.json`."""
    CLAUDE_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    _backup_once(CLAUDE_SETTINGS, "claude_settings.json")
    data: dict[str, Any] = {}
    if CLAUDE_SETTINGS.exists():
        try:
            data = json.loads(CLAUDE_SETTINGS.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    env_map = data.setdefault("env", {})
    if not isinstance(env_map, dict):
        env_map = {}
        data["env"] = env_map
    env_map["ANTHROPIC_BASE_URL"] = shield_url
    CLAUDE_SETTINGS.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def unwire_claude_settings(shield_url: str) -> bool:
    if not CLAUDE_SETTINGS.exists():
        return False
    try:
        data = json.loads(CLAUDE_SETTINGS.read_text(encoding="utf-8"))
    except Exception:
        return False
    env_map = data.get("env")
    if isinstance(env_map, dict) and env_map.get("ANTHROPIC_BASE_URL") == shield_url:
        del env_map["ANTHROPIC_BASE_URL"]
        if not env_map:
            del data["env"]
        CLAUDE_SETTINGS.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return True
    return False


def is_claude_wired(shield_url: str) -> bool:
    if not CLAUDE_SETTINGS.exists():
        return False
    try:
        data = json.loads(CLAUDE_SETTINGS.read_text(encoding="utf-8"))
        return isinstance(data.get("env"), dict) and data["env"].get("ANTHROPIC_BASE_URL") == shield_url
    except Exception:
        return False


def wire_aider_config(shield_url: str) -> bool:
    """Sets `openai-api-base` in `~/.aider.conf.yml`."""
    _backup_once(AIDER_CONFIG, "aider.conf.yml")
    raw = AIDER_CONFIG.read_text(encoding="utf-8") if AIDER_CONFIG.exists() else ""
    cleaned = [
        ln
        for ln in raw.splitlines()
        if MIST_MANAGED_COMMENT not in ln and not re.match(r"^\s*openai-api-base\s*:", ln)
    ]
    target_line = f"openai-api-base: {shield_url}/v1  {MIST_MANAGED_COMMENT}"
    body = "\n".join([target_line, *cleaned]).rstrip() + "\n"
    AIDER_CONFIG.write_text(body, encoding="utf-8")
    return True


def unwire_aider_config() -> bool:
    if not AIDER_CONFIG.exists():
        return False
    lines = AIDER_CONFIG.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if MIST_MANAGED_COMMENT not in ln]
    if len(kept) == len(lines):
        return False
    content = "\n".join(kept).rstrip()
    if content:
        AIDER_CONFIG.write_text(content + "\n", encoding="utf-8")
    else:
        AIDER_CONFIG.unlink(missing_ok=True)
    return True


def is_aider_wired(shield_url: str) -> bool:
    if not AIDER_CONFIG.exists():
        return False
    txt = AIDER_CONFIG.read_text(encoding="utf-8")
    return f"openai-api-base: {shield_url}/v1" in txt


AGENT_ADAPTERS: dict[str, dict[str, Any]] = {
    "codex": {
        "label": "OpenAI Codex (App & CLI)",
        "config_path": CODEX_CONFIG,
        "binaries": ("codex",),
        "app_paths": (Path("/Applications/ChatGPT.app"), Path("/Applications/Codex.app")),
        "mode": "config-wire",
        "wire": wire_codex_config,
        "unwire": lambda _url: unwire_codex_config(),
        "is_wired": is_codex_wired,
        "usage_hint": "polaris-mist enable codex  (or one-off: polaris-mist run codex)",
    },
    "claude": {
        "label": "Claude Code (CLI & IDE)",
        "config_path": CLAUDE_SETTINGS,
        "binaries": ("claude",),
        "app_paths": (),
        "mode": "config-wire",
        "wire": wire_claude_settings,
        "unwire": unwire_claude_settings,
        "is_wired": is_claude_wired,
        "usage_hint": "polaris-mist enable claude (or one-off: polaris-mist run claude)",
    },
    "aider": {
        "label": "Aider CLI",
        "config_path": AIDER_CONFIG,
        "binaries": ("aider",),
        "app_paths": (),
        "mode": "config-wire",
        "wire": wire_aider_config,
        "unwire": lambda _url: unwire_aider_config(),
        "is_wired": is_aider_wired,
        "usage_hint": "polaris-mist enable aider  (or one-off: polaris-mist run aider)",
    },
    "opencode": {
        "label": "OpenCode CLI",
        "config_path": Path.home() / ".config" / "opencode" / "opencode.json",
        "binaries": ("opencode",),
        "app_paths": (),
        "mode": "session-run",
        "wire": None,
        "unwire": None,
        "is_wired": lambda _url: False,
        "usage_hint": "polaris-mist run opencode",
    },
    "antigravity": {
        "label": "Google Antigravity (App, IDE & agy CLI)",
        "config_path": ANTIGRAVITY_PLUGIN_DIR,
        "binaries": ("agy",),
        "app_paths": (Path("/Applications/Antigravity.app"), Path.home() / ".gemini" / "antigravity"),
        "mode": "per-chat-plugin",
        "wire": lambda url: bool(install_antigravity_plugin(url)),
        "unwire": lambda _url: uninstall_antigravity_plugin(),
        "is_wired": lambda _url: is_antigravity_plugin_installed(),
        "usage_hint": "polaris-mist enable antigravity (then send #mist-on in chat, or: polaris-mist run agy)",
    },
    "gemini": {
        "label": "Google Gemini CLI",
        "config_path": Path.home() / ".gemini" / "settings.json",
        "binaries": ("gemini",),
        "app_paths": (),
        "mode": "prompt-wrap",
        "wire": None,
        "unwire": None,
        "is_wired": lambda _url: False,
        "usage_hint": 'polaris-mist wrap gemini -p "your sensitive prompt"',
    },
}

AGENT_ALIASES = {
    "codex": "codex",
    "openai": "codex",
    "claude": "claude",
    "claude-code": "claude",
    "claude_code": "claude",
    "aider": "aider",
    "opencode": "opencode",
    "agy": "antigravity",
    "antigravity": "antigravity",
    "antigravity-ide": "antigravity",
    "gemini": "gemini",
    "gemini-cli": "gemini",
    "gemini_cli": "gemini",
}


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    extra_dirs = [
        Path.home() / ".local" / "bin",
        Path.home() / ".cargo" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ]
    nvm_root = Path.home() / ".nvm" / "versions" / "node"
    if nvm_root.is_dir():
        extra_dirs.extend(sorted(nvm_root.glob("*/bin"), reverse=True))
    for d in extra_dirs:
        cand = d / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _is_antigravity_present() -> bool:
    spec = AGENT_ADAPTERS["antigravity"]
    return bool(
        any(_find_binary(b) for b in spec["binaries"])
        or any(p.exists() for p in spec["app_paths"])
        or spec["config_path"].exists()
    )


def _discover_agents(shield_url: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, spec in AGENT_ADAPTERS.items():
        bin_path = next((p for b in spec["binaries"] if (p := _find_binary(b))), None)
        app_exists = any(p.exists() for p in spec["app_paths"])
        cfg_exists = spec["config_path"].exists()
        installed = bool(bin_path or app_exists or (key in ("codex", "claude", "antigravity") and cfg_exists))
        wired = bool(spec["is_wired"](shield_url))
        rows.append(
            {
                "agent": key,
                "label": spec["label"],
                "installed": installed,
                "binary": bin_path,
                "mode": spec["mode"],
                "globally_enabled": wired,
                "config_path": str(spec["config_path"]) if spec["mode"] in ("config-wire", "per-chat-plugin") else None,
                "how_to_use": spec["usage_hint"],
            }
        )
    return rows


def _parse_agent_list(raw_tokens: list[str] | None, *, allow_special: bool = True) -> list[str]:
    if not raw_tokens:
        return []
    out: list[str] = []
    for tok in raw_tokens:
        for part in tok.split(","):
            item = part.strip().lower()
            if not item:
                continue
            if allow_special and item in ("all", "none"):
                out.append(item)
                continue
            canon = AGENT_ALIASES.get(item)
            if canon is None:
                valid = ", ".join([*WIRABLE_AGENTS, "all", "none"])
                raise SystemExit(
                    f"Unknown agent '{part}'. Global config wiring supports: {valid}.\n"
                    f"For one-off sessions or closed-protocol CLIs, use `polaris-mist run <cmd>` or `polaris-mist wrap <cli>`."
                )
            if canon not in WIRABLE_AGENTS:
                hint = AGENT_ADAPTERS[canon]["usage_hint"]
                raise SystemExit(
                    f"Agent '{canon}' ({AGENT_ADAPTERS[canon]['label']}) does not use static Base URL config files.\n"
                    f"Run it through the warm local shield with:\n  {hint}"
                )
            if canon not in out:
                out.append(canon)
    return out


# ---- Background Service Management (macOS LaunchAgent / Linux systemd / Fallback Daemon) ----

def start_background_service(host: str, port: int, model: str, device: str | None) -> str:
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    _stop_pid_file_daemon()
    cmd = [sys.executable, "-m", "polaris_mist.cli", "serve", "--host", host, "--port", str(port), "--model", model]
    if device:
        cmd.extend(["--device", device])

    service_mode = "background-daemon"
    os_service_started = False

    if sys.platform == "darwin":
        try:
            LAUNCH_AGENT_PLIST.parent.mkdir(parents=True, exist_ok=True)
            plist_data = {
                "Label": LAUNCH_AGENT_LABEL,
                "ProgramArguments": cmd,
                "RunAtLoad": True,
                "KeepAlive": {"SuccessfulExit": False},
                "ThrottleInterval": 15,
                "StandardOutPath": str(LOG_FILE),
                "StandardErrorPath": str(LOG_FILE),
                "EnvironmentVariables": {
                    "PATH": _clean_env_path(),
                    "HOME": str(Path.home()),
                },
            }
            LAUNCH_AGENT_PLIST.write_bytes(plistlib.dumps(plist_data))
            uid = os.getuid()
            subprocess.run(["launchctl", "bootout", f"gui/{uid}/{LAUNCH_AGENT_LABEL}"], capture_output=True)
            subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(LAUNCH_AGENT_PLIST)], capture_output=True)
            if _is_port_in_use(host, port):
                _stop_orphan_shield_on_port(port)
                for _ in range(20):
                    if not _is_port_in_use(host, port):
                        break
                    time.sleep(0.15)
            res = subprocess.run(
                ["launchctl", "bootstrap", f"gui/{uid}", str(LAUNCH_AGENT_PLIST)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                subprocess.run(["launchctl", "kickstart", "-k", f"gui/{uid}/{LAUNCH_AGENT_LABEL}"], capture_output=True)
                os_service_started = True
                service_mode = f"macOS LaunchAgent ({LAUNCH_AGENT_PLIST.name}, auto-starts on login)"
        except Exception:
            pass

    elif sys.platform.startswith("linux") and shutil.which("systemctl"):
        try:
            SYSTEMD_UNIT_PATH.parent.mkdir(parents=True, exist_ok=True)
            exec_line = " ".join(f'"{c}"' for c in cmd)
            unit = (
                "[Unit]\nDescription=Polaris-Mist Local Desktop Agent Shield\nAfter=network.target\n\n"
                f"[Service]\nExecStart={exec_line}\nRestart=on-failure\nRestartSec=5\n\n"
                "[Install]\nWantedBy=default.target\n"
            )
            SYSTEMD_UNIT_PATH.write_text(unit, encoding="utf-8")
            subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
            res = subprocess.run(["systemctl", "--user", "enable", "--now", "polaris-mist.service"], capture_output=True)
            if res.returncode == 0:
                os_service_started = True
                service_mode = "systemd user service (polaris-mist.service)"
        except Exception:
            pass

    # When an OS service manager accepted the unit, wait up to 90s for cold PyTorch/MPS/ANE model load.
    # Never spawn a second detached orphan daemon on top of an active KeepAlive/Restart service.
    if os_service_started:
        for _ in range(180):
            if _get_health(host, port) is not None:
                return service_mode
            time.sleep(0.5)
        raise RuntimeError(f"OS service ({service_mode}) failed to become healthy within 90s on {host}:{port}; check {LOG_FILE}")

    log_fp = LOG_FILE.open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    for _ in range(180):
        if _get_health(host, port) is not None:
            return service_mode
        if proc.poll() is not None:
            break
        time.sleep(0.5)

    raise RuntimeError(f"Shield service failed to become healthy on {host}:{port}; check {LOG_FILE}")


def stop_background_service(host: str = "127.0.0.1", port: int = 8787) -> None:
    if sys.platform == "darwin" and LAUNCH_AGENT_PLIST.exists():
        uid = os.getuid()
        subprocess.run(["launchctl", "bootout", f"gui/{uid}/{LAUNCH_AGENT_LABEL}"], capture_output=True)
        subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(LAUNCH_AGENT_PLIST)], capture_output=True)
        LAUNCH_AGENT_PLIST.unlink(missing_ok=True)
    elif sys.platform.startswith("linux") and SYSTEMD_UNIT_PATH.exists():
        subprocess.run(["systemctl", "--user", "disable", "--now", "polaris-mist.service"], capture_output=True)
        SYSTEMD_UNIT_PATH.unlink(missing_ok=True)

    _stop_pid_file_daemon()
    if _get_health(host, port) is not None:
        _stop_orphan_shield_on_port(port)


def _ensure_daemon_up(host: str, port: int, model: str, device: str | None) -> tuple[dict[str, Any], str]:
    h = _get_health(host, port)
    if h is not None:
        return h, "already running"
    from polaris_mist.shield import resolve_model_snapshot

    print(f"📦 Checking Polaris-Mist weights ({model})...", file=sys.stderr)
    resolve_model_snapshot(model)
    print(f"🚀 Starting local Polaris-Mist Shield daemon on {_shield_url(host, port)}...", file=sys.stderr)
    mode = start_background_service(host, port, model, device)
    h = _get_health(host, port) or {"device": "auto", "status": "ok"}
    return h, mode


# ---- CLI Commands ----

def cmd_agents(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    h = _get_health(args.host, args.port)
    agents = _discover_agents(url)
    if args.json:
        print(
            json.dumps(
                {"daemon_running": h is not None, "shield_url": url, "agents": agents},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    daemon_badge = f"RUNNING ({h.get('device', 'ok').upper()} @ {url})" if h else f"STOPPED ({url})"
    agy_mode = load_session_state().get("mode", "opt-in")
    print(f"🛡  Polaris-Mist Local Shield : {daemon_badge}\n")
    print(f"{'AGENT':<12} {'INSTALLED':<10} {'ROUTING':<22} {'HOW TO PROTECT'}")
    print("─" * 92)
    for row in agents:
        inst = "yes" if row["installed"] else "no"
        if row["globally_enabled"]:
            if row["agent"] == "antigravity":
                routing = "PROTECTED (all chats)" if agy_mode == "all" else "PROTECTED (#mist-on)"
            else:
                routing = "PROTECTED (global)"
        elif row["mode"] == "session-run":
            routing = "on-demand (run)"
        elif row["mode"] == "prompt-wrap":
            routing = "on-demand (wrap)"
        else:
            routing = "direct (unwired)"
        print(f"{row['agent']:<12} {inst:<10} {routing:<22} {row['how_to_use']}")
    return 0


def cmd_enable(args: argparse.Namespace) -> int:
    from polaris_mist.shield import resolve_model_snapshot

    url = _shield_url(args.host, args.port)

    # Resolve target agents to wire and unwire
    explicit_tokens: list[str] = []
    if args.agents_opt:
        explicit_tokens.extend(args.agents_opt)
    if args.only:
        explicit_tokens.extend(args.only)
    if args.targets:
        explicit_tokens.extend(args.targets)

    unwire_others = bool(args.only)
    selected: list[str]

    if args.daemon_only:
        selected = []
    elif explicit_tokens:
        parsed = _parse_agent_list(explicit_tokens, allow_special=True)
        if "none" in parsed:
            selected = []
        elif "all" in parsed:
            selected = list(WIRABLE_AGENTS)
        else:
            selected = parsed
    else:
        selected = list(DEFAULT_ENABLE_AGENTS)
        if _is_antigravity_present():
            selected.append("antigravity")

    explicit_unwire: set[str] = set()
    if args.no_codex:
        selected = [a for a in selected if a != "codex"]
        explicit_unwire.add("codex")
    if args.no_claude:
        selected = [a for a in selected if a != "claude"]
        explicit_unwire.add("claude")
    if args.no_antigravity:
        selected = [a for a in selected if a != "antigravity"]
        explicit_unwire.add("antigravity")
    if args.no_aider:
        selected = [a for a in selected if a != "aider"]
        explicit_unwire.add("aider")
    if unwire_others:
        for a in WIRABLE_AGENTS:
            if a not in selected:
                explicit_unwire.add(a)

    print(f"📦 [1/3] Checking model weights ({args.model})...")
    snap = resolve_model_snapshot(args.model)
    print(f"    ✓ Cached at {snap}")

    h = _get_health(args.host, args.port)
    if h is not None:
        mode = "already running"
    else:
        print(f"🚀 [2/3] Starting local Polaris-Mist Shield service on {url}...")
        mode = start_background_service(args.host, args.port, args.model, args.device)
        h = _get_health(args.host, args.port) or {"device": "auto"}

    print("🔗 [3/3] Updating Desktop Agent routing...")
    wired_desc: list[str] = []
    unwired_desc: list[str] = []

    for agent_key in selected:
        spec = AGENT_ADAPTERS[agent_key]
        spec["wire"](url)
        suffix = " (per-chat opt-in: send #mist-on in any chat)" if agent_key == "antigravity" else ""
        wired_desc.append(f"{spec['label']} -> {spec['config_path']}{suffix}")

    for agent_key in sorted(explicit_unwire):
        spec = AGENT_ADAPTERS[agent_key]
        if spec["unwire"](url):
            unwired_desc.append(f"{spec['label']} (restored direct connection)")

    print("\n" + "═" * 74)
    print(f"🛡  Polaris-Mist Shield is ENABLED ({h.get('device', 'ok').upper()} · {url})")
    print(f"   Service mode : {mode}")
    if wired_desc:
        for w in wired_desc:
            print(f"   ✓ Protected  : {w}")
    else:
        print("   ✓ Daemon-only: No global agent config files were modified.")
        print("                  Use `polaris-mist run <agent>` or `polaris-mist wrap <cli>` on demand.")
    for u in unwired_desc:
        print(f"   ↺ Unwired    : {u}")
    print("   • List & manage agents  : `polaris-mist agents`")
    print("   • Antigravity per-chat  : Send `#mist-on` / `#mist-off` in any Antigravity chat")
    print("   • Single-session run    : `polaris-mist run claude` / `polaris-mist run agy`")
    print("   • Inspect live activity : `polaris-mist audit`")
    print("   • Turn off anytime      : `polaris-mist disable [agent]`")
    print("═" * 74)
    return 0


def cmd_disable(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    raw_targets: list[str] = []
    if args.agents_opt:
        raw_targets.extend(args.agents_opt)
    if args.targets:
        raw_targets.extend(args.targets)

    partial_agents = _parse_agent_list(raw_targets, allow_special=True) if raw_targets else []
    if "all" in partial_agents:
        partial_agents = []

    if partial_agents:
        restored: list[str] = []
        for agent_key in partial_agents:
            if agent_key == "none":
                continue
            spec = AGENT_ADAPTERS[agent_key]
            if spec["unwire"](url):
                restored.append(f"{spec['label']} ({spec['config_path']})")
        print(f"↺  Updated per-agent routing (Shield daemon kept running at {url}):")
        if restored:
            for item in restored:
                print(f"   ✓ Restored direct connection: {item}")
        else:
            print("   • Selected agent(s) were already using direct connection.")
        return 0

    restored_all: list[str] = []
    for agent_key in WIRABLE_AGENTS:
        spec = AGENT_ADAPTERS[agent_key]
        if spec["unwire"](url):
            restored_all.append(str(spec["config_path"]))

    if args.keep_daemon:
        print(f"↺  All global agent configs restored; warm Shield daemon kept running at {url}.")
        for p in restored_all:
            print(f"   ✓ Restored {p}")
        return 0

    stop_background_service(args.host, args.port)
    print("🛑 Polaris-Mist Shield is DISABLED.")
    for p in restored_all:
        print(f"   ✓ Restored {p}")
    print("   ✓ Background service stopped.")
    return 0


def cmd_env(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    env_vars: dict[str, str] = {}
    if args.target in ("all", "openai"):
        env_vars["OPENAI_BASE_URL"] = f"{url}/v1"
    if args.target in ("all", "anthropic"):
        env_vars["ANTHROPIC_BASE_URL"] = url

    if args.shell == "json":
        print(json.dumps(env_vars, indent=2))
    elif args.shell == "fish":
        for k, v in env_vars.items():
            print(f"set -gx {k} {shlex.quote(v)};")
    elif args.shell == "powershell":
        for k, v in env_vars.items():
            print(f'$env:{k} = "{v}"')
    else:
        for k, v in env_vars.items():
            print(f"export {k}={shlex.quote(v)}")
    return 0


def _run_interactive_agy(
    resolved_bin: str,
    extra_args: list[str],
    child_env: dict[str, str],
    host: str,
    port: int,
) -> int:
    """Multi-turn interactive terminal chat over `agy --input-format stream-json --output-format stream-json`."""
    session_id = f"agy_run_{uuid.uuid4().hex[:16]}"
    env = dict(child_env)
    env["POLARIS_MIST_FORCE_ACTIVE"] = "1"
    env["POLARIS_MIST_SESSION_ID"] = session_id
    env["POLARIS_MIST_PRE_REDACTED"] = "1"

    cmd = [resolved_bin, "--input-format", "stream-json", "--output-format", "stream-json", *extra_args]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    print("🛡  Polaris-Mist Interactive Antigravity Session (type /exit or Ctrl-D to quit)", file=sys.stderr)
    turn_idx = 0
    try:
        while True:
            if proc.poll() is not None:
                break
            try:
                user_line = input("agy[mist]> ").strip()
            except EOFError:
                break
            if not user_line:
                continue
            if user_line.lower() in ("/exit", "/quit", "exit", "quit"):
                break

            red = _post_shield_json(
                host,
                port,
                "/local/redact",
                {"text": user_line, "session_id": session_id, "protocol": "run_agy"},
            )
            red_text = red["redacted_text"]
            if turn_idx == 0:
                red_text = WRAP_GUARD_NOTE + red_text
            turn_idx += 1
            if red.get("mentions"):
                print(f"   [🛡 Redacted {len(red['mentions'])} sensitive span(s) locally]", file=sys.stderr)

            msg_obj = {"event": "user", "message": {"content": red_text}}
            proc.stdin.write(json.dumps(msg_obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()

            while True:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    break
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    evt = json.loads(raw_line)
                except Exception:
                    continue
                etype = evt.get("event")
                if etype == "step_update":
                    su = evt.get("step_update") or {}
                    if su.get("step_type") == "tool" and su.get("state") == "ACTIVE" and su.get("tool_name"):
                        print(f"   [⚙ {su['tool_name']}]", file=sys.stderr)
                elif etype == "result":
                    res_obj = evt.get("result") or {}
                    resp_text = res_obj.get("response") or ""
                    if resp_text:
                        restored = _post_shield_json(
                            host,
                            port,
                            "/local/restore",
                            {"text": resp_text, "session_id": session_id, "sink": "INTERNAL_AUTHORIZED"},
                        )["restored_text"]
                        sys.stdout.write(restored if restored.endswith("\n") else restored + "\n")
                        sys.stdout.flush()
                    if res_obj.get("error"):
                        print(f"   [error] {res_obj['error']}", file=sys.stderr)
                    break
    except KeyboardInterrupt:
        print("", file=sys.stderr)
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.terminate()
    return proc.returncode or 0


def cmd_run(args: argparse.Namespace) -> int:
    cmd_tokens = list(args.cmd)
    if cmd_tokens and cmd_tokens[0] == "--":
        cmd_tokens = cmd_tokens[1:]
    if not cmd_tokens:
        print("Usage: polaris-mist run <agent_or_command> [args...]", file=sys.stderr)
        print("Examples:\n  polaris-mist run claude\n  polaris-mist run codex\n  polaris-mist run agy\n  polaris-mist run aider", file=sys.stderr)
        return 2

    _ensure_daemon_up(args.host, args.port, args.model, args.device)
    url = _shield_url(args.host, args.port)

    exe_name = cmd_tokens[0]
    resolved_bin = _find_binary(exe_name) or exe_name
    child_env = os.environ.copy()
    child_env["OPENAI_BASE_URL"] = f"{url}/v1"
    child_env["ANTHROPIC_BASE_URL"] = url
    bin_parent = str(Path(resolved_bin).parent)
    if bin_parent and bin_parent != ".":
        child_env["PATH"] = f"{bin_parent}{os.pathsep}{child_env.get('PATH', '')}"

    if Path(resolved_bin).name == "agy":
        rest_flags = cmd_tokens[1:]
        if any(
            t in ("-p", "--print", "--prompt") or t.startswith(("-p=", "--print=", "--prompt="))
            for t in rest_flags
        ):
            wrap_ns = argparse.Namespace(
                host=args.host,
                port=args.port,
                model=args.model,
                device=args.device,
                session=None,
                sink="INTERNAL_AUTHORIZED",
                cmd=cmd_tokens,
            )
            return cmd_wrap(wrap_ns)
        return _run_interactive_agy(resolved_bin, rest_flags, child_env, args.host, args.port)

    final_cmd = [resolved_bin, *cmd_tokens[1:]]
    # OpenAI Codex CLI reads `openai_base_url` from `~/.codex/config.toml`; `-c` overrides it for this run only.
    if Path(resolved_bin).name == "codex":
        final_cmd = [resolved_bin, "-c", f'openai_base_url="{url}/v1"', *cmd_tokens[1:]]

    return subprocess.call(final_cmd, env=child_env)


def cmd_wrap(args: argparse.Namespace) -> int:
    cmd_tokens = list(args.cmd)
    if cmd_tokens and cmd_tokens[0] == "--":
        cmd_tokens = cmd_tokens[1:]
    if not cmd_tokens:
        print('Usage: polaris-mist wrap <agy|gemini|cli> -p "your prompt" [extra flags...]', file=sys.stderr)
        return 2

    _ensure_daemon_up(args.host, args.port, args.model, args.device)
    exe_name = cmd_tokens[0]
    resolved_bin = _find_binary(exe_name) or exe_name
    session_id = args.session or f"{Path(resolved_bin).name}_wrap"
    protocol_tag = f"wrap_{Path(resolved_bin).name}"

    rest = list(cmd_tokens[1:])
    rewritten: list[str] = []
    redacted_applied = False

    def _redact_prompt(raw_text: str) -> str:
        res = _post_shield_json(
            args.host,
            args.port,
            "/local/redact",
            {"text": raw_text, "session_id": session_id, "protocol": protocol_tag},
        )
        return WRAP_GUARD_NOTE + res["redacted_text"]

    i = 0
    while i < len(rest):
        tok = rest[i]
        if not redacted_applied and tok in ("-p", "--print", "--prompt") and i + 1 < len(rest):
            rewritten.extend([tok, _redact_prompt(rest[i + 1])])
            redacted_applied = True
            i += 2
            continue
        if not redacted_applied and any(tok.startswith(prefix) for prefix in ("-p=", "--print=", "--prompt=")):
            flag, val = tok.split("=", 1)
            rewritten.append(f"{flag}={_redact_prompt(val)}")
            redacted_applied = True
            i += 1
            continue
        rewritten.append(tok)
        i += 1

    stdin_data: str | None = None
    if not redacted_applied:
        if not sys.stdin.isatty():
            raw_stdin = sys.stdin.read()
            if raw_stdin.strip():
                stdin_data = _redact_prompt(raw_stdin)
                redacted_applied = True
        elif len(rewritten) == 1 and not rewritten[0].startswith("-"):
            rewritten = ["-p", _redact_prompt(rewritten[0])]
            redacted_applied = True

    if not redacted_applied:
        print(
            f'Error: `{Path(resolved_bin).name}` requires a non-interactive prompt (-p / --prompt or piped stdin) for `polaris-mist wrap`.',
            file=sys.stderr,
        )
        return 2

    child_env = os.environ.copy()
    child_env["POLARIS_MIST_FORCE_ACTIVE"] = "1"
    child_env["POLARIS_MIST_SESSION_ID"] = session_id
    child_env["POLARIS_MIST_PRE_REDACTED"] = "1"
    bin_parent = str(Path(resolved_bin).parent)
    if bin_parent and bin_parent != ".":
        child_env["PATH"] = f"{bin_parent}{os.pathsep}{child_env.get('PATH', '')}"

    proc = subprocess.run(
        [resolved_bin, *rewritten],
        input=stdin_data,
        capture_output=True,
        text=True,
        env=child_env,
    )
    if proc.stdout:
        restored = _post_shield_json(
            args.host,
            args.port,
            "/local/restore",
            {"text": proc.stdout, "session_id": session_id, "sink": args.sink},
        )["restored_text"]
        sys.stdout.write(restored)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.returncode


def cmd_session(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    action = args.action
    if action == "list":
        state = load_session_state()
        h = _get_health(args.host, args.port)
        out = {
            "plugin_installed": is_antigravity_plugin_installed(),
            "plugin_dir": str(ANTIGRAVITY_PLUGIN_DIR),
            "daemon_running": h is not None,
            "shield_url": state.get("shield_url", url),
            "default_mode": state.get("mode", "opt-in"),
            "active_conversations": list((state.get("active_conversations") or {}).keys()),
            "muted_conversations": state.get("muted_conversations") or [],
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if action in ("on", "off"):
        conv_id = (args.target or os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
        if not conv_id:
            print(f"Usage: polaris-mist session {action} <conversation_id>", file=sys.stderr)
            return 2
        enabled = action == "on"
        set_conversation_enabled(conv_id, enabled)
        if enabled:
            try:
                _post_shield_json(args.host, args.port, "/local/warmup", {}, timeout=2.0)
            except Exception:
                pass
        status_word = "ENABLED" if enabled else "DISABLED"
        print(f"🛡  Polaris-Mist protection {status_word} for Antigravity conversation: {conv_id}")
        return 0

    if action == "mode":
        target_mode = (args.target or "").strip().lower()
        if target_mode not in ("opt-in", "all"):
            print("Usage: polaris-mist session mode <opt-in|all>", file=sys.stderr)
            return 2
        set_default_mode(target_mode)
        if target_mode == "all":
            try:
                _post_shield_json(args.host, args.port, "/local/warmup", {}, timeout=2.0)
            except Exception:
                pass
        desc = (
            "0ms passthrough by default; type #mist-on in any chat to enable"
            if target_mode == "opt-in"
            else "all Antigravity chats protected by default; type #mist-off to mute one"
        )
        print(f"🛡  Antigravity default session mode set to '{target_mode}' ({desc}).")
        return 0

    if action == "restore":
        raw_text = args.target if args.target is not None else sys.stdin.read()
        if not raw_text:
            print("Usage: polaris-mist session restore [--session <sid>] <text>", file=sys.stderr)
            return 2
        conv_env = (os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
        sid = args.session or (f"agy_{conv_env[:24]}" if conv_env else "desktop_default")
        res = _post_shield_json(
            args.host,
            args.port,
            "/local/restore",
            {"text": raw_text, "session_id": sid, "sink": "INTERNAL_AUTHORIZED"},
        )
        sys.stdout.write(res["restored_text"])
        if not res["restored_text"].endswith("\n"):
            sys.stdout.write("\n")
        return 0

    return 2


def cmd_status(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    h = _get_health(args.host, args.port)
    agy_state = load_session_state()
    out = {
        "daemon_running": h is not None,
        "shield_url": url,
        "codex_wired": is_codex_wired(url),
        "claude_code_wired": is_claude_wired(url),
        "antigravity_plugin_installed": is_antigravity_plugin_installed(),
        "antigravity_mode": agy_state.get("mode", "opt-in"),
        "antigravity_active_conversations": len(agy_state.get("active_conversations") or {}),
        "aider_wired": is_aider_wired(url),
        "launch_agent_installed": LAUNCH_AGENT_PLIST.exists(),
        "systemd_unit_installed": SYSTEMD_UNIT_PATH.exists(),
        "health": h,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if h is not None else 1


def cmd_audit(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    try:
        with _NO_PROXY_OPENER.open(f"{url}/local/audit", timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if args.limit and isinstance(data.get("audit"), list):
                data["audit"] = data["audit"][-args.limit :]
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0
    except Exception as exc:
        print(f"Shield daemon is not reachable at {url} ({exc}). Run `polaris-mist enable` first.", file=sys.stderr)
        return 1


def cmd_serve(args: argparse.Namespace) -> int:
    # Fast socket pre-check BEFORE importing torch/transformers or loading 170 model tensors onto MPS/ANE/CUDA.
    if not _can_bind_port(args.host, args.port):
        if _get_health(args.host, args.port) is not None:
            print(
                f"Polaris-Mist Shield is already running on {_shield_url(args.host, args.port)}; "
                "exiting cleanly without loading duplicate model weights.",
                file=sys.stderr,
            )
            return 0
        print(
            f"ERROR: Cannot bind {args.host}:{args.port} (address already in use); "
            "aborting before loading model weights.",
            file=sys.stderr,
        )
        return 1

    from polaris_mist.shield import serve_shield

    serve_shield(host=args.host, port=args.port, model_repo=args.model, device=args.device)
    return 0


def main() -> None:
    subcommands = {"agents", "enable", "disable", "session", "run", "wrap", "env", "status", "audit", "serve"}
    # Backward compatibility: `polaris-mist --text "..." --redact` delegates directly to pipeline CLI
    if len(sys.argv) > 1 and sys.argv[1] not in subcommands and sys.argv[1] not in ("-h", "--help"):
        from polaris_mist.pipeline import main as pipeline_main

        pipeline_main()
        return

    ap = argparse.ArgumentParser(
        prog="polaris-mist",
        description="Polaris-Mist: Per-Agent Local Privacy Shield for Desktop AI Agents & Semantic Redaction CLI",
    )
    sub = ap.add_subparsers(dest="command")

    p_ag = sub.add_parser("agents", help="List installed local AI agents and their current shield routing status")
    p_ag.add_argument("--host", default="127.0.0.1")
    p_ag.add_argument("--port", type=int, default=8787)
    p_ag.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    p_en = sub.add_parser("enable", help="Start background daemon and enable protection for selected agents")
    p_en.add_argument(
        "targets",
        nargs="*",
        help="Optional agent names to wire (codex, claude, antigravity, aider, all, none). Default: codex claude (+ antigravity if installed)",
    )
    p_en.add_argument("--agents", dest="agents_opt", action="append", help="Comma-separated agents to enable (e.g. claude,antigravity)")
    p_en.add_argument("--only", action="append", help="Enable ONLY these agent(s) and unwire any other previously wired agents")
    p_en.add_argument("--daemon-only", action="store_true", help="Start background daemon without modifying any global agent config files")
    p_en.add_argument("--host", default="127.0.0.1")
    p_en.add_argument("--port", type=int, default=8787)
    p_en.add_argument("--model", default="RightWayAI/Polaris-Mist")
    p_en.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])
    p_en.add_argument("--no-codex", action="store_true", help="Exclude (and unwire) ~/.codex/config.toml")
    p_en.add_argument("--no-claude", action="store_true", help="Exclude (and unwire) ~/.claude/settings.json")
    p_en.add_argument("--no-antigravity", action="store_true", help="Exclude (and uninstall) ~/.gemini/config/plugins/polaris-mist")
    p_en.add_argument("--no-aider", action="store_true", help="Exclude (and unwire) ~/.aider.conf.yml")

    p_dis = sub.add_parser("disable", help="Unwire specific agent(s) or stop the background shield completely")
    p_dis.add_argument(
        "targets",
        nargs="*",
        help="Optional agent(s) to unwire (e.g. `polaris-mist disable codex` keeps daemon & other agents active)",
    )
    p_dis.add_argument("--agents", dest="agents_opt", action="append", help="Comma-separated agent(s) to unwire")
    p_dis.add_argument("--keep-daemon", action="store_true", help="Unwire all global agent configs while keeping the warm daemon running")
    p_dis.add_argument("--host", default="127.0.0.1")
    p_dis.add_argument("--port", type=int, default=8787)

    p_sess = sub.add_parser("session", help="Manage per-conversation Antigravity protection (`list`, `on`, `off`, `mode`, `restore`)")
    p_sess.add_argument("action", choices=["list", "on", "off", "mode", "restore"])
    p_sess.add_argument("target", nargs="?", default=None, help="Conversation ID (for on/off), mode (opt-in|all), or text (for restore)")
    p_sess.add_argument("--session", default=None, help="Session vault ID override for `restore`")
    p_sess.add_argument("--host", default="127.0.0.1")
    p_sess.add_argument("--port", type=int, default=8787)

    p_run = sub.add_parser("run", help="Launch a single agent session through the shield (`claude`, `codex`, `agy`, `aider`, `opencode`)")
    p_run.add_argument("--host", default="127.0.0.1")
    p_run.add_argument("--port", type=int, default=8787)
    p_run.add_argument("--model", default="RightWayAI/Polaris-Mist")
    p_run.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, help="Command and arguments to launch (e.g. `claude`, `codex`, `aider`)")

    p_wrap = sub.add_parser("wrap", help="Wrap closed-protocol headless CLIs (`agy`, `gemini`) via warm prompt redaction & restoration")
    p_wrap.add_argument("--host", default="127.0.0.1")
    p_wrap.add_argument("--port", type=int, default=8787)
    p_wrap.add_argument("--model", default="RightWayAI/Polaris-Mist")
    p_wrap.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])
    p_wrap.add_argument("--session", default=None, help="Session ID for deterministic pseudonym continuity across turns")
    p_wrap.add_argument(
        "--sink",
        default="INTERNAL_AUTHORIZED",
        choices=["INTERNAL_AUTHORIZED", "PUBLIC_TELEMETRY"],
        help="Rehydration sink policy (default: INTERNAL_AUTHORIZED)",
    )
    p_wrap.add_argument("cmd", nargs=argparse.REMAINDER, help='CLI command to wrap (e.g. `agy -p "..."` or `gemini -p "..."`)')

    p_env = sub.add_parser("env", help='Print shell environment exports (`eval "$(polaris-mist env)"`)')
    p_env.add_argument("--host", default="127.0.0.1")
    p_env.add_argument("--port", type=int, default=8787)
    p_env.add_argument("--shell", default="sh", choices=["sh", "fish", "powershell", "json"])
    p_env.add_argument("--target", default="all", choices=["all", "openai", "anthropic"])

    p_st = sub.add_parser("status", help="Show shield status and protected agents")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8787)

    p_au = sub.add_parser("audit", help="Show recent redacted agent requests (zero plaintext secrets stored)")
    p_au.add_argument("--host", default="127.0.0.1")
    p_au.add_argument("--port", type=int, default=8787)
    p_au.add_argument("--limit", type=int, default=20, help="Maximum recent entries to show (default: 20)")

    p_sv = sub.add_parser("serve", help="Run shield proxy server in foreground")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8787)
    p_sv.add_argument("--model", default="RightWayAI/Polaris-Mist")
    p_sv.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])

    args = ap.parse_args()
    if args.command == "agents":
        raise SystemExit(cmd_agents(args))
    if args.command == "enable":
        raise SystemExit(cmd_enable(args))
    if args.command == "disable":
        raise SystemExit(cmd_disable(args))
    if args.command == "session":
        raise SystemExit(cmd_session(args))
    if args.command == "run":
        raise SystemExit(cmd_run(args))
    if args.command == "wrap":
        raise SystemExit(cmd_wrap(args))
    if args.command == "env":
        raise SystemExit(cmd_env(args))
    if args.command == "status":
        raise SystemExit(cmd_status(args))
    if args.command == "audit":
        raise SystemExit(cmd_audit(args))
    if args.command == "serve":
        raise SystemExit(cmd_serve(args))

    ap.print_help()


if __name__ == "__main__":
    main()
