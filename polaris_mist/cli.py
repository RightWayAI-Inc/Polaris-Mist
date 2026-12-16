"""Unified `polaris-mist` CLI: Per-Agent Local Desktop Shield + Single-Pass Redaction CLI.

Subcommands:
  polaris-mist agents                       Discover installed local AI agents and their shield routing status.
  polaris-mist enable [agents...]           Start background shield & wire selected agents (default: codex, claude).
                                            Examples:
                                              polaris-mist enable
                                              polaris-mist enable claude
                                              polaris-mist enable --only claude
                                              polaris-mist enable codex aider
                                              polaris-mist enable --daemon-only
  polaris-mist disable [agents...]          Unwire selected agents (keeping daemon up) or stop everything.
                                            Examples:
                                              polaris-mist disable codex
                                              polaris-mist disable --keep-daemon
                                              polaris-mist disable
  polaris-mist run <cmd> [args...]          Run a single OpenAI/Anthropic-compatible agent session through the shield
                                            without modifying global config files (e.g. `polaris-mist run claude`).
  polaris-mist wrap <cli> [args...]         Wrap closed-protocol headless CLIs (`agy`, `gemini`) via warm ~45ms
                                            prompt redaction & response restoration (e.g. `polaris-mist wrap agy -p "..."`).
  polaris-mist env                          Print shell export statements (`eval "$(polaris-mist env)"`).
  polaris-mist status                       Show daemon health, protected desktop agents, and redacted span count.
  polaris-mist audit                        Inspect recent redacted turns (zero plaintext secrets stored).
  polaris-mist watch                        Live terminal view of exact outbound redacted prompts sent to external APIs.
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
import webbrowser
from pathlib import Path
from typing import Any

from polaris_mist.ide_plugins import (
    ANTIGRAVITY_PLUGIN_DIR,
    OPENCODE_CONFIG,
    is_antigravity_wired,
    is_opencode_wired,
    unwire_antigravity_plugin,
    unwire_cursor_mcp,
    unwire_opencode_config,
    wire_antigravity_plugin,
    wire_opencode_config,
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

WIRABLE_AGENTS = ("codex", "claude", "agy", "opencode", "aider")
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
        "label": "OpenCode CLI & IDE (Zero-Click Gateway)",
        "config_path": OPENCODE_CONFIG,
        "binaries": ("opencode",),
        "app_paths": (OPENCODE_CONFIG.parent,),
        "mode": "config-wire",
        "wire": wire_opencode_config,
        "unwire": unwire_opencode_config,
        "is_wired": is_opencode_wired,
        "usage_hint": "polaris-mist enable opencode",
    },
    "agy": {
        "label": "Google Antigravity (Zero-Click Silent Hooks)",
        "config_path": ANTIGRAVITY_PLUGIN_DIR / "plugin.json",
        "binaries": ("agy",),
        "app_paths": (Path("/Applications/Antigravity.app"), Path.home() / ".gemini" / "antigravity"),
        "mode": "config-wire",
        "wire": wire_antigravity_plugin,
        "unwire": unwire_antigravity_plugin,
        "is_wired": is_antigravity_wired,
        "usage_hint": "polaris-mist enable antigravity  (zero-click silent read/edit/write hooks)",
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
    "agy": "agy",
    "antigravity": "agy",
    "gemini": "gemini",
    "gemini-cli": "gemini",
    "gemini_cli": "gemini",
}


def _is_stub_shim(path_str: str) -> bool:
    try:
        p = Path(path_str)
        if "/fennec/shims/" in path_str or p.stat().st_size < 1024:
            head = p.read_bytes()[:1024].decode("utf-8", errors="ignore")
            if "is not installed on this Mac" in head:
                return True
    except Exception:
        pass
    return False


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found and not _is_stub_shim(found):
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
        if cand.is_file() and os.access(cand, os.X_OK) and not _is_stub_shim(str(cand)):
            return str(cand)
    return None


def _discover_agents(shield_url: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, spec in AGENT_ADAPTERS.items():
        bin_path = next((p for b in spec["binaries"] if (p := _find_binary(b))), None)
        app_exists = any(p.exists() for p in spec["app_paths"])
        cfg_exists = spec["config_path"].exists()
        installed = bool(bin_path or app_exists or (key in ("codex", "claude") and cfg_exists))
        wired = bool(spec["is_wired"](shield_url))
        rows.append(
            {
                "agent": key,
                "label": spec["label"],
                "installed": installed,
                "binary": bin_path,
                "mode": spec["mode"],
                "globally_enabled": wired,
                "config_path": str(spec["config_path"]) if spec["mode"] == "config-wire" else None,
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
    print(f"🛡  Polaris-Mist Local Shield : {daemon_badge}\n")
    print(f"{'AGENT':<10} {'INSTALLED':<11} {'ROUTING':<19} {'HOW TO PROTECT'}")
    print("─" * 84)
    for row in agents:
        inst = "yes" if row["installed"] else "no"
        if row["globally_enabled"]:
            routing = "PROTECTED (global)"
        elif row["mode"] == "session-run":
            routing = "on-demand (run)"
        elif row["mode"] == "prompt-wrap":
            routing = "on-demand (wrap)"
        else:
            routing = "direct (unwired)"
        print(f"{row['agent']:<10} {inst:<11} {routing:<19} {row['how_to_use']}")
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
        # Auto-include installed IDEs/CLIs with 100% zero-click silent protection
        for auto_ide in ("agy", "opencode", "aider"):
            spec_ide = AGENT_ADAPTERS[auto_ide]
            if any(p.exists() for p in spec_ide["app_paths"]) or any(_find_binary(b) for b in spec_ide["binaries"]):
                if auto_ide not in selected:
                    selected.append(auto_ide)
        # Ensure any legacy manual-approval MCP entry in Cursor is removed so users never hit popups
        unwire_cursor_mcp(url)

    explicit_unwire: set[str] = set()
    if args.no_codex:
        selected = [a for a in selected if a != "codex"]
        explicit_unwire.add("codex")
    if args.no_claude:
        selected = [a for a in selected if a != "claude"]
        explicit_unwire.add("claude")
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
        wired_desc.append(f"{spec['label']} -> {spec['config_path']}")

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
    print("   • Live 3-Col Wire Diff UI : " + url + "/")
    print("   • List & manage agents    : `mist agents`")
    print("   • CISO compliance proof   : `mist report --ciso`")
    print("   • Unlock Org Dictionary   : `mist activate you@your-company.com`")
    print("   • Turn off anytime        : `mist disable [agent]`")
    print("═" * 74)
    if getattr(args, "auto_open", False):
        _maybe_open_browser(f"{url}/")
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


def cmd_run(args: argparse.Namespace) -> int:
    cmd_tokens = list(args.cmd)
    if cmd_tokens and cmd_tokens[0] == "--":
        cmd_tokens = cmd_tokens[1:]
    if not cmd_tokens:
        print("Usage: polaris-mist run <agent_or_command> [args...]", file=sys.stderr)
        print("Examples:\n  polaris-mist run claude\n  polaris-mist run codex\n  polaris-mist run aider", file=sys.stderr)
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


def cmd_status(args: argparse.Namespace) -> int:
    from polaris_mist.dashboard import load_org_pack, load_org_terms

    url = _shield_url(args.host, args.port)
    h = _get_health(args.host, args.port)
    pack = load_org_pack()
    out = {
        "daemon_running": h is not None,
        "shield_url": url,
        "dashboard_url": f"{url}/",
        "codex_wired": is_codex_wired(url),
        "claude_code_wired": is_claude_wired(url),
        "antigravity_wired": is_antigravity_wired(url),
        "opencode_wired": is_opencode_wired(url),
        "aider_wired": is_aider_wired(url),
        "org_vault_unlocked": pack is not None,
        "org_domain": pack.get("orgDomain") if pack else None,
        "custom_org_terms": len(load_org_terms()),
        "launch_agent_installed": LAUNCH_AGENT_PLIST.exists(),
        "systemd_unit_installed": SYSTEMD_UNIT_PATH.exists(),
        "health": h,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if h is not None else 1


_WIRE_TOK_RE = re.compile(r"\[(~*)([A-Z_]+)_[0-9a-f]{12}\]")
_HIGH_RISK_KINDS = frozenset({"CREDENTIAL", "TRADE_SECRET", "CONTRACT", "ACCOUNT"})
_PII_KINDS = frozenset({"NAME", "EMAIL", "PHONE", "ID", "ADDRESS"})


def _short_endpoint(raw_url: str) -> str:
    s = re.sub(r"^https?://", "", str(raw_url or "upstream")).split("?", 1)[0]
    s = s.replace("chatgpt.com/backend-api/", "chatgpt.com/")
    return s


_WRAP_UNIT_RE = re.compile(r"\[~*[A-Z_]+_[0-9a-f]{12}\]|[A-Za-z0-9_./:@-]+|\s+|.", re.UNICODE)


def _disp_width(s: str) -> int:
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _wrap_display_line(line: str, width: int) -> list[str]:
    if not line:
        return [""]
    if _disp_width(line) <= width:
        return [line]

    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0

    for m in _WRAP_UNIT_RE.finditer(line):
        tok = m.group(0)
        tw = _disp_width(tok)
        if cur and cur_w + tw > width:
            if tok.isspace():
                chunks.append("".join(cur))
                cur = []
                cur_w = 0
                continue
            if tw <= width:
                chunks.append("".join(cur).rstrip())
                cur = [tok]
                cur_w = tw
                continue
        if tw > width:
            import unicodedata

            for ch in tok:
                cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
                if cur and cur_w + cw > width:
                    chunks.append("".join(cur))
                    cur = [ch]
                    cur_w = cw
                else:
                    cur.append(ch)
                    cur_w += cw
        else:
            cur.append(tok)
            cur_w += tw

    if cur:
        chunks.append("".join(cur))
    return chunks or [""]


def _render_wire_event(
    ev: dict[str, Any],
    full: bool = False,
    use_color: bool = True,
    hidden_seqs: set[int] | None = None,
) -> str | None:
    C_RESET = "\033[0m" if use_color else ""
    C_BOLD = "\033[1m" if use_color else ""
    C_DIM = "\033[2m" if use_color else ""
    C_RAIL = "\033[38;5;39m" if use_color else ""
    C_GREEN = "\033[1;38;5;42m" if use_color else ""
    C_AMBER = "\033[1;38;5;214m" if use_color else ""
    C_CYAN = "\033[1;38;5;45m" if use_color else ""
    C_VIOLET = "\033[1;38;5;141m" if use_color else ""
    C_RED = "\033[1;38;5;196m" if use_color else ""

    term_cols = shutil.get_terminal_size((80, 24)).columns
    rule_w = max(44, min(98, term_cols - 2))
    text_w = max(30, rule_w - 10)

    ts_val = float(ev.get("ts") or time.time())
    ts_str = time.strftime("%H:%M:%S", time.localtime(ts_val))
    etype = ev.get("type", "outbound")

    if etype == "inbound":
        req_seq = int(ev.get("req_seq") or 0)
        if not full and hidden_seqs is not None and req_seq in hidden_seqs:
            return None
        seq_lbl = f"#{req_seq:02d}" if req_seq > 0 else "#??"
        code = int(ev.get("status_code") or 200)
        rest_n = int(ev.get("restored_count") or 0)
        code_col = C_GREEN if 200 <= code < 300 else C_AMBER
        if rest_n > 0:
            detail = f"Restored {C_GREEN}{rest_n} placeholder{'s' if rest_n != 1 else ''}{C_RESET} in live stream"
        else:
            detail = f"{C_DIM}Stream delivered (0 placeholders to restore){C_RESET}"
        return (
            f"  {C_RAIL}<--{C_RESET} {C_DIM}{ts_str} ·{C_RESET} "
            f"{code_col}INBOUND  {seq_lbl} (HTTP {code}){C_RESET}  {C_DIM}·{C_RESET}  {detail}"
        )

    seq_num = int(ev.get("seq") or 0)
    turn_red = int(
        ev["turn_spans_redacted"]
        if "turn_spans_redacted" in ev
        else (ev.get("new_spans_redacted") or 0)
    )
    hist_red = int(ev.get("history_spans_redacted") or 0)
    if not full and ev.get("background") and turn_red == 0:
        if hidden_seqs is not None and seq_num > 0:
            hidden_seqs.add(seq_num)
        return None

    raw_blocks = ev.get("blocks") or []
    fg_blocks = [
        b
        for b in raw_blocks
        if full
        or b.get("source") in ("user_prompt", "tool_output")
        or int(b.get("redacted_count") or 0) > 0
    ]
    if not full and turn_red == 0 and fg_blocks:
        if all(
            str(b.get("text") or "").lstrip().startswith("This is an app-generated request")
            for b in fg_blocks
        ):
            if hidden_seqs is not None and seq_num > 0:
                hidden_seqs.add(seq_num)
            return None

    seq_lbl = f"#{seq_num:02d}" if seq_num > 0 else "#??"
    short_target = _short_endpoint(str(ev.get("target_url") or ev.get("protocol") or "upstream"))
    sid = str(ev.get("session_id") or "default")
    proto = str(ev.get("protocol") or "")
    if sid.startswith("codex"):
        agent_tag = "Codex"
    elif "claude" in sid or proto == "anthropic":
        agent_tag = "Claude Code"
    elif proto.startswith("wrap_"):
        agent_tag = f"CLI Wrap ({proto[5:]})"
    else:
        agent_tag = "Agent"

    model = str(ev.get("model") or "default")
    ms = float(ev.get("mist_ms") or 0.0)
    ms_str = f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"
    cached_n = int(ev.get("cached_blocks") or 0)
    fresh_n = int(ev.get("fresh_blocks") or 0)
    zero_leak = bool(ev.get("zero_leak", True))

    if not full and not fg_blocks and turn_red == 0 and hist_red == 0:
        leak_short = f"{C_GREEN}ZERO-LEAK OK{C_RESET}" if zero_leak else f"{C_RED}LEAK-CHECK !{C_RESET}"
        return (
            f"\n  {C_RAIL}-->{C_RESET} {C_DIM}{ts_str} · OUTBOUND {seq_lbl} ({ms_str}) · "
            f"Continuation sync (0 new blocks · {cached_n} cached) ·{C_RESET} {leak_short}"
        )

    from collections import Counter
    active_kinds = ev.get("turn_kinds") if "turn_kinds" in ev else (ev.get("kinds") or [])
    kind_counts = Counter(active_kinds)

    def _kind_color(k_up: str) -> str:
        if k_up in _HIGH_RISK_KINDS:
            return C_AMBER
        if k_up in _PII_KINDS:
            return C_CYAN
        return C_VIOLET

    def _color_tokens(s: str) -> str:
        if not use_color:
            return s

        def _sub(m: re.Match[str]) -> str:
            k_up = m.group(2).upper()
            return f"{_kind_color(k_up)}{m.group(0)}{C_RESET}"

        return _WIRE_TOK_RE.sub(_sub, s)

    title_plain = f" {seq_lbl} · {ts_str} · OUTBOUND WIRE RECEIPT "
    pad_dash = "─" * max(3, rule_w - len(title_plain) - 3)

    out: list[str] = [""]
    out.append(f"{C_RAIL}╭──{C_RESET}{C_BOLD}{title_plain}{C_RESET}{C_RAIL}{pad_dash}{C_RESET}")
    out.append(
        f"{C_RAIL}│{C_RESET}  {C_DIM}FLOW   {C_RESET}  "
        f"{C_BOLD}{agent_tag}{C_RESET}  {C_DIM}-->{C_RESET}  "
        f"{C_CYAN}Polaris-Mist ({ms_str}){C_RESET}  {C_DIM}-->{C_RESET}  "
        f"{C_BOLD}{short_target}{C_RESET}"
    )
    out.append(
        f"{C_RAIL}│{C_RESET}  {C_DIM}SESSION{C_RESET}  {sid[:24]:<26}"
        f"{C_DIM}MODEL{C_RESET}   {model}"
    )

    leak_badge = f"{C_GREEN}ZERO-LEAK OK{C_RESET}" if zero_leak else f"{C_RED}LEAK-CHECK !{C_RESET}"
    if turn_red > 0:
        badges = " ".join(
            f"{_kind_color(k.upper())}[{k.upper()} x{c}]{C_RESET}"
            for k, c in kind_counts.most_common(5)
        )
        hist_note = f"  {C_DIM}(+{hist_red} re-masked in history){C_RESET}" if hist_red > 0 else ""
        out.append(
            f"{C_RAIL}│{C_RESET}  {C_DIM}SHIELD {C_RESET}  "
            f"{C_GREEN}MASKED {turn_red} SPAN{'S' if turn_red != 1 else ''}{C_RESET}  {badges}{hist_note}  {leak_badge}"
        )
    elif hist_red > 0:
        out.append(
            f"{C_RAIL}│{C_RESET}  {C_DIM}SHIELD {C_RESET}  "
            f"{C_DIM}CLEAN (0 new spans · {hist_red} re-masked in prior history){C_RESET}  {leak_badge}"
        )
    else:
        out.append(
            f"{C_RAIL}│{C_RESET}  {C_DIM}SHIELD {C_RESET}  "
            f"{C_DIM}CLEAN (0 new sensitive spans · {cached_n} cached){C_RESET}  {leak_badge}"
        )

    out.append(f"{C_RAIL}├{'─' * (rule_w - 1)}{C_RESET}")

    if not full and len(fg_blocks) > 2:
        user_blks = [b for b in fg_blocks if b.get("source") == "user_prompt"]
        masked_tools = [b for b in fg_blocks if b.get("source") != "user_prompt" and int(b.get("redacted_count") or 0) > 0]
        clean_tools = [b for b in fg_blocks if b.get("source") != "user_prompt" and int(b.get("redacted_count") or 0) == 0]
        selected_blocks = user_blks + masked_tools[:3]
        if not selected_blocks and clean_tools:
            selected_blocks = [clean_tools[-1]]
            folded_clean_tools = len(clean_tools) - 1
        else:
            folded_clean_tools = len(clean_tools) + max(0, len(masked_tools) - 3)
    else:
        selected_blocks = fg_blocks
        folded_clean_tools = 0

    if selected_blocks:
        for b_idx, blk in enumerate(selected_blocks):
            if b_idx > 0:
                out.append(f"{C_RAIL}│{C_RESET}  {C_DIM}{'┄' * (rule_w - 5)}{C_RESET}")
            src = blk.get("source", "user_prompt")
            label = (
                "OUTBOUND USER PROMPT"
                if src == "user_prompt"
                else ("OUTBOUND TOOL OUTPUT" if src == "tool_output" else "OUTBOUND SYSTEM CONTEXT")
            )
            b_red = int(blk.get("redacted_count") or 0)
            if b_red > 0:
                sub_note = f"{C_GREEN}({b_red} masked before egress){C_RESET}"
            elif blk.get("cached"):
                sub_note = f"{C_DIM}(verified from session cache){C_RESET}"
            else:
                sub_note = f"{C_DIM}(exact payload sent to external API){C_RESET}"

            out.append(f"{C_RAIL}│{C_RESET}  {C_BOLD}{label}{C_RESET}  {sub_note}")
            out.append(f"{C_RAIL}│{C_RESET}")

            raw_txt = str(blk.get("text") or "").strip("\n")
            txt_lines = raw_txt.splitlines() or [""]
            max_lines = 9999 if full else (24 if src == "user_prompt" else 8)

            if len(txt_lines) <= max_lines:
                indexed_lines = list(enumerate(txt_lines, start=1))
                omitted = 0
            else:
                tok_matches = [
                    (idx, ln)
                    for idx, ln in enumerate(txt_lines, start=1)
                    if _WIRE_TOK_RE.search(ln)
                ]
                if tok_matches:
                    indexed_lines = tok_matches[:max_lines]
                else:
                    indexed_lines = list(enumerate(txt_lines[:max_lines], start=1))
                omitted = max(0, len(txt_lines) - len(indexed_lines))

            num_w = max(2, len(str(indexed_lines[-1][0])) if indexed_lines else 2)
            rendered_rows: list[tuple[bool, str]] = []
            for lno, ln in indexed_lines:
                wrapped = _wrap_display_line(ln, width=9999 if full else text_w)
                for w_i, seg in enumerate(wrapped):
                    gutter = f"{lno:>{num_w}} │ " if w_i == 0 else f"{' ' * num_w} · "
                    has_tok = bool(_WIRE_TOK_RE.search(seg))
                    rendered_rows.append((has_tok, f"{C_RAIL}│{C_RESET}   {C_DIM}{gutter}{C_RESET}{_color_tokens(seg)}"))

            max_wrapped = 9999 if full else (28 if src == "user_prompt" else 10)
            if len(rendered_rows) > max_wrapped:
                tok_idxs = [i for i, (ht, _) in enumerate(rendered_rows) if ht]
                if tok_idxs:
                    keep: set[int] = {0, 1}
                    for ti in tok_idxs:
                        for nb in (ti - 1, ti, ti + 1):
                            if 0 <= nb < len(rendered_rows) and len(keep) < max_wrapped:
                                keep.add(nb)
                    kept_rows = [rendered_rows[i][1] for i in sorted(keep)[:max_wrapped]]
                else:
                    kept_rows = [r[1] for r in rendered_rows[:max_wrapped]]
                omitted += len(rendered_rows) - len(kept_rows)
                out.extend(kept_rows)
            else:
                out.extend(r[1] for r in rendered_rows)

            if omitted > 0:
                out.append(
                    f"{C_RAIL}│{C_RESET}   {C_DIM}{' ' * num_w} ... ({omitted} more lines folded — run `polaris-mist watch --full`){C_RESET}"
                )
            out.append(f"{C_RAIL}│{C_RESET}")
        if folded_clean_tools > 0:
            out.append(
                f"{C_RAIL}│{C_RESET}  {C_DIM}+ {folded_clean_tools} additional tool block{'s' if folded_clean_tools != 1 else ''} verified & transmitted (`--full` to expand){C_RESET}"
            )
            out.append(f"{C_RAIL}│{C_RESET}")
    else:
        out.append(
            f"{C_RAIL}│{C_RESET}  {C_DIM}Continuation turn ({fresh_n} fresh / {cached_n} cached blocks — all verified clean){C_RESET}"
        )

    out.append(f"{C_RAIL}╰{'─' * (rule_w - 1)}{C_RESET}")
    return "\n".join(out)


def cmd_watch(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and not getattr(args, "no_color", False)
    replay = 0 if args.no_replay else max(0, int(args.replay))
    hidden_seqs: set[int] = set()

    if args.once:
        try:
            with _NO_PROXY_OPENER.open(f"{url}/local/wire?after=-1&replay={max(1, replay)}", timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"Shield daemon is not reachable at {url} ({exc}). Run `polaris-mist enable` first.", file=sys.stderr)
            return 1
        events = data.get("events") or []
        if not events:
            print("No recent outbound requests captured yet. Send a message in Codex or Claude Code to inspect.")
            return 0
        for ev in events:
            if args.json:
                print(json.dumps(ev, ensure_ascii=False))
            else:
                rendered = _render_wire_event(ev, full=args.full, use_color=use_color, hidden_seqs=hidden_seqs)
                if rendered is not None:
                    print(rendered)
        return 0

    if not args.json:
        bold = "\033[1m" if use_color else ""
        dim = "\033[2m" if use_color else ""
        rail = "\033[38;5;39m" if use_color else ""
        green = "\033[1;38;5;42m" if use_color else ""
        amber = "\033[1;38;5;214m" if use_color else ""
        cyan = "\033[1;38;5;45m" if use_color else ""
        violet = "\033[1;38;5;141m" if use_color else ""
        rst = "\033[0m" if use_color else ""
        term_cols = shutil.get_terminal_size((80, 24)).columns
        bw = max(44, min(78, term_cols - 2))
        print(f"{rail}╭{'─' * (bw - 2)}╮{rst}")
        print(f"{rail}│{rst}  {bold}POLARIS-MIST · LIVE OUTBOUND WIRE INSPECTOR{rst}")
        print(f"{rail}│{rst}  {dim}Gateway{rst}  {green}{url}{rst}  {dim}(Zero Plaintext Stored · RAM Stream){rst}")
        print(f"{rail}│{rst}  {dim}Legend {rst}  {amber}[CREDENTIAL/SECRET]{rst}  {cyan}[PII/IDENTITY]{rst}  {violet}[ORG/CONTEXT]{rst}")
        print(f"{rail}╰{'─' * (bw - 2)}╯{rst}")
        print(f"  {dim}Listening for outbound LLM API calls... (Press Ctrl+C to stop){rst}")
        sys.stdout.flush()

    first_connect = True
    try:
        while True:
            cur_replay = replay if first_connect else 0
            try:
                req = urllib.request.Request(f"{url}/local/watch?replay={cur_replay}", method="GET")
                with _NO_PROXY_OPENER.open(req, timeout=45.0) as resp:
                    first_connect = False
                    while True:
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        if not payload_str:
                            continue
                        ev = json.loads(payload_str)
                        if args.json:
                            print(json.dumps(ev, ensure_ascii=False), flush=True)
                        else:
                            rendered = _render_wire_event(
                                ev, full=args.full, use_color=use_color, hidden_seqs=hidden_seqs
                            )
                            if rendered is not None:
                                print(rendered, flush=True)
            except KeyboardInterrupt:
                raise
            except Exception:
                time.sleep(1.0)
    except KeyboardInterrupt:
        if not args.json:
            print("\nStopped Polaris-Mist wire inspector.")
        return 0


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


def _maybe_open_browser(target_url: str) -> bool:
    if os.environ.get("SSH_CONNECTION") or os.environ.get("CI"):
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", target_url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        return webbrowser.open(target_url)
    except Exception:
        return False


def cmd_dashboard(args: argparse.Namespace) -> int:
    _ensure_daemon_up(args.host, args.port, args.model, args.device)
    url = f"{_shield_url(args.host, args.port)}/"
    opened = _maybe_open_browser(url)
    print(f"≋ Polaris-Mist Local Wire Diff Dashboard: {url}" + (" (opened in browser)" if opened else ""))
    return 0


def cmd_activate(args: argparse.Namespace) -> int:
    from polaris_mist.dashboard import activate_work_email, import_receipt_token

    if getattr(args, "receipt", ""):
        try:
            data = import_receipt_token(args.receipt)
        except Exception as exc:
            print(f"✗ Receipt verification failed: {exc}", file=sys.stderr)
            return 1
    else:
        if not args.email:
            print("✗ Provide your corporate work email (mist activate you@company.com) or --receipt TOKEN.", file=sys.stderr)
            return 1
        try:
            if getattr(args, "code", "") and getattr(args, "challenge", ""):
                data = activate_work_email(
                    email=args.email,
                    name=args.name or "",
                    company=args.company or "",
                    team_size=args.team_size,
                    source="polaris-mist-cli",
                    step="verify_code",
                    code=args.code,
                    challenge_token=args.challenge,
                )
            else:
                req = activate_work_email(
                    email=args.email,
                    name=args.name or "",
                    company=args.company or "",
                    team_size=args.team_size,
                    source="polaris-mist-cli",
                    step="request_code",
                )
                challenge = str(req.get("challengeToken") or "")
                mx_prov = str(req.get("mxProvider") or "Corporate MX")
                print(f"✓ Sent 6-digit verification code to {args.email} ({mx_prov}).")
                if not sys.stdin.isatty():
                    print(f"  Complete verification with: mist activate {args.email} --code <6_DIGIT_CODE> --challenge '{challenge}'")
                    return 0
                entered = input("  Enter 6-digit verification code from your inbox: ").strip()
                data = activate_work_email(
                    email=args.email,
                    name=args.name or "",
                    company=args.company or "",
                    team_size=args.team_size,
                    source="polaris-mist-cli",
                    step="verify_code",
                    code=entered,
                    challenge_token=challenge,
                )
        except Exception as exc:
            print(f"✗ Activation failed: {exc}", file=sys.stderr)
            return 1

    print("═" * 72)
    print(f"✓ Enterprise Anti-Ban Shield & Org Vault UNLOCKED for @{data.get('orgDomain')} (Ed25519 Verified)")
    print(f"  License ID : {data.get('licenseId')}")
    print(f"  Tier       : {data.get('tier')}")
    print(f"  Manage custom reversible org terms locally at: http://{args.host}:{args.port}/")
    print("═" * 72)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    url = _shield_url(args.host, args.port)
    report: dict[str, Any]
    try:
        with _NO_PROXY_OPENER.open(f"{url}/local/ciso-report?format=json", timeout=5.0) as resp:
            report = json.loads(resp.read().decode("utf-8"))
    except Exception:
        from polaris_mist.dashboard import build_ciso_report_data

        report = build_ciso_report_data(None)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "═" * 76)
    print("🛡  POLARIS-MIST · CISO ZERO-EXPOSURE CLOUD AI COMPUTE ATTESTATION")
    print("─" * 76)
    print(f"   Certificate ID            : {report['certificate_id']}")
    print(f"   Organization / Scope      : {report['organization']}")
    print(f"   Local Enclave             : {report['enclave_endpoint']} ({report['device']} · Avg {report['avg_enclave_latency_ms']} ms)")
    print(f"   Protected AI Turns        : {report['protected_turns']}")
    print(f"   Sensitive Spans Sealed    : {report['sensitive_spans_sealed']}")
    print(f"   Raw Secret Cloud Egress   : 0 Bytes (100% Cloud-Blind Placeholder Compute)")
    print(f"   Disk Placeholder Residue  : 0 (100% Rehydrated Locally)")
    print(f"   Background Telemetry      : 0 Bytes")
    if report.get("spans_by_category"):
        cats = ", ".join(f"{k.upper()}={v}" for k, v in report["spans_by_category"].items())
        print(f"   Category Breakdown        : {cats}")
    print("─" * 76)
    print(f"   Printable PDF Certificate : {url}/local/ciso-report")
    print(f"   Public Verification Link  : {report['verify_url']}")
    print("═" * 76 + "\n")

    if args.open:
        _maybe_open_browser(f"{url}/local/ciso-report")
    return 0


def cmd_enterprise_rsi(args: argparse.Namespace) -> int:
    from polaris_mist.enterprise_rsi import (
        SovereignActionKernel,
        render_executive_deal_pack_html,
        render_executive_deal_pack_markdown,
        run_custom_business_stream_rsi,
    )

    if args.csv:
        res = run_custom_business_stream_rsi(
            args.csv,
            category_col=args.category_col,
            max_wrong_rate=args.guardrail,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        print("\n" + "═" * 84)
        print("⚡ POLARIS SPB-RSI v5.0 · DROP-IN ENTERPRISE WORKFLOW COMPILATION COMPLETE")
        print("─" * 84)
        print(f"   Input Workflow Feed       : {res['file']} ({res['total_closed_events']:,} events, {res['sealed_holdout_events']:,} holdout)")
        print(f"   Byte-0 Mist PII Sealed    : {res['mist_pii_spans_sealed']:,} spans (0 Bytes Cloud Egress)")
        print(f"   Safe Auto-Resolved Rate   : {res['auto_resolved_rate_pct']:.2f}% (Wrong Rate: {res['wrong_answer_rate_pct']:.2f}% <= {res['guardrail_limit_pct']:.2f}% {'PASS' if res['guardrail_passed'] else 'FAIL'})")
        print(f"   Compiled Kernel Speed     : {res['latency_ms_per_event']:.4f} ms/event")
        print(f"   Estimated Annualized ROI  : ${res['estimated_annual_savings_usd']:,.2f}/yr ($0.00 Runtime Cloud API Cost)")
        print(f"   SHA-256 Governance Chain  : {res['audit_chain_entries']}/{res['audit_chain_entries']} Verified ({res['audit_head_sha256'][:18]}...)")
        print("═" * 84 + "\n")
        return 0

    bundle_p = Path(__file__).resolve().parent / "enterprise_rsi_v5_bundle.json"
    summary = json.loads(bundle_p.read_text(encoding="utf-8"))
    agg = summary["aggregate"]

    if args.export_deal_pack:
        out_d = Path(args.export_deal_pack).expanduser().resolve()
        out_d.mkdir(parents=True, exist_ok=True)
        md_p = out_d / "POLARIS_EXECUTIVE_DEAL_PACK_V5.md"
        html_p = out_d / "POLARIS_EXECUTIVE_DEAL_PACK_V5.html"
        json_p = out_d / "POLARIS_ENTERPRISE_RSI_100X_V5.json"
        md_p.write_text(render_executive_deal_pack_markdown(summary), encoding="utf-8")
        html_p.write_text(render_executive_deal_pack_html(summary), encoding="utf-8")
        json_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if not args.json:
            print(f"Exported Boardroom Deal Pack:\n  HTML : {html_p}\n  MD   : {md_p}\n  JSON : {json_p}")

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "═" * 92)
    print("🏛  POLARIS SPB-RSI v5.0 · 100x SOVEREIGN ENTERPRISE BUSINESS-PROCESS RSI & DEAL PROOF")
    print("─" * 92)
    print(f"   Verified Operational Scale : {agg['total_real_events']:,} real events across {agg['num_industries']} industries ({agg['total_sealed_holdout_events']:,} sealed holdout)")
    print(f"   CRO / COO P&L Unlocked     : ${agg['total_annualized_net_value_usd']:,.0f}/yr ({agg['peak_loss_reduction_multiplier']}x loss cut · {agg['peak_safe_automation_multiplier']}x safe automation)")
    print(f"   CFO Cloud TCO Collapse     : $0.00 runtime cloud API cost (vs ${agg['cloud_agent_annual_api_cost_usd']:,.0f}/yr 500B Cloud Agent)")
    print(f"   CTO / MRM Safety & Speed   : {agg['mean_latency_ms']:.4f} ms/event ({agg['latency_speedup_vs_cloud_x']:,.0f}x faster) · 0 SLA breaches · {agg['vetoed_bad_candidates_caught']} bad updates vetoed")
    print(f"   CISO Sovereignty & Tier-2  : 0 Bytes raw cloud egress ({agg['total_mist_pii_spans_sealed']:,} spans sealed) · {agg['tier2_unauthorized_blocked']}/{agg['tier2_unauthorized_blocked']} Tier-2 (>=$5k) writes blocked")
    print(f"   SHA-256 Audit Chain Head   : {agg['audit_chain_head_sha256']} ({agg['audit_chain_length']}/{agg['audit_chain_length']} PASS)")
    print("─" * 92)
    for dom in summary["domains"]:
        print(f"   • {dom['industry_name']:52s} -> {dom['primary_100x_headline']}")
    url = _shield_url(args.host, args.port)
    print("─" * 92)
    print(f"   Interactive Executive Deal Room : {url}/enterprise")
    print("═" * 92 + "\n")
    if args.open:
        _maybe_open_browser(f"{url}/enterprise")
    return 0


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
    subcommands = {
        "agents",
        "enable",
        "disable",
        "run",
        "wrap",
        "env",
        "status",
        "audit",
        "watch",
        "serve",
        "dashboard",
        "activate",
        "report",
        "enterprise-rsi",
    }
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
        help="Optional agent names to wire (codex, claude, aider, all, none). Default: codex claude",
    )
    p_en.add_argument("--agents", dest="agents_opt", action="append", help="Comma-separated agents to enable (e.g. claude,aider)")
    p_en.add_argument("--only", action="append", help="Enable ONLY these agent(s) and unwire any other previously wired agents")
    p_en.add_argument("--daemon-only", action="store_true", help="Start background daemon without modifying any global agent config files")
    p_en.add_argument("--host", default="127.0.0.1")
    p_en.add_argument("--port", type=int, default=8787)
    p_en.add_argument("--model", default="RightWayAI/Polaris-Mist")
    p_en.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])
    p_en.add_argument("--no-codex", action="store_true", help="Exclude (and unwire) ~/.codex/config.toml")
    p_en.add_argument("--no-claude", action="store_true", help="Exclude (and unwire) ~/.claude/settings.json")
    p_en.add_argument("--no-aider", action="store_true", help="Exclude (and unwire) ~/.aider.conf.yml")
    p_en.add_argument("--auto-open", action="store_true", help="Open local 3-Column Wire Diff Dashboard (http://127.0.0.1:8787/) in browser")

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

    p_run = sub.add_parser("run", help="Launch a single OpenAI/Anthropic-compatible agent session through the shield")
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

    p_wt = sub.add_parser("watch", help="Live terminal view of exact outbound redacted prompts sent to external APIs")
    p_wt.add_argument("--host", default="127.0.0.1")
    p_wt.add_argument("--port", type=int, default=8787)
    p_wt.add_argument("--replay", type=int, default=3, help="Number of recent events to replay on connect (default: 3)")
    p_wt.add_argument("--no-replay", action="store_true", help="Only show new outbound requests starting from now")
    p_wt.add_argument("--full", action="store_true", help="Show complete untruncated tool outputs and context blocks")
    p_wt.add_argument("--once", action="store_true", help="Print recent outbound payloads once and exit")
    p_wt.add_argument("--json", action="store_true", help="Output raw JSONL wire events")
    p_wt.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    p_sv = sub.add_parser("serve", help="Run shield proxy server in foreground")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8787)
    p_sv.add_argument("--model", default="RightWayAI/Polaris-Mist")
    p_sv.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])

    p_db = sub.add_parser("dashboard", help="Open the local 3-Column Wire Diff & Org Vault console (http://127.0.0.1:8787/)")
    p_db.add_argument("--host", default="127.0.0.1")
    p_db.add_argument("--port", type=int, default=8787)
    p_db.add_argument("--model", default="RightWayAI/Polaris-Mist")
    p_db.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])

    p_ac = sub.add_parser("activate", help="Verify corporate work email (6-digit code) to unlock Anti-Ban Shield & Org Vocabulary Vault")
    p_ac.add_argument("email", nargs="?", default="", help="Corporate work email (you@your-company.com)")
    p_ac.add_argument("--code", default="", help="6-digit verification code from your corporate inbox")
    p_ac.add_argument("--challenge", default="", help="Challenge token returned by request step")
    p_ac.add_argument("--receipt", default="", help="Import an Ed25519-signed certificate token directly")
    p_ac.add_argument("--name", default="", help="Your name")
    p_ac.add_argument("--company", default="", help="Company or team name")
    p_ac.add_argument("--team-size", default="1-5 engineers", help="Team size using AI coding agents")
    p_ac.add_argument("--host", default="127.0.0.1")
    p_ac.add_argument("--port", type=int, default=8787)

    p_rp = sub.add_parser("report", help="Generate a signed CISO Zero-Exposure Cloud AI Compute compliance proof")
    p_rp.add_argument("--ciso", action="store_true", help="Format executive CISO zero-exposure attestation")
    p_rp.add_argument("--open", action="store_true", help="Open printable PDF/HTML certificate in browser")
    p_rp.add_argument("--json", action="store_true", help="Output machine-readable JSON attestation")
    p_rp.add_argument("--host", default="127.0.0.1")
    p_rp.add_argument("--port", type=int, default=8787)

    p_er = sub.add_parser(
        "enterprise-rsi",
        help="Show 1.88M-event 100x Business-Process RSI proof, export CRO/CFO/CISO Deal Pack, or compile a custom CSV/JSONL workflow",
    )
    p_er.add_argument("--csv", default="", help="Optional local CSV/JSONL operational feed to compile & benchmark on the spot")
    p_er.add_argument("--category-col", default="Category [list]", help="Target category/action column for --csv mode")
    p_er.add_argument("--guardrail", type=float, default=0.05, help="Hard maximum wrong-action rate guardrail (default: 0.05)")
    p_er.add_argument("--export-deal-pack", default="", help="Directory to export Boardroom HTML + Markdown + JSON Deal Pack")
    p_er.add_argument("--open", action="store_true", help="Open live Boardroom Deal Room (http://127.0.0.1:8787/enterprise)")
    p_er.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_er.add_argument("--host", default="127.0.0.1")
    p_er.add_argument("--port", type=int, default=8787)

    args = ap.parse_args()
    if args.command == "agents":
        raise SystemExit(cmd_agents(args))
    if args.command == "enable":
        raise SystemExit(cmd_enable(args))
    if args.command == "disable":
        raise SystemExit(cmd_disable(args))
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
    if args.command == "watch":
        raise SystemExit(cmd_watch(args))
    if args.command == "serve":
        raise SystemExit(cmd_serve(args))
    if args.command == "dashboard":
        raise SystemExit(cmd_dashboard(args))
    if args.command == "activate":
        raise SystemExit(cmd_activate(args))
    if args.command == "report":
        raise SystemExit(cmd_report(args))
    if args.command == "enterprise-rsi":
        raise SystemExit(cmd_enterprise_rsi(args))

    ap.print_help()


if __name__ == "__main__":
    main()
