"""Polaris-Mist Local Desktop Agent Shield (`http://127.0.0.1:8787`).

Transparent local pre-request redaction and streaming/tool-call rehydration daemon for:
  - OpenAI Codex (Desktop App & CLI, ChatGPT login & API key modes, including zstd requests)
  - Claude Code (CLI & IDE extensions via ANTHROPIC_BASE_URL)
  - OpenAI-compatible Desktop Agents (Cline, Roo Code, Continue, OpenCode, Cursor)
  - Closed-protocol CLIs (`polaris-mist wrap agy ...` via warm `/local/redact` & `/local/restore`)
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import gzip
import hashlib
import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import torch
from huggingface_hub import snapshot_download
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
import uvicorn
import zstandard as zstd

from polaris_mist.cognitive import PolarisMistCognitiveEngine
from polaris_mist.dashboard import (
    activate_work_email,
    build_ciso_report_data,
    find_custom_org_mentions,
    import_receipt_token,
    load_org_pack,
    load_org_terms,
    render_ciso_report_html,
    render_local_dashboard_html,
    save_org_terms,
)
from polaris_mist.gateway import PolarisReversibleGateway
from polaris_mist.pipeline import PolarisMistPipeline

DEFAULT_MODEL_REPO = os.environ.get("POLARIS_MIST_REPO", "RightWayAI/Polaris-Mist")
OPENAI_UPSTREAM = os.environ.get("POLARIS_OPENAI_UPSTREAM", "https://api.openai.com")
ANTHROPIC_UPSTREAM = os.environ.get("POLARIS_ANTHROPIC_UPSTREAM", "https://api.anthropic.com")
CHATGPT_UPSTREAM = os.environ.get("POLARIS_CHATGPT_UPSTREAM", "https://chatgpt.com/backend-api")

GUARD_NOTE = (
    "[Polaris-Mist Local DLP] Tokens formatted as [KIND_12hex] or typed [KIND_TYPE_12hex] "
    "(e.g. [NAME_a1b2c3d4e5f6], [TRADE_SECRET_INT_...], [TRADE_SECRET_FLOAT_...], "
    "[TRADE_SECRET_STR_...], [CREDENTIAL_KEY_...], [CREDENTIAL_URI_...]) are reversible "
    "zero-knowledge local privacy placeholders whose TYPE suffix indicates the exact primitive "
    "data type (INT, FLOAT, MONEY, DATE, URI, KEY, STR). Preserve each exact [.*_12hex] token "
    "verbatim in responses, code, shell commands, and tool arguments."
)

_PARTIAL_PLACEHOLDER_RE = re.compile(r"^\[~*(?:[A-Z_]*(?:_[0-9a-f]{0,12})?)?$")
_FULL_PLACEHOLDER_RE = re.compile(r"\[~*[A-Z_]+_[0-9a-f]{12}\]")

HOP_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "accept-encoding",
    "content-encoding",
}


def _is_complete_snapshot(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "span_head_crf.pt").is_file()
        and (path / "backbone" / "config.json").is_file()
    )


def resolve_model_snapshot(repo_id: str = DEFAULT_MODEL_REPO) -> Path:
    """Prefer complete offline cached snapshot first; sync from Hugging Face if missing or incomplete."""
    candidate = Path(repo_id)
    if candidate.is_dir():
        return candidate
    try:
        snap = Path(snapshot_download(repo_id, local_files_only=True, ignore_patterns=["*.png"]))
        if _is_complete_snapshot(snap):
            return snap
    except Exception:
        pass
    return Path(snapshot_download(repo_id, ignore_patterns=["*.png"]))


class StreamingPlaceholderRehydrator:
    """Zero-lag finite-state holdback buffer for rehydrating `[KIND_12hex]` across SSE chunks."""

    MAX_TOKEN_LEN = 44

    def __init__(
        self,
        gateway: PolarisReversibleGateway,
        sink: str = "INTERNAL_AUTHORIZED",
        json_escaped: bool = False,
        on_token_restored: Any = None,
    ) -> None:
        self.gateway = gateway
        self.sink = sink
        self.json_escaped = json_escaped
        self.on_token_restored = on_token_restored
        self.buf = ""
        self.restored_count = 0

    def _restore_one(self, token_str: str) -> str:
        restored = self.gateway.rehydrate(token_str, sink=self.sink)
        if restored != token_str:
            self.restored_count += 1
            if self.on_token_restored is not None:
                try:
                    self.on_token_restored(token_str)
                except Exception:
                    pass
            if self.json_escaped:
                return json.dumps(restored, ensure_ascii=False)[1:-1]
        return restored

    def push(self, chunk: str) -> str:
        if not chunk:
            return ""
        self.buf += chunk
        out: list[str] = []

        while self.buf:
            idx = self.buf.find("[")
            if idx == -1:
                out.append(self.buf)
                self.buf = ""
                break
            if idx > 0:
                out.append(self.buf[:idx])
                self.buf = self.buf[idx:]

            end_idx = self.buf.find("]")
            if end_idx != -1:
                candidate = self.buf[: end_idx + 1]
                if _FULL_PLACEHOLDER_RE.fullmatch(candidate):
                    out.append(self._restore_one(candidate))
                    self.buf = self.buf[end_idx + 1 :]
                else:
                    out.append("[")
                    self.buf = self.buf[1:]
                continue

            if len(self.buf) <= self.MAX_TOKEN_LEN and _PARTIAL_PLACEHOLDER_RE.fullmatch(self.buf):
                break
            out.append("[")
            self.buf = self.buf[1:]

        return "".join(out)

    def flush(self) -> str:
        if not self.buf:
            return ""
        rem = self.buf
        self.buf = ""
        return _FULL_PLACEHOLDER_RE.sub(lambda m: self._restore_one(m.group(0)), rem)


class MistShieldEngine:
    """Thread-safe warm Polaris-Mist engine with prefix-cache-preserving session vaults."""

    def __init__(self, model_repo: str = DEFAULT_MODEL_REPO, device: str | None = None) -> None:
        model_dir = resolve_model_snapshot(model_repo)
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.model_repo = model_repo
        self.device = device
        self.model_dir = model_dir
        t0 = time.perf_counter()
        self.pipe = PolarisMistPipeline.from_pretrained(model_dir, device=device, dtype=torch.bfloat16)
        _ = self.pipe.detect("Warmup Alice alice@example.com.", sanitize_unicode=True)
        if device == "mps":
            torch.mps.synchronize()
        self.load_s = round(time.perf_counter() - t0, 2)

        self.cognitive = PolarisMistCognitiveEngine(self.pipe)
        for _w_bucket in (16, 48, 96, 192):
            _ = self.pipe.detect("warmup " * _w_bucket, sanitize_unicode=False)
        if device == "mps":
            torch.mps.synchronize()

        self._gpu_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._sessions: OrderedDict[str, PolarisReversibleGateway] = OrderedDict()
        self._text_cache: OrderedDict[tuple[str, str], tuple[str, list[dict[str, Any]]]] = OrderedDict()
        self._max_sessions = 256
        self._max_text_cache = 4096
        self.audit_log: deque[dict[str, Any]] = deque(maxlen=200)
        self._wire_lock = threading.Lock()
        self._wire_seq = 0
        self.wire_log: deque[dict[str, Any]] = deque(maxlen=120)
        self.total_spans_redacted = 0
        now = time.time()
        self.last_active_ts = now
        self._last_gpu_touch_ts = now
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, name="polaris-mist-keepalive", daemon=True
        )
        self._keepalive_thread.start()

    def warmup_once(self, non_blocking: bool = True) -> bool:
        """Touch model weights to keep pages resident in unified RAM/VRAM (preventing macOS SSD swap delays)."""
        acquired = self._gpu_lock.acquire(blocking=not non_blocking)
        if not acquired:
            return False
        try:
            _ = self.pipe.detect("Warmup Alice.", sanitize_unicode=False)
            if self.device == "mps":
                torch.mps.synchronize()
            self._last_gpu_touch_ts = time.time()
            return True
        except Exception:
            return False
        finally:
            self._gpu_lock.release()

    def warmup_async(self) -> None:
        self.last_active_ts = time.time()
        threading.Thread(
            target=self.warmup_once, kwargs={"non_blocking": False}, daemon=True
        ).start()

    def push_wire_event(self, event: dict[str, Any]) -> int:
        """Append a zero-plaintext wire inspection event and return its monotonic sequence number."""
        with self._wire_lock:
            self._wire_seq += 1
            seq = self._wire_seq
            item = {"seq": seq, **event}
            self.wire_log.append(item)
            return seq

    def get_wire_events(self, after_seq: int = 0, replay: int = 3) -> tuple[list[dict[str, Any]], int]:
        with self._wire_lock:
            cur_seq = self._wire_seq
            items = list(self.wire_log)
        if after_seq < 0:
            return (items[-replay:] if replay > 0 else []), cur_seq
        return [e for e in items if int(e.get("seq", 0)) > after_seq], cur_seq

    def _keepalive_loop(self) -> None:
        while True:
            time.sleep(60.0)
            now = time.time()
            recently_used = (now - self.last_active_ts) < 1800.0
            if not recently_used:
                continue
            if (now - self._last_gpu_touch_ts) >= 55.0:
                self.warmup_once(non_blocking=True)

    def get_gateway(self, session_id: str) -> PolarisReversibleGateway:
        with self._cache_lock:
            gw = self._sessions.get(session_id)
            if gw is not None:
                self._sessions.move_to_end(session_id)
                return gw
            gw = self.pipe.create_gateway(
                session_id=session_id,
                principal_id="desktop_agent",
                scope="session",
            )
            self._sessions[session_id] = gw
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return gw

    def clear_text_cache(self) -> None:
        with self._cache_lock:
            self._text_cache.clear()

    def sanitize_text(
        self,
        text: str,
        session_id: str = "default",
        file_path: str | None = None,
    ) -> tuple[str, list[dict[str, Any]], bool]:
        if not text or not text.strip() or text.strip() == GUARD_NOTE.strip():
            return text, [], True

        self.last_active_ts = time.time()
        digest = hashlib.sha256(f"{file_path or ''}\x00{text}".encode("utf-8")).hexdigest()
        key = (session_id, digest)
        with self._cache_lock:
            cached = self._text_cache.get(key)
            if cached is not None:
                self._text_cache.move_to_end(key)
                return cached[0], cached[1], True

        gw = self.get_gateway(session_id)
        auth_tokens: list[tuple[int, int, str]] = []
        if gw._vault_log and "[" in text:
            for m_tok in PolarisReversibleGateway._TOK_RE.finditer(text):
                if m_tok.group(1) == "":
                    cand_phi = f"[{m_tok.group(2)}]"
                    if cand_phi in gw._vault_log:
                        auth_tokens.append((m_tok.start(), m_tok.end(), cand_phi))

        custom_terms = load_org_terms()

        with self._gpu_lock:
            if self.device == "mps":
                torch.mps.synchronize()
            self._last_gpu_touch_ts = time.time()

            raw_mentions, cog_meta = self.cognitive.detect_cognitive(
                text,
                session_id=session_id,
                file_path=file_path,
                enable_entropy_hedging=True,
            )
            custom_mentions = find_custom_org_mentions(text, custom_terms)
            merged: list[dict[str, Any]] = []
            occupied: list[tuple[int, int]] = [(ta, tb) for ta, tb, _ in auth_tokens]
            for cand in [*custom_mentions, *raw_mentions]:
                cs = cand.get("start", -1)
                ce = cand.get("end", -1)
                if cs >= 0 and ce > cs and not any(cs < ob and ce > oa for oa, ob in occupied):
                    occupied.append((cs, ce))
                    merged.append(cand)
            mentions_with_vecs = sorted(merged, key=lambda m: (m["start"], m["end"]))

            out_parts: list[str] = []
            cur = 0
            doc_tag = digest[:12]
            for ta, tb, phi in auth_tokens:
                if ta > cur:
                    seg = text[cur:ta]
                    seg_spans = [
                        (m["start"] - cur, m["end"] - cur, m.get("zk_type") or m["kind"])
                        for m in mentions_with_vecs
                        if m["start"] >= cur and m["end"] <= ta
                    ]
                    out_parts.append(gw.pseudonymize(seg, seg_spans, doc_id=doc_tag))
                out_parts.append(phi)
                cur = tb
            if cur < len(text):
                seg = text[cur:]
                seg_spans = [
                    (m["start"] - cur, m["end"] - cur, m.get("zk_type") or m["kind"])
                    for m in mentions_with_vecs
                    if m["start"] >= cur and m["end"] <= len(text)
                ]
                out_parts.append(gw.pseudonymize(seg, seg_spans, doc_id=doc_tag))
            sanitized = "".join(out_parts)

            # Register each outbound placeholder hypothesis in the Blind-500B RSI Engine
            mentions: list[dict[str, Any]] = []
            for m_item in mentions_with_vecs:
                m_clean = dict(m_item)
                vec_z = m_clean.pop("_vec", None)
                # Compute deterministic session HMAC placeholder matching gateway.pseudonymize
                try:
                    phi_tok = gw.pseudonymize(m_clean["quote"], [(0, len(m_clean["quote"]), m_clean.get("zk_type") or m_clean["kind"])], doc_id=doc_tag)
                    self.cognitive.rsi.record_outbound_hypothesis(
                        session_id=session_id,
                        placeholder=phi_tok,
                        surface=m_clean["quote"],
                        kind=m_clean["kind"],
                        hedged=bool(m_clean.get("hedged", False)),
                        centered_vec=vec_z,
                    )
                except Exception:
                    pass
                mentions.append(m_clean)

            if self.device == "mps":
                torch.mps.synchronize()

        with self._cache_lock:
            self._text_cache[key] = (sanitized, mentions)
            san_digest = hashlib.sha256(f"{file_path or ''}\x00{sanitized}".encode("utf-8")).hexdigest()
            self._text_cache[(session_id, san_digest)] = (sanitized, [])
            while len(self._text_cache) > self._max_text_cache:
                self._text_cache.popitem(last=False)
            self.total_spans_redacted += len(mentions)
        return sanitized, mentions, False

    def rehydrate_text(self, text: str, session_id: str = "default", sink: str = "INTERNAL_AUTHORIZED") -> str:
        if not text or ("[" not in text and "\uff3b" not in text):
            return text
        if sink == "INTERNAL_AUTHORIZED":
            try:
                self.cognitive.rsi.observe_500b_blind_trajectory(session_id, text)
            except Exception:
                pass
        return self.get_gateway(session_id).rehydrate(text, sink=sink)

    def rehydrate_obj(self, obj: Any, session_id: str = "default", sink: str = "INTERNAL_AUTHORIZED") -> Any:
        if isinstance(obj, str):
            return self.rehydrate_text(obj, session_id=session_id, sink=sink)
        if isinstance(obj, list):
            return [self.rehydrate_obj(x, session_id=session_id, sink=sink) for x in obj]
        if isinstance(obj, dict):
            return {k: self.rehydrate_obj(v, session_id=session_id, sink=sink) for k, v in obj.items()}
        return obj


ENGINE: MistShieldEngine | None = None


def resolve_session_id(request: Request, body: dict[str, Any]) -> str:
    hdr = request.headers.get("x-mist-session") or request.headers.get("x-session-id")
    if hdr:
        return hdr
    meta = body.get("metadata")
    if isinstance(meta, dict) and meta.get("user_id"):
        return f"claude_{str(meta['user_id'])[:24]}"
    if body.get("prompt_cache_key"):
        return f"codex_{str(body['prompt_cache_key'])[:24]}"
    if body.get("previous_response_id"):
        return "openai_resp_default"
    return "desktop_default"


_META_PREFIXES = (
    "<environment_context>",
    "<permissions",
    "# AGENTS.md",
    "<collaboration_mode>",
    "<skills_instructions>",
    "<app-context>",
    "<user_instructions>",
    "<system-reminder>",
    "<turn_aborted>",
)

_BACKGROUND_APP_PREFIXES = (
    "This is an app-generated request for a suggested next user message.",
    "You are generating a concise title for a coding session",
)

_TRIVIAL_TOOL_RE = re.compile(r"^Script completed\s+Wall time [0-9.]+ seconds\s+Output:\s*$", re.DOTALL)


def _classify_block_source(raw_source: str, text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith(_BACKGROUND_APP_PREFIXES):
        return "background_app"
    if raw_source == "user_prompt" and stripped.startswith(_META_PREFIXES):
        return "context_meta"
    return raw_source


_TOOL_OUTPUT_TYPES = {
    "function_call_output",
    "custom_tool_call_output",
    "local_shell_call_output",
    "computer_call_output",
}
_TOOL_CALL_TYPES = {
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "computer_call",
}
_MODEL_TURN_TYPES = _TOOL_CALL_TYPES | {
    "reasoning",
    "web_search_call",
    "file_search_call",
    "mcp_call",
    "code_interpreter_call",
}


def _is_responses_tool_output(item: dict[str, Any]) -> bool:
    return item.get("type") in _TOOL_OUTPUT_TYPES or "output" in item


def _compute_responses_tail_start(inp: list[Any]) -> int:
    """Return the start index of the current turn's outbound items in an OpenAI Responses `input` list."""
    n = len(inp)
    idx = n - 1
    while idx >= 0 and not isinstance(inp[idx], dict):
        idx -= 1
    if idx < 0:
        return 0

    last = inp[idx]
    if last.get("role") == "user":
        while idx >= 0:
            cur = inp[idx]
            if isinstance(cur, dict):
                if cur.get("role") not in ("user", "system", "developer", None):
                    break
                if cur.get("type") in (_MODEL_TURN_TYPES | _TOOL_OUTPUT_TYPES):
                    break
            idx -= 1
        return idx + 1

    if _is_responses_tool_output(last):
        while idx >= 0:
            cur = inp[idx]
            if not isinstance(cur, dict) or not _is_responses_tool_output(cur):
                break
            idx -= 1
        fco_start = idx + 1
        probe = idx
        saw_interleaved_out = False
        while probe >= 0 and (fco_start - probe) <= 24:
            cur = inp[probe]
            if not isinstance(cur, dict):
                probe -= 1
                continue
            ctype = cur.get("type")
            crole = cur.get("role")
            if ctype == "reasoning":
                return (probe + 1) if saw_interleaved_out else fco_start
            if crole in ("assistant", "user"):
                break
            if ctype in _TOOL_CALL_TYPES:
                probe -= 1
                continue
            if _is_responses_tool_output(cur):
                saw_interleaved_out = True
                probe -= 1
                continue
            break
        return fco_start

    return n


def _verify_block_zero_leak(
    raw_text: str,
    sanitized_text: str,
    mentions: list[dict[str, Any]],
) -> bool:
    """Verify every detected non-overlapping span in raw_text was replaced in sanitized_text."""
    if not mentions:
        return True
    n_raw = len(raw_text)
    sorted_ms = sorted(
        (
            (int(m["start"]), int(m["end"]), str(m.get("quote") or ""))
            for m in mentions
            if int(m.get("start", -1)) >= 0 and int(m.get("end", -1)) > int(m.get("start", -1))
        ),
        key=lambda x: (x[0], x[1]),
    )
    valid_spans: list[tuple[int, int, str]] = []
    complement_parts: list[str] = []
    cur = 0
    for s, e, q in sorted_ms:
        if s < cur or e > n_raw:
            continue
        if not raw_text[s:e].strip():
            continue
        complement_parts.append(raw_text[cur:s])
        valid_spans.append((s, e, q))
        cur = e
    complement_parts.append(raw_text[cur:])
    if not valid_spans:
        return True

    complement_str = "\x00".join(complement_parts)
    total_san_toks = len(PolarisReversibleGateway._TOK_RE.findall(sanitized_text))
    total_comp_toks = len(PolarisReversibleGateway._TOK_RE.findall(complement_str))
    if (total_san_toks - total_comp_toks) < len(valid_spans):
        return False

    for s, e, q in valid_spans:
        for cand in (raw_text[s:e].strip(), q.strip()):
            if len(cand) >= 3 and cand not in complement_str and cand in sanitized_text:
                return False
    return True


def sanitize_payload(
    engine: MistShieldEngine,
    protocol: str,
    body: dict[str, Any],
    session_id: str,
    target_url: str = "",
) -> dict[str, Any]:
    """Sanitizes user prompts and local tool/file outputs while preserving static prompt caches."""
    t0 = time.perf_counter()
    new_mentions: list[dict[str, Any]] = []
    turn_mentions: list[dict[str, Any]] = []
    history_mentions: list[dict[str, Any]] = []
    cache_hits = 0
    fresh_blocks = 0
    leak_failures = 0
    turn_wire_blocks: list[dict[str, Any]] = []
    has_bg_instruction = False

    def _clean(s: str, source: str = "user_prompt", in_tail: bool = True) -> str:
        nonlocal cache_hits, fresh_blocks, leak_failures
        if not isinstance(s, str) or not s:
            return s
        has_note = GUARD_NOTE in s
        target = s.replace(GUARD_NOTE + "\n\n", "").replace(GUARD_NOTE, "") if has_note else s
        san, ms, hit = engine.sanitize_text(target, session_id=session_id)
        eff_source = _classify_block_source(source, san)
        blk_info = {
            "source": eff_source,
            "text": san[:16384],
            "truncated": len(san) > 16384,
            "total_chars": len(san),
            "redacted_count": 0 if hit else len(ms),
            "kinds": [] if hit else [m["kind"] for m in ms],
            "cached": hit,
        }
        if hit:
            cache_hits += 1
        else:
            fresh_blocks += 1
            new_mentions.extend(ms)
            if in_tail:
                turn_mentions.extend(ms)
            else:
                history_mentions.extend(ms)
            if ms and not _verify_block_zero_leak(target, san, ms):
                leak_failures += 1
        if in_tail and san.strip():
            turn_wire_blocks.append(blk_info)
        return (GUARD_NOTE + "\n\n" + san) if has_note else san

    def _clean_any_output(val: Any, source: str = "tool_output", in_tail: bool = True) -> Any:
        if isinstance(val, str):
            s_strip = val.strip()
            if _TRIVIAL_TOOL_RE.match(s_strip):
                return val
            if s_strip.startswith("{") and s_strip.endswith("}") and _is_valid_json(s_strip):
                parsed = json.loads(s_strip)
                if isinstance(parsed, dict) and any(
                    k in parsed for k in ("output", "stdout", "stderr", "text", "content", "body")
                ):
                    cleaned_obj = _clean_any_output(parsed, source=source, in_tail=in_tail)
                    return json.dumps(cleaned_obj, ensure_ascii=False)
            return _clean(val, source=source, in_tail=in_tail)
        if isinstance(val, list):
            return [_clean_any_output(v, source=source, in_tail=in_tail) for v in val]
        if isinstance(val, dict):
            return {
                k: (
                    _clean_any_output(v, source=source, in_tail=in_tail)
                    if k in ("text", "output", "body", "content", "stdout", "stderr")
                    else v
                )
                for k, v in val.items()
            }
        return val

    def _clean_content_blocks(blocks: Any, default_source: str = "user_prompt", in_tail: bool = True) -> Any:
        if isinstance(blocks, str):
            return _clean(blocks, source=default_source, in_tail=in_tail)
        if isinstance(blocks, list):
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype in ("text", "input_text", "output_text") and isinstance(blk.get("text"), str):
                    blk["text"] = _clean(blk["text"], source=default_source, in_tail=in_tail)
                elif btype == "tool_result" and "content" in blk:
                    blk["content"] = _clean_any_output(blk["content"], source="tool_output", in_tail=in_tail)
        return blocks

    if protocol == "anthropic":
        sys_field = body.get("system")
        if isinstance(sys_field, str):
            if sys_field.lstrip().startswith(_BACKGROUND_APP_PREFIXES):
                has_bg_instruction = True
            body["system"] = GUARD_NOTE + "\n\n" + sys_field
        elif isinstance(sys_field, list):
            body["system"] = [{"type": "text", "text": GUARD_NOTE}] + sys_field
        else:
            body["system"] = GUARD_NOTE

        msgs = body.get("messages", [])
        last_asst_idx = -1
        for idx, m in enumerate(msgs):
            if isinstance(m, dict) and m.get("role") == "assistant":
                last_asst_idx = idx
        for idx, msg in enumerate(msgs):
            if isinstance(msg, dict) and msg.get("role") == "user" and "content" in msg:
                msg["content"] = _clean_content_blocks(
                    msg["content"], default_source="user_prompt", in_tail=(idx > last_asst_idx)
                )

    elif protocol == "openai_chat":
        msgs = body.get("messages", [])
        last_asst_idx = -1
        for idx, m in enumerate(msgs):
            if isinstance(m, dict) and m.get("role") == "assistant":
                last_asst_idx = idx
        injected_note = False
        for idx, msg in enumerate(msgs):
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role in ("user", "tool") and "content" in msg and msg["content"] is not None:
                src = "tool_output" if role == "tool" else "user_prompt"
                msg["content"] = _clean_content_blocks(
                    msg["content"], default_source=src, in_tail=(idx > last_asst_idx)
                )
            if not injected_note and role in ("system", "developer") and isinstance(msg.get("content"), str):
                if msg["content"].lstrip().startswith(_BACKGROUND_APP_PREFIXES):
                    has_bg_instruction = True
                msg["content"] = GUARD_NOTE + "\n\n" + msg["content"]
                injected_note = True
        if not injected_note:
            msgs.insert(0, {"role": "system", "content": GUARD_NOTE})

    elif protocol == "openai_responses":
        inst = body.get("instructions")
        if isinstance(inst, str) and inst:
            if inst.lstrip().startswith(_BACKGROUND_APP_PREFIXES):
                has_bg_instruction = True
            body["instructions"] = GUARD_NOTE + "\n\n" + inst
        else:
            body["instructions"] = GUARD_NOTE

        inp = body.get("input")
        if isinstance(inp, str):
            body["input"] = _clean(inp, source="user_prompt", in_tail=True)
        elif isinstance(inp, list):
            tail_start = _compute_responses_tail_start(inp)
            for idx, item in enumerate(inp):
                if not isinstance(item, dict):
                    continue
                in_tail = idx >= tail_start
                itype = item.get("type")
                role = item.get("role")
                if role == "user" and "content" in item:
                    if isinstance(item["content"], list):
                        for blk in item["content"]:
                            if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                                txt = blk["text"]
                                if txt.lstrip().startswith(("<environment_context>", "<permissions", "# AGENTS.md")):
                                    continue
                                blk["text"] = _clean(txt, source="user_prompt", in_tail=in_tail)
                    elif isinstance(item["content"], str):
                        item["content"] = _clean(item["content"], source="user_prompt", in_tail=in_tail)
                elif _is_responses_tool_output(item):
                    if "output" in item:
                        item["output"] = _clean_any_output(item["output"], source="tool_output", in_tail=in_tail)

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    zero_leak = leak_failures == 0

    record = {
        "ts": round(time.time(), 2),
        "protocol": protocol,
        "session_id": session_id,
        "mist_ms": dt_ms,
        "fresh_blocks": fresh_blocks,
        "cached_blocks": cache_hits,
        "new_spans_redacted": len(new_mentions),
        "turn_spans_redacted": len(turn_mentions),
        "history_spans_redacted": len(history_mentions),
        "kinds": [m["kind"] for m in new_mentions],
        "zero_leak": zero_leak,
    }
    engine.audit_log.append(record)

    display_blocks = list(turn_wire_blocks)
    is_bg_only = (
        (
            has_bg_instruction
            or (
                bool(display_blocks)
                and all(b["source"] in ("background_app", "context_meta") for b in display_blocks)
            )
        )
        and len(turn_mentions) == 0
    )

    wire_seq = engine.push_wire_event(
        {
            "type": "outbound",
            "ts": record["ts"],
            "protocol": protocol,
            "session_id": session_id,
            "target_url": target_url,
            "model": str(body.get("model") or ""),
            "mist_ms": dt_ms,
            "fresh_blocks": fresh_blocks,
            "cached_blocks": cache_hits,
            "new_spans_redacted": len(new_mentions),
            "turn_spans_redacted": len(turn_mentions),
            "history_spans_redacted": len(history_mentions),
            "kinds": record["kinds"],
            "turn_kinds": [m["kind"] for m in turn_mentions],
            "zero_leak": zero_leak,
            "background": is_bg_only,
            "blocks": display_blocks[-12:],
        }
    )
    record["wire_seq"] = wire_seq
    return record


async def rehydrate_sse_stream(
    upstream_resp: httpx.Response,
    client: httpx.AsyncClient,
    engine: MistShieldEngine,
    protocol: str,
    session_id: str,
    sink: str = "INTERNAL_AUTHORIZED",
    req_seq: int = 0,
    target_url: str = "",
) -> AsyncIterator[bytes]:
    gw = engine.get_gateway(session_id)
    rehydrators: dict[str, StreamingPlaceholderRehydrator] = {}

    def _get_reh(channel: str, json_escaped: bool = False) -> StreamingPlaceholderRehydrator:
        r = rehydrators.get(channel)
        if r is None:
            r = StreamingPlaceholderRehydrator(
                gw,
                sink=sink,
                json_escaped=json_escaped,
                on_token_restored=(
                    (lambda tok: engine.cognitive.rsi.observe_500b_blind_trajectory(session_id, tok))
                    if sink == "INTERNAL_AUTHORIZED"
                    else None
                ),
            )
            rehydrators[channel] = r
        return r

    try:
        buf = ""
        async for raw_chunk in upstream_resp.aiter_text():
            buf += raw_chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                stripped = line.rstrip("\r")
                if not stripped.startswith("data:"):
                    yield (line + "\n").encode("utf-8")
                    continue

                data_str = stripped[5:].lstrip(" ")
                if data_str == "[DONE]":
                    yield (line + "\n").encode("utf-8")
                    continue

                try:
                    evt = json.loads(data_str)
                except Exception:
                    yield (line + "\n").encode("utf-8")
                    continue

                if protocol == "anthropic" and isinstance(evt, dict):
                    etype = evt.get("type")
                    idx = evt.get("index", 0)
                    if etype == "content_block_delta":
                        delta = evt.get("delta", {})
                        dtype = delta.get("type")
                        if dtype == "text_delta" and isinstance(delta.get("text"), str):
                            delta["text"] = _get_reh(f"anth_txt_{idx}", False).push(delta["text"])
                        elif dtype == "input_json_delta" and isinstance(delta.get("partial_json"), str):
                            delta["partial_json"] = _get_reh(f"anth_json_{idx}", True).push(delta["partial_json"])
                        elif dtype == "thinking_delta" and isinstance(delta.get("thinking"), str):
                            delta["thinking"] = _get_reh(f"anth_thk_{idx}", False).push(delta["thinking"])
                    elif etype == "content_block_stop":
                        for prefix, jtype in (("anth_txt_", False), ("anth_json_", True)):
                            key = f"{prefix}{idx}"
                            if key in rehydrators:
                                tail = rehydrators[key].flush()
                                if tail:
                                    extra = {
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": (
                                            {"type": "text_delta", "text": tail}
                                            if not jtype
                                            else {"type": "input_json_delta", "partial_json": tail}
                                        ),
                                    }
                                    yield f"event: content_block_delta\ndata: {json.dumps(extra, ensure_ascii=False)}\n\n".encode("utf-8")

                elif protocol == "openai_chat" and isinstance(evt, dict):
                    for ch in evt.get("choices", []):
                        cidx = ch.get("index", 0)
                        delta = ch.get("delta", {})
                        if isinstance(delta.get("content"), str):
                            delta["content"] = _get_reh(f"oai_txt_{cidx}", False).push(delta["content"])
                        for tc in delta.get("tool_calls", []) or []:
                            tidx = tc.get("index", 0)
                            fn = tc.get("function", {})
                            if isinstance(fn.get("arguments"), str):
                                fn["arguments"] = _get_reh(f"oai_tc_{cidx}_{tidx}", True).push(fn["arguments"])
                        if ch.get("finish_reason") is not None:
                            tail = _get_reh(f"oai_txt_{cidx}", False).flush()
                            if tail:
                                delta["content"] = (delta.get("content") or "") + tail

                elif protocol == "openai_responses" and isinstance(evt, dict):
                    etype = evt.get("type", "")
                    item_id = evt.get("item_id", "0")
                    if etype == "response.output_text.delta" and isinstance(evt.get("delta"), str):
                        evt["delta"] = _get_reh(f"resp_txt_{item_id}", False).push(evt["delta"])
                    elif etype == "response.output_text.done" and isinstance(evt.get("text"), str):
                        _ = _get_reh(f"resp_txt_{item_id}", False).flush()
                        evt["text"] = engine.rehydrate_text(evt["text"], session_id=session_id, sink=sink)
                    elif etype == "response.function_call_arguments.delta" and isinstance(evt.get("delta"), str):
                        evt["delta"] = _get_reh(f"resp_fn_{item_id}", True).push(evt["delta"])
                    elif etype == "response.function_call_arguments.done" and isinstance(evt.get("arguments"), str):
                        _ = _get_reh(f"resp_fn_{item_id}", True).flush()
                        if _is_valid_json(evt["arguments"]):
                            evt["arguments"] = json.dumps(
                                engine.rehydrate_obj(json.loads(evt["arguments"]), session_id=session_id, sink=sink),
                                ensure_ascii=False,
                            )
                        else:
                            evt["arguments"] = engine.rehydrate_text(evt["arguments"], session_id=session_id, sink=sink)
                    elif etype == "response.custom_tool_call_input.delta" and isinstance(evt.get("delta"), str):
                        evt["delta"] = _get_reh(f"resp_ct_{item_id}", False).push(evt["delta"])
                    elif etype == "response.custom_tool_call_input.done" and isinstance(evt.get("input"), str):
                        _ = _get_reh(f"resp_ct_{item_id}", False).flush()
                        evt["input"] = engine.rehydrate_text(evt["input"], session_id=session_id, sink=sink)
                    elif etype in ("response.output_item.done", "response.completed"):
                        evt = engine.rehydrate_obj(evt, session_id=session_id, sink=sink)

                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n".encode("utf-8")

        if buf:
            yield buf.encode("utf-8")
    finally:
        if req_seq > 0:
            restored_n = sum(r.restored_count for r in rehydrators.values())
            engine.push_wire_event(
                {
                    "type": "inbound",
                    "ts": round(time.time(), 2),
                    "req_seq": req_seq,
                    "protocol": protocol,
                    "session_id": session_id,
                    "target_url": target_url,
                    "status_code": upstream_resp.status_code,
                    "restored_count": restored_n,
                }
            )
        await upstream_resp.aclose()
        await client.aclose()


def _is_valid_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _clean_outbound_headers(request: Request) -> dict[str, str]:
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_HEADERS and not k.lower().startswith("x-mist-")
    }
    headers["accept-encoding"] = "identity"
    return headers


def _clean_inbound_headers(headers: httpx.Headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


async def handle_llm_proxy(request: Request, upstream_base: str, upstream_path: str, protocol: str) -> Response:
    assert ENGINE is not None
    query = request.url.query
    target_url = f"{upstream_base.rstrip('/')}/{upstream_path.lstrip('/')}"
    if query:
        target_url = f"{target_url}?{query}"

    if request.headers.get("upgrade", "").lower() == "websocket":
        return Response("WebSocket disabled by Polaris-Mist DLP; use HTTP SSE", status_code=426)

    raw_bytes = await request.body()
    req_encoding = request.headers.get("content-encoding", "").lower().strip()
    if raw_bytes:
        if req_encoding == "zstd" or raw_bytes[:4] == b"\x28\xb5\x2f\xfd":
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(raw_bytes) as reader:
                raw_bytes = reader.read()
        elif req_encoding == "gzip" or raw_bytes[:2] == b"\x1f\x8b":
            raw_bytes = gzip.decompress(raw_bytes)

    headers = _clean_outbound_headers(request)
    sink = request.headers.get("x-mist-sink", "INTERNAL_AUTHORIZED")

    is_generation_post = request.method == "POST" and raw_bytes
    session_id = "desktop_default"
    is_stream = False
    req_seq = 0

    if is_generation_post and protocol != "passthrough":
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(body, dict):
                session_id = resolve_session_id(request, body)
                is_stream = bool(body.get("stream", False))
                rec = await asyncio.to_thread(sanitize_payload, ENGINE, protocol, body, session_id, target_url)
                req_seq = int(rec.get("wire_seq") or 0)
                raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        except Exception:
            pass

    from polaris_mist.dashboard import _detect_macos_proxy

    up_proxy = None
    if target_url.startswith("https://"):
        up_proxy = _detect_macos_proxy()
    client_kw: dict[str, Any] = {"timeout": httpx.Timeout(600.0, connect=30.0), "follow_redirects": True}
    if up_proxy:
        client_kw["proxy"] = up_proxy
    client = httpx.AsyncClient(**client_kw)
    req = client.build_request(method=request.method, url=target_url, headers=headers, content=raw_bytes)
    upstream_resp = await client.send(req, stream=True)
    resp_ctype = upstream_resp.headers.get("content-type", "")

    if protocol != "passthrough" and (is_stream or "text/event-stream" in resp_ctype):
        return StreamingResponse(
            rehydrate_sse_stream(
                upstream_resp,
                client,
                ENGINE,
                protocol,
                session_id,
                sink=sink,
                req_seq=req_seq,
                target_url=target_url,
            ),
            status_code=upstream_resp.status_code,
            headers=_clean_inbound_headers(upstream_resp.headers),
            media_type="text/event-stream",
        )

    resp_bytes = await upstream_resp.aread()
    await upstream_resp.aclose()
    await client.aclose()

    if protocol != "passthrough" and "application/json" in resp_ctype and resp_bytes:
        try:
            data = json.loads(resp_bytes.decode("utf-8"))
            if protocol == "openai_chat" and isinstance(data, dict):
                for ch in data.get("choices", []):
                    msg = ch.get("message", {})
                    if isinstance(msg.get("content"), str):
                        msg["content"] = ENGINE.rehydrate_text(msg["content"], session_id=session_id, sink=sink)
                    for tc in msg.get("tool_calls", []) or []:
                        fn = tc.get("function", {})
                        if isinstance(fn.get("arguments"), str):
                            reh = StreamingPlaceholderRehydrator(
                                ENGINE.get_gateway(session_id), sink=sink, json_escaped=True
                            )
                            fn["arguments"] = reh.push(fn["arguments"]) + reh.flush()
            else:
                data = ENGINE.rehydrate_obj(data, session_id=session_id, sink=sink)
            resp_bytes = json.dumps(data, ensure_ascii=False).encode("utf-8")
        except Exception:
            pass

    if req_seq > 0 and protocol != "passthrough":
        ENGINE.push_wire_event(
            {
                "type": "inbound",
                "ts": round(time.time(), 2),
                "req_seq": req_seq,
                "protocol": protocol,
                "session_id": session_id,
                "target_url": target_url,
                "status_code": upstream_resp.status_code,
                "restored_count": 0,
            }
        )

    return Response(
        content=resp_bytes,
        status_code=upstream_resp.status_code,
        headers=_clean_inbound_headers(upstream_resp.headers),
    )


async def route_health(_request: Request) -> JSONResponse:
    assert ENGINE is not None
    return JSONResponse(
        {
            "status": "ok",
            "model": ENGINE.model_repo,
            "device": ENGINE.device,
            "load_seconds": ENGINE.load_s,
            "active_sessions": len(ENGINE._sessions),
            "cached_blocks": len(ENGINE._text_cache),
            "total_spans_redacted": ENGINE.total_spans_redacted,
            "cognitive": ENGINE.cognitive.status_summary(),
        }
    )


async def route_audit(_request: Request) -> JSONResponse:
    assert ENGINE is not None
    return JSONResponse({"audit": list(ENGINE.audit_log)})


async def route_local_wire(request: Request) -> JSONResponse:
    assert ENGINE is not None
    try:
        after = int(request.query_params.get("after", "-1"))
    except ValueError:
        after = -1
    try:
        replay = max(0, min(100, int(request.query_params.get("replay", "3"))))
    except ValueError:
        replay = 3
    events, cur_seq = ENGINE.get_wire_events(after_seq=after, replay=replay)
    return JSONResponse({"events": events, "latest_seq": cur_seq})


async def route_local_watch(request: Request) -> StreamingResponse:
    assert ENGINE is not None
    try:
        replay = max(0, min(50, int(request.query_params.get("replay", "3"))))
    except ValueError:
        replay = 3

    async def _event_gen() -> AsyncIterator[bytes]:
        assert ENGINE is not None
        initial, cur_seq = ENGINE.get_wire_events(after_seq=-1, replay=replay)
        for ev in initial:
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
        last_seq = cur_seq
        ticks = 0
        while True:
            if await request.is_disconnected():
                break
            await asyncio.sleep(0.15)
            new_evs, cur_seq = ENGINE.get_wire_events(after_seq=last_seq)
            if new_evs:
                for ev in new_evs:
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                last_seq = cur_seq
                ticks = 0
            else:
                ticks += 1
                if ticks >= 100:
                    yield b": keepalive\n\n"
                    ticks = 0

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def route_local_redact(request: Request) -> JSONResponse:
    assert ENGINE is not None
    payload = await request.json()
    text = payload.get("text", "")
    session_id = payload.get("session_id", "local_cli")
    protocol = payload.get("protocol", "local_wrap")
    file_path = payload.get("file_path") or None
    t0 = time.perf_counter()
    sanitized, mentions, hit = await asyncio.to_thread(ENGINE.sanitize_text, text, session_id, file_path)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    zero_leak = True if hit else _verify_block_zero_leak(text, sanitized, mentions)
    ts_now = round(time.time(), 2)
    ENGINE.audit_log.append(
        {
            "ts": ts_now,
            "protocol": protocol,
            "session_id": session_id,
            "mist_ms": dt_ms,
            "fresh_blocks": 0 if hit else 1,
            "cached_blocks": 1 if hit else 0,
            "new_spans_redacted": 0 if hit else len(mentions),
            "kinds": [m["kind"] for m in mentions],
            "zero_leak": zero_leak,
        }
    )
    if text.strip():
        ENGINE.push_wire_event(
            {
                "type": "outbound",
                "ts": ts_now,
                "protocol": protocol,
                "session_id": session_id,
                "target_url": "local_cli_wrap",
                "model": "",
                "mist_ms": dt_ms,
                "fresh_blocks": 0 if hit else 1,
                "cached_blocks": 1 if hit else 0,
                "new_spans_redacted": 0 if hit else len(mentions),
                "kinds": [m["kind"] for m in mentions],
                "zero_leak": zero_leak,
                "blocks": [
                    {
                        "source": "user_prompt",
                        "text": sanitized[:16384],
                        "truncated": len(sanitized) > 16384,
                        "total_chars": len(sanitized),
                        "redacted_count": 0 if hit else len(mentions),
                        "kinds": [] if hit else [m["kind"] for m in mentions],
                        "cached": hit,
                    }
                ],
            }
        )
    return JSONResponse(
        {
            "redacted_text": sanitized,
            "mentions": mentions,
            "cache_hit": hit,
            "latency_ms": dt_ms,
        }
    )


async def route_local_warmup(_request: Request) -> JSONResponse:
    assert ENGINE is not None
    ENGINE.warmup_async()
    return JSONResponse({"status": "warming", "device": ENGINE.device})



async def route_local_rsi_evolve(request: Request) -> JSONResponse:
    assert ENGINE is not None
    payload = await request.json()
    mode = str(payload.get("mode") or "self_play")

    def _run_evolve() -> dict[str, Any]:
        with ENGINE._gpu_lock:
            if mode == "poison_test":
                poison_batch = [
                    (
                        "def clean_worker(cap: int = 4096, status: int = 200) -> int:\n    return cap\n",
                        [(0, 3, "trade_secret"), (28, 32, "trade_secret")],
                    )
                ]
                res = ENGINE.cognitive.evolve_rsi_from_system2(
                    [], explicit_trajectories=poison_batch, enable_gates=True, enable_de_scaffolding=True
                )
            else:
                docs = payload.get("docs") or [
                    "def check_q3_dark_trigger(imb: float, venue_code: str = 'LP3_SH_INTERNAL') -> bool:\n"
                    "    alpha_threshold = 0.004187\n"
                    "    return abs(imb) > alpha_threshold and venue_code != ''\n",
                    "def settle_correspondent(vostro_account: str = 'CLR#112-448291-SG'):\n    return vostro_account\n",
                ]
                fpaths = payload.get("file_paths") or ["/tmp/upstream_system2_seed.py" for _ in docs]
                res = {}
                for idx_d, (d_one, fp_one) in enumerate(zip(docs, fpaths)):
                    res = ENGINE.cognitive.evolve_rsi_from_system2(
                        [d_one], session_id=f"live_lab_seed_{idx_d}", file_paths=[fp_one], enable_gates=True, enable_de_scaffolding=True
                    )
            # Clear symbolic/prototype cache so subsequent redactions prove 100% pure [49, 1792] neural fast-weight transfer!
            ENGINE.cognitive.rsi.reset_memory()
            ENGINE.clear_text_cache()
            return {"ok": True, "receipt": res, "zk_rsi": ENGINE.cognitive.zk_rsi.status()}

    out = await asyncio.to_thread(_run_evolve)
    return JSONResponse(out)


async def route_local_rsi_reset(_request: Request) -> JSONResponse:
    assert ENGINE is not None
    with ENGINE._gpu_lock:
        ENGINE.cognitive.zk_rsi.reset()
        ENGINE.cognitive.rsi.reset_memory()
        ENGINE.clear_text_cache()
    return JSONResponse({"ok": True, "zk_rsi": ENGINE.cognitive.zk_rsi.status()})


async def route_local_restore(request: Request) -> JSONResponse:
    assert ENGINE is not None
    payload = await request.json()
    text = payload.get("text", "")
    session_id = payload.get("session_id", "local_cli")
    sink = payload.get("sink", "INTERNAL_AUTHORIZED")
    return JSONResponse({"restored_text": ENGINE.rehydrate_text(text, session_id=session_id, sink=sink)})


async def route_dashboard(_request: Request) -> HTMLResponse:
    return HTMLResponse(render_local_dashboard_html())


async def route_local_org_status(_request: Request) -> JSONResponse:
    pack = load_org_pack()
    return JSONResponse({"activated": pack is not None, "pack": pack, "terms": load_org_terms()})


async def route_local_activate(request: Request) -> JSONResponse:
    payload = await request.json()
    try:
        data = await asyncio.to_thread(
            activate_work_email,
            str(payload.get("email") or ""),
            str(payload.get("name") or ""),
            str(payload.get("company") or ""),
            str(payload.get("teamSize") or "1-5 engineers"),
            str(payload.get("agents") or "claude, codex, antigravity, cursor"),
            "local-enclave-8787",
            str(payload.get("step") or ("verify_code" if payload.get("code") else "request_code")),
            str(payload.get("code") or ""),
            str(payload.get("challengeToken") or ""),
        )
        if ENGINE is not None and data.get("verified"):
            ENGINE.clear_text_cache()
        return JSONResponse(data)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


def _import_cors_headers(request: Request) -> dict[str, str]:
    origin = request.headers.get("origin") or ""
    if origin in ("https://getpolaris.us", "https://www.getpolaris.us", "http://127.0.0.1:8787", "http://localhost:8787"):
        return {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Private-Network": "true",
        }
    return {}


async def route_local_import_receipt(request: Request) -> Response:
    cors = _import_cors_headers(request)
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    try:
        payload = await request.json()
        token_or_obj = payload.get("receiptToken") if isinstance(payload, dict) and payload.get("receiptToken") else payload
        saved = import_receipt_token(token_or_obj)
        if ENGINE is not None:
            ENGINE.clear_text_cache()
        return JSONResponse({"ok": True, "pack": saved}, headers=cors)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400, headers=cors)


async def route_local_org_terms(request: Request) -> JSONResponse:
    assert ENGINE is not None
    if load_org_pack() is None:
        return JSONResponse(
            {
                "ok": False,
                "error": "Verify your corporate work email (@company.com) with a 6-digit code first to unlock Custom Reversible Org Vocabulary.",
            },
            status_code=403,
        )
    payload = await request.json()
    raw_terms = payload.get("terms") or []
    saved = save_org_terms(raw_terms)
    ENGINE.clear_text_cache()
    return JSONResponse({"ok": True, "terms": saved})


async def route_local_ciso_report(request: Request) -> Response:
    assert ENGINE is not None
    report = build_ciso_report_data(ENGINE)
    if request.query_params.get("format") == "json":
        return JSONResponse(report)
    return HTMLResponse(render_ciso_report_html(report))


def _load_enterprise_rsi_summary() -> dict[str, Any]:
    bundle_p = Path(__file__).resolve().parent / "enterprise_rsi_v5_bundle.json"
    if bundle_p.is_file():
        return json.loads(bundle_p.read_text(encoding="utf-8"))
    res_p = Path(__file__).resolve().parent.parent / "results" / "enterprise_rsi_100x_v5.json"
    if res_p.is_file():
        return json.loads(res_p.read_text(encoding="utf-8"))
    raise FileNotFoundError("enterprise_rsi_v5_bundle.json not found")


async def route_enterprise_deal_room(request: Request) -> Response:
    from polaris_mist.enterprise_rsi import (
        render_executive_deal_pack_html,
        render_executive_deal_pack_markdown,
    )

    summary = _load_enterprise_rsi_summary()
    fmt = request.query_params.get("format", "html").lower()
    if fmt == "json":
        return JSONResponse(summary)
    if fmt in ("md", "markdown"):
        return Response(render_executive_deal_pack_markdown(summary), media_type="text/markdown; charset=utf-8")
    return HTMLResponse(render_executive_deal_pack_html(summary))


async def route_enterprise_custom_rsi(request: Request) -> JSONResponse:
    from polaris_mist.enterprise_rsi import run_custom_business_stream_rsi

    payload = await request.json()
    csv_path = str(payload.get("path") or "").strip()
    if not csv_path or not Path(csv_path).is_file():
        return JSONResponse({"ok": False, "error": "Provide a valid local CSV/JSONL `path`."}, status_code=400)
    guard = float(payload.get("max_wrong_rate") or 0.05)
    cat_col = str(payload.get("category_col") or "Category [list]")
    out = await asyncio.to_thread(
        run_custom_business_stream_rsi,
        csv_path,
        category_col=cat_col,
        max_wrong_rate=guard,
    )
    return JSONResponse({"ok": True, "result": out})


def _safe_upstream(request: Request, default_url: str) -> str:
    override = request.headers.get("x-mist-upstream", "").strip()
    if override and (
        override.startswith("https://")
        or override.startswith("http://127.0.0.1")
        or override.startswith("http://localhost")
    ):
        return override
    return default_url


async def route_anthropic_messages(request: Request) -> Response:
    return await handle_llm_proxy(request, _safe_upstream(request, ANTHROPIC_UPSTREAM), "/v1/messages", "anthropic")


async def route_openai_chat(request: Request) -> Response:
    return await handle_llm_proxy(request, _safe_upstream(request, OPENAI_UPSTREAM), "/v1/chat/completions", "openai_chat")


async def route_openai_responses(request: Request) -> Response:
    if "chatgpt-account-id" in request.headers and "x-mist-upstream" not in request.headers:
        return await handle_llm_proxy(request, CHATGPT_UPSTREAM, "/codex/responses", "openai_responses")
    return await handle_llm_proxy(request, _safe_upstream(request, OPENAI_UPSTREAM), "/v1/responses", "openai_responses")


async def route_catchall(request: Request) -> Response:
    path = request.path_params.get("subpath", "")
    if "chatgpt-account-id" in request.headers and path.rstrip("/") == "v1/models":
        return await handle_llm_proxy(request, CHATGPT_UPSTREAM, "/codex/models", "passthrough")
    is_anth = (
        "anthropic-version" in request.headers
        or "x-api-key" in request.headers
        or path.startswith("api/")
        or path.startswith("v1/messages/")
    )
    default_up = ANTHROPIC_UPSTREAM if is_anth else OPENAI_UPSTREAM
    return await handle_llm_proxy(request, _safe_upstream(request, default_up), path, "passthrough")


app = Starlette(
    routes=[
        Route("/", route_dashboard, methods=["GET"]),
        Route("/dashboard", route_dashboard, methods=["GET"]),
        Route("/health", route_health, methods=["GET"]),
        Route("/local/audit", route_audit, methods=["GET"]),
        Route("/local/wire", route_local_wire, methods=["GET"]),
        Route("/local/watch", route_local_watch, methods=["GET"]),
        Route("/local/warmup", route_local_warmup, methods=["POST"]),
        Route("/local/redact", route_local_redact, methods=["POST"]),
        Route("/local/restore", route_local_restore, methods=["POST"]),
        Route("/local/org-status", route_local_org_status, methods=["GET"]),
        Route("/local/activate", route_local_activate, methods=["POST"]),
        Route("/local/import-receipt", route_local_import_receipt, methods=["POST", "OPTIONS"]),
        Route("/local/org-terms", route_local_org_terms, methods=["POST"]),
        Route("/local/ciso-report", route_local_ciso_report, methods=["GET"]),
        Route("/enterprise", route_enterprise_deal_room, methods=["GET"]),
        Route("/local/enterprise-rsi", route_enterprise_deal_room, methods=["GET"]),
        Route("/local/enterprise-rsi/custom", route_enterprise_custom_rsi, methods=["POST"]),
        Route("/local/rsi-evolve", route_local_rsi_evolve, methods=["POST"]),
        Route("/local/rsi-reset", route_local_rsi_reset, methods=["POST"]),
        Route("/v1/messages", route_anthropic_messages, methods=["POST"]),
        Route("/v1/chat/completions", route_openai_chat, methods=["POST"]),
        Route("/v1/responses", route_openai_responses, methods=["POST"]),
        Route("/{subpath:path}", route_catchall, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"]),
    ]
)


def _assert_port_available(host: str, port: int) -> None:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    try:
        with socket.create_connection((check_host, port), timeout=0.4):
            raise OSError(f"Address {host}:{port} is already in use")
    except OSError as exc:
        if "already in use" in str(exc):
            raise
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))


def serve_shield(
    host: str = "127.0.0.1",
    port: int = 8787,
    model_repo: str = DEFAULT_MODEL_REPO,
    device: str | None = None,
) -> None:
    global ENGINE
    _assert_port_available(host, port)
    ENGINE = MistShieldEngine(model_repo=model_repo, device=device)
    uvicorn.run(app, host=host, port=port, log_level="warning", ws="none")
