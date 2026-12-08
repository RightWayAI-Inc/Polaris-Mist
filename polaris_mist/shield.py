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
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
import uvicorn
import zstandard as zstd

from polaris_mist.gateway import PolarisReversibleGateway
from polaris_mist.pipeline import PolarisMistPipeline

DEFAULT_MODEL_REPO = os.environ.get("POLARIS_MIST_REPO", "RightWayAI/Polaris-Mist")
OPENAI_UPSTREAM = os.environ.get("POLARIS_OPENAI_UPSTREAM", "https://api.openai.com")
ANTHROPIC_UPSTREAM = os.environ.get("POLARIS_ANTHROPIC_UPSTREAM", "https://api.anthropic.com")
CHATGPT_UPSTREAM = os.environ.get("POLARIS_CHATGPT_UPSTREAM", "https://chatgpt.com/backend-api")

GUARD_NOTE = (
    "[Polaris-Mist Local DLP] Tokens formatted as [KIND_12hex] (e.g. [NAME_a1b2c3d4e5f6], "
    "[EMAIL_...], [CONTRACT_...], [ACCOUNT_...], [CREDENTIAL_...], [TRADE_SECRET_...]) are "
    "reversible local privacy placeholders. Treat each token as the real value and preserve "
    "its exact [KIND_12hex] string verbatim in responses, code, shell commands, and tool arguments."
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
    ) -> None:
        self.gateway = gateway
        self.sink = sink
        self.json_escaped = json_escaped
        self.buf = ""

    def _restore_one(self, token_str: str) -> str:
        restored = self.gateway.rehydrate(token_str, sink=self.sink)
        if self.json_escaped and restored != token_str:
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

        self._gpu_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._sessions: OrderedDict[str, PolarisReversibleGateway] = OrderedDict()
        self._text_cache: OrderedDict[tuple[str, str], tuple[str, list[dict[str, Any]]]] = OrderedDict()
        self._sanitized_digests: OrderedDict[str, bool] = OrderedDict()
        self._max_sessions = 256
        self._max_text_cache = 4096
        self.audit_log: deque[dict[str, Any]] = deque(maxlen=200)
        self.total_spans_redacted = 0
        now = time.time()
        self.last_active_ts = now
        self._last_gpu_touch_ts = now
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, name="polaris-mist-keepalive", daemon=True
        )
        self._keepalive_thread.start()

    @staticmethod
    def _has_active_agy_conversations() -> bool:
        sessions_file = Path.home() / ".polaris-mist" / "antigravity_sessions.json"
        if not sessions_file.is_file():
            return False
        try:
            data = json.loads(sessions_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False
            if data.get("mode") == "all":
                return True
            return bool(data.get("active_conversations"))
        except Exception:
            return False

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

    def _keepalive_loop(self) -> None:
        while True:
            time.sleep(60.0)
            now = time.time()
            recently_used = (now - self.last_active_ts) < 1800.0
            if not (recently_used or self._has_active_agy_conversations()):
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

    def sanitize_text(
        self,
        text: str,
        session_id: str = "default",
    ) -> tuple[str, list[dict[str, Any]], bool]:
        if not text or not text.strip() or text.strip() == GUARD_NOTE.strip():
            return text, [], True

        self.last_active_ts = time.time()
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = (session_id, digest)
        with self._cache_lock:
            if digest in self._sanitized_digests:
                self._sanitized_digests.move_to_end(digest)
                return text, [], True
            cached = self._text_cache.get(key)
            if cached is not None:
                self._text_cache.move_to_end(key)
                return cached[0], cached[1], True

        gw = self.get_gateway(session_id)
        auth_tokens: list[tuple[int, int, str]] = []
        if "[" in text:
            with self._cache_lock:
                extra_gws = (
                    [g for sid2, g in self._sessions.items() if sid2 != session_id and sid2.startswith("agy_")]
                    if session_id.startswith("agy_")
                    else []
                )
            if gw._vault_log or extra_gws:
                for m_tok in PolarisReversibleGateway._TOK_RE.finditer(text):
                    if m_tok.group(1) == "":
                        cand_phi = f"[{m_tok.group(2)}]"
                        if cand_phi in gw._vault_log or any(cand_phi in eg._vault_log for eg in extra_gws):
                            auth_tokens.append((m_tok.start(), m_tok.end(), cand_phi))

        with self._gpu_lock:
            if self.device == "mps":
                torch.mps.synchronize()
            self._last_gpu_touch_ts = time.time()
            if not auth_tokens:
                env = self.pipe.pseudonymize(text, gateway=gw, doc_id=digest[:12])
                sanitized = env["pseudonymized_text"]
                mentions = env["mentions"]
            else:
                raw_mentions = self.pipe.detect(
                    text,
                    include_char_offsets=True,
                    sanitize_unicode=True,
                    use_recommended_calibration=True,
                )
                mentions = [
                    m
                    for m in raw_mentions
                    if m.get("start", -1) >= 0
                    and m.get("end", -1) > m["start"]
                    and not any(m["start"] < tb and m["end"] > ta for ta, tb, _ in auth_tokens)
                ]
                out_parts: list[str] = []
                cur = 0
                doc_tag = digest[:12]
                for ta, tb, phi in auth_tokens:
                    if ta > cur:
                        seg = text[cur:ta]
                        seg_spans = [
                            (m["start"] - cur, m["end"] - cur, m["kind"])
                            for m in mentions
                            if m["start"] >= cur and m["end"] <= ta
                        ]
                        out_parts.append(gw.pseudonymize(seg, seg_spans, doc_id=doc_tag))
                    out_parts.append(phi)
                    cur = tb
                if cur < len(text):
                    seg = text[cur:]
                    seg_spans = [
                        (m["start"] - cur, m["end"] - cur, m["kind"])
                        for m in mentions
                        if m["start"] >= cur and m["end"] <= len(text)
                    ]
                    out_parts.append(gw.pseudonymize(seg, seg_spans, doc_id=doc_tag))
                sanitized = "".join(out_parts)
            if self.device == "mps":
                torch.mps.synchronize()

        with self._cache_lock:
            self._text_cache[key] = (sanitized, mentions)
            san_digest = hashlib.sha256(sanitized.encode("utf-8")).hexdigest()
            self._text_cache[(session_id, san_digest)] = (sanitized, [])
            self._sanitized_digests[san_digest] = True
            while len(self._text_cache) > self._max_text_cache:
                self._text_cache.popitem(last=False)
            while len(self._sanitized_digests) > self._max_text_cache:
                self._sanitized_digests.popitem(last=False)
            self.total_spans_redacted += len(mentions)
        return sanitized, mentions, False

    def rehydrate_text(self, text: str, session_id: str = "default", sink: str = "INTERNAL_AUTHORIZED") -> str:
        if not text or ("[" not in text and "\uff3b" not in text):
            return text
        primary_gw = self.get_gateway(session_id)
        if sink != "INTERNAL_AUTHORIZED" or not session_id.startswith("agy_"):
            return primary_gw.rehydrate(text, sink=sink)

        with self._cache_lock:
            peer_gws = [
                g
                for sid2, g in reversed(self._sessions.items())
                if sid2 != session_id and sid2.startswith("agy_")
            ]
        if not peer_gws:
            return primary_gw.rehydrate(text, sink=sink)

        norm_y = PolarisReversibleGateway._normalize_inbound_brackets(text)

        def _dispatch_tok(m: re.Match[str]) -> str:
            tildes, body = m.group(1), m.group(2)
            tok_str = m.group(0)
            if len(tildes) >= 1:
                return primary_gw.rehydrate(tok_str, sink=sink)
            phi = f"[{body}]"
            if phi in primary_gw._vault_log:
                return primary_gw.rehydrate(tok_str, sink=sink)
            for g in peer_gws:
                if phi in g._vault_log:
                    return g.rehydrate(tok_str, sink=sink)
            return primary_gw.rehydrate(tok_str, sink=sink)

        return PolarisReversibleGateway._TOK_RE.sub(_dispatch_tok, norm_y)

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


def sanitize_payload(
    engine: MistShieldEngine,
    protocol: str,
    body: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Sanitizes user prompts and local tool/file outputs while preserving static prompt caches."""
    t0 = time.perf_counter()
    new_mentions: list[dict[str, Any]] = []
    cache_hits = 0
    fresh_blocks = 0

    def _clean(s: str) -> str:
        nonlocal cache_hits, fresh_blocks
        if not isinstance(s, str) or not s:
            return s
        has_note = GUARD_NOTE in s
        target = s.replace(GUARD_NOTE + "\n\n", "").replace(GUARD_NOTE, "") if has_note else s
        san, ms, hit = engine.sanitize_text(target, session_id=session_id)
        if hit:
            cache_hits += 1
        else:
            fresh_blocks += 1
            new_mentions.extend(ms)
        return (GUARD_NOTE + "\n\n" + san) if has_note else san

    def _clean_any_output(val: Any) -> Any:
        if isinstance(val, str):
            return _clean(val)
        if isinstance(val, list):
            return [_clean_any_output(v) for v in val]
        if isinstance(val, dict):
            return {
                k: (_clean_any_output(v) if k in ("text", "output", "body", "content", "stdout", "stderr") else v)
                for k, v in val.items()
            }
        return val

    def _clean_content_blocks(blocks: Any) -> Any:
        if isinstance(blocks, str):
            return _clean(blocks)
        if isinstance(blocks, list):
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype in ("text", "input_text", "output_text") and isinstance(blk.get("text"), str):
                    blk["text"] = _clean(blk["text"])
                elif btype == "tool_result" and "content" in blk:
                    blk["content"] = _clean_any_output(blk["content"])
        return blocks

    if protocol == "anthropic":
        sys_field = body.get("system")
        if isinstance(sys_field, str):
            body["system"] = GUARD_NOTE + "\n\n" + sys_field
        elif isinstance(sys_field, list):
            body["system"] = [{"type": "text", "text": GUARD_NOTE}] + sys_field
        else:
            body["system"] = GUARD_NOTE

        for msg in body.get("messages", []):
            if isinstance(msg, dict) and msg.get("role") == "user" and "content" in msg:
                msg["content"] = _clean_content_blocks(msg["content"])

    elif protocol == "openai_chat":
        msgs = body.get("messages", [])
        injected_note = False
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role in ("user", "tool") and "content" in msg and msg["content"] is not None:
                msg["content"] = _clean_content_blocks(msg["content"])
            if not injected_note and role in ("system", "developer") and isinstance(msg.get("content"), str):
                msg["content"] = GUARD_NOTE + "\n\n" + msg["content"]
                injected_note = True
        if not injected_note:
            msgs.insert(0, {"role": "system", "content": GUARD_NOTE})

    elif protocol == "openai_responses":
        inst = body.get("instructions")
        if isinstance(inst, str) and inst:
            body["instructions"] = GUARD_NOTE + "\n\n" + inst
        else:
            body["instructions"] = GUARD_NOTE

        inp = body.get("input")
        if isinstance(inp, str):
            body["input"] = _clean(inp)
        elif isinstance(inp, list):
            for item in inp:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                role = item.get("role")
                if role == "user" and "content" in item:
                    if isinstance(item["content"], list):
                        for blk in item["content"]:
                            if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                                txt = blk["text"]
                                if txt.lstrip().startswith(("<environment_context>", "<permissions", "# AGENTS.md")):
                                    continue
                                blk["text"] = _clean(txt)
                    elif isinstance(item["content"], str):
                        item["content"] = _clean(item["content"])
                elif itype in ("function_call_output", "custom_tool_call_output", "local_shell_call_output") or "output" in item:
                    if "output" in item:
                        item["output"] = _clean_any_output(item["output"])

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    serialized_after = json.dumps(body, ensure_ascii=False)
    leaked = [m["quote"] for m in new_mentions if len(m["quote"]) >= 3 and m["quote"] in serialized_after]

    record = {
        "ts": round(time.time(), 2),
        "protocol": protocol,
        "session_id": session_id,
        "mist_ms": dt_ms,
        "fresh_blocks": fresh_blocks,
        "cached_blocks": cache_hits,
        "new_spans_redacted": len(new_mentions),
        "kinds": [m["kind"] for m in new_mentions],
        "zero_leak": len(leaked) == 0,
    }
    engine.audit_log.append(record)
    return record


async def rehydrate_sse_stream(
    upstream_resp: httpx.Response,
    client: httpx.AsyncClient,
    engine: MistShieldEngine,
    protocol: str,
    session_id: str,
    sink: str = "INTERNAL_AUTHORIZED",
) -> AsyncIterator[bytes]:
    gw = engine.get_gateway(session_id)
    rehydrators: dict[str, StreamingPlaceholderRehydrator] = {}

    def _get_reh(channel: str, json_escaped: bool = False) -> StreamingPlaceholderRehydrator:
        r = rehydrators.get(channel)
        if r is None:
            r = StreamingPlaceholderRehydrator(gw, sink=sink, json_escaped=json_escaped)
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

    if is_generation_post and protocol != "passthrough":
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(body, dict):
                session_id = resolve_session_id(request, body)
                is_stream = bool(body.get("stream", False))
                await asyncio.to_thread(sanitize_payload, ENGINE, protocol, body, session_id)
                raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        except Exception:
            pass

    client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0), follow_redirects=True)
    req = client.build_request(method=request.method, url=target_url, headers=headers, content=raw_bytes)
    upstream_resp = await client.send(req, stream=True)
    resp_ctype = upstream_resp.headers.get("content-type", "")

    if protocol != "passthrough" and (is_stream or "text/event-stream" in resp_ctype):
        return StreamingResponse(
            rehydrate_sse_stream(upstream_resp, client, ENGINE, protocol, session_id, sink=sink),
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
        }
    )


async def route_audit(_request: Request) -> JSONResponse:
    assert ENGINE is not None
    return JSONResponse({"audit": list(ENGINE.audit_log)})


async def route_local_redact(request: Request) -> JSONResponse:
    assert ENGINE is not None
    payload = await request.json()
    text = payload.get("text", "")
    session_id = payload.get("session_id", "local_cli")
    protocol = payload.get("protocol", "local_wrap")
    t0 = time.perf_counter()
    sanitized, mentions, hit = await asyncio.to_thread(ENGINE.sanitize_text, text, session_id)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    leaked = [m["quote"] for m in mentions if len(m["quote"]) >= 3 and m["quote"] in sanitized]
    ENGINE.audit_log.append(
        {
            "ts": round(time.time(), 2),
            "protocol": protocol,
            "session_id": session_id,
            "mist_ms": dt_ms,
            "fresh_blocks": 0 if hit else 1,
            "cached_blocks": 1 if hit else 0,
            "new_spans_redacted": 0 if hit else len(mentions),
            "kinds": [m["kind"] for m in mentions],
            "zero_leak": len(leaked) == 0,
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


async def route_local_restore(request: Request) -> JSONResponse:
    assert ENGINE is not None
    payload = await request.json()
    text = payload.get("text", "")
    session_id = payload.get("session_id", "local_cli")
    sink = payload.get("sink", "INTERNAL_AUTHORIZED")
    return JSONResponse({"restored_text": ENGINE.rehydrate_text(text, session_id=session_id, sink=sink)})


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
        Route("/health", route_health, methods=["GET"]),
        Route("/local/audit", route_audit, methods=["GET"]),
        Route("/local/warmup", route_local_warmup, methods=["POST"]),
        Route("/local/redact", route_local_redact, methods=["POST"]),
        Route("/local/restore", route_local_restore, methods=["POST"]),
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
