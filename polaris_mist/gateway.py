"""Policy-Bound Reversible Pseudonymization Gateway for Polaris-Mist.

Implements:
  - Outbound tilde pre-escaping [~^r B] -> [~^(r+1) B] outside detected spans,
  - Domain-separated canonical entity-keyed HMAC-SHA256 placeholders
    (0x01 document scope vs. 0x02 session scope),
  - Encrypted original-script mapping (AES-256-GCM-SIV when `cryptography` is
    available, with built-in HMAC-SHA256 stream-AEAD fallback for zero-extra-dep installs),
  - Atomic single-pass sink-gated restoration blocking external tool exfiltration.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import hmac
import os
import re
import struct
import unicodedata

from polaris_mist.sanitizer import UTS39IntervalSanitizer


def _len_pack(*parts: bytes) -> bytes:
    return b"".join(struct.pack(">I", len(p)) + p for p in parts)


def _len_unpack_pair(buf: bytes) -> tuple[bytes, bytes]:
    if len(buf) < 8:
        raise ValueError("Truncated vault record")
    n1 = struct.unpack(">I", buf[:4])[0]
    p1 = buf[4 : 4 + n1]
    off2 = 4 + n1
    n2 = struct.unpack(">I", buf[off2 : off2 + 4])[0]
    p2 = buf[off2 + 4 : off2 + 4 + n2]
    if off2 + 4 + n2 != len(buf):
        raise ValueError("Malformed vault record framing")
    return p1, p2


class _VaultCipher:
    """Uses AES-256-GCM-SIV (RFC 8452) when `cryptography` is installed, else stdlib HMAC-SHA256 AEAD."""

    def __init__(self, key32: bytes) -> None:
        self._key = bytes(key32)
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCMSIV

            self._siv = AESGCMSIV(self._key)
        except Exception:
            self._siv = None

    def encrypt(self, nonce12: bytes, plaintext: bytes, aad: bytes) -> bytes:
        if self._siv is not None:
            return self._siv.encrypt(nonce12, plaintext, aad)
        enc_k = hmac.new(self._key, b"enc\x01" + nonce12, hashlib.sha256).digest()
        mac_k = hmac.new(self._key, b"mac\x01" + nonce12, hashlib.sha256).digest()
        out = bytearray(len(plaintext))
        for blk in range(0, len(plaintext), 32):
            ks = hmac.new(enc_k, struct.pack(">I", blk // 32), hashlib.sha256).digest()
            chunk = plaintext[blk : blk + 32]
            for j, b in enumerate(chunk):
                out[blk + j] = b ^ ks[j]
        tag = hmac.new(mac_k, _len_pack(aad, bytes(out)), hashlib.sha256).digest()
        return bytes(out) + tag

    def decrypt(self, nonce12: bytes, ciphertext: bytes, aad: bytes) -> bytes:
        if self._siv is not None:
            return self._siv.decrypt(nonce12, ciphertext, aad)
        if len(ciphertext) < 32:
            raise ValueError("Invalid ciphertext")
        ct, tag = ciphertext[:-32], ciphertext[-32:]
        mac_k = hmac.new(self._key, b"mac\x01" + nonce12, hashlib.sha256).digest()
        exp = hmac.new(mac_k, _len_pack(aad, ct), hashlib.sha256).digest()
        if not hmac.compare_digest(tag, exp):
            raise ValueError("AEAD authentication failed")
        enc_k = hmac.new(self._key, b"enc\x01" + nonce12, hashlib.sha256).digest()
        out = bytearray(len(ct))
        for blk in range(0, len(ct), 32):
            ks = hmac.new(enc_k, struct.pack(">I", blk // 32), hashlib.sha256).digest()
            chunk = ct[blk : blk + 32]
            for j, b in enumerate(chunk):
                out[blk + j] = b ^ ks[j]
        return bytes(out)


class PolarisReversibleGateway:
    """Session- or document-scoped canonical HMAC reversible pseudonymization gateway."""

    _TOK_RE = re.compile(r"\[(~*)([A-Z_]+_[0-9a-f]{12})\]")
    _SPOOF_BR_RE = re.compile(r"[\[\uff3b]\s*(~*)\s*([A-Z_]+_[0-9a-f]{12})\s*[\]\uff3d]")

    def __init__(
        self,
        master_key: bytes | None = None,
        session_id: str = "default_session",
        principal_id: str = "authorized_caller",
        scope: str = "session",  # "session" (0x02) | "document" (0x01)
        opaque_prefix: bool = False,
    ) -> None:
        if master_key is None:
            master_key = os.urandom(32)
        if len(master_key) < 16:
            raise ValueError("master_key must be at least 16 bytes")
        if scope not in ("session", "document"):
            raise ValueError("scope must be 'session' or 'document'")
        self.session_id = session_id
        self.principal_id = principal_id
        self.scope_doc = scope == "document"
        self.scope_byte = b"\x01" if self.scope_doc else b"\x02"
        self.opaque_prefix = opaque_prefix

        ctx_info = _len_pack(
            b"polaris_prf",
            session_id.encode("utf-8"),
            principal_id.encode("utf-8"),
            self.scope_byte,
        )
        prk = hmac.new(master_key, ctx_info, hashlib.sha256).digest()
        self._k_hmac = bytearray(hmac.new(prk, b"polaris_hmac_subkey\x01", hashlib.sha256).digest())
        self._k_aead = bytearray(hmac.new(prk, b"polaris_siv_subkey\x01", hashlib.sha256).digest())
        self._cipher = _VaultCipher(bytes(self._k_aead))
        self._vault_log: dict[str, list[tuple[bytes, bytes, bool]]] = defaultdict(list)
        self._hex_suffixes: set[str] = set()

    @classmethod
    def sanitize_and_escape_outbound_unredacted(cls, seg: str) -> str:
        clean_seg, _ = UTS39IntervalSanitizer.sanitize_outbound_lossless(seg)
        norm_br = cls._SPOOF_BR_RE.sub(lambda m: f"[{m.group(1)}{m.group(2)}]", clean_seg)
        return cls._TOK_RE.sub(lambda m: f"[~{m.group(1)}{m.group(2)}]", norm_br)

    @classmethod
    def _normalize_inbound_brackets(cls, y: str) -> str:
        def _clean_cand(m: re.Match[str]) -> str:
            inner, _ = UTS39IntervalSanitizer.sanitize_outbound_lossless(m.group(0))
            inner = inner.replace("\uff3b", "[").replace("\uff3d", "]")
            return cls._SPOOF_BR_RE.sub(lambda sm: f"[{sm.group(1)}{sm.group(2)}]", inner)

        cand_re = re.compile(r"[\[\uff3b][^\]\uff3d\n]{12,64}[\]\uff3d]")
        return cand_re.sub(_clean_cand, y)

    def _make_aad(self, doc_id: str, phi: str) -> bytes:
        doc_part = doc_id.encode("utf-8") if self.scope_doc else b""
        return self.scope_byte + _len_pack(
            self.session_id.encode("utf-8"),
            self.principal_id.encode("utf-8"),
            doc_part,
            phi.encode("utf-8"),
        )

    def merge_append_logs(self, other: "PolarisReversibleGateway") -> None:
        """Merge append-only encrypted mapping logs across stateless multi-turn replicas."""
        for phi, recs in other._vault_log.items():
            self._vault_log[phi].extend(recs)
        self._hex_suffixes.update(other._hex_suffixes)

    def pseudonymize(
        self,
        raw_text: str,
        raw_spans: list[tuple[int, int, str]],
        doc_id: str = "doc_0",
    ) -> str:
        """Pseudonymize raw_text over half-open character spans [(start, end, kind), ...]."""
        n_raw = len(raw_text)
        sorted_spans = sorted(raw_spans, key=lambda x: (x[0], x[1]))
        buf: list[str] = []
        cur = 0
        doc_part = doc_id.encode("utf-8") if self.scope_doc else b""

        for idx_sp, (s, e, k) in enumerate(sorted_spans):
            if s < cur or e <= s or e > n_raw:
                continue
            next_s = (
                sorted_spans[idx_sp + 1][0]
                if (idx_sp + 1 < len(sorted_spans) and sorted_spans[idx_sp + 1][0] >= e)
                else n_raw
            )
            while s < e and raw_text[s].isspace():
                s += 1
            while e > s and raw_text[e - 1].isspace():
                e -= 1
            if e <= s:
                continue
            while s > cur and (
                unicodedata.category(raw_text[s]) in ("Mn", "Me", "Mc")
                or ord(raw_text[s]) in (0x200C, 0x200D)
            ):
                s -= 1
            if s > cur and ord(raw_text[s - 1]) in (0x200C, 0x200D):
                s -= 1
            while e < next_s and (
                unicodedata.category(raw_text[e]) in ("Mn", "Me", "Mc")
                or ord(raw_text[e]) in (0x200C, 0x200D)
            ):
                e += 1
            if e < next_s and ord(raw_text[e - 1]) in (0x200C, 0x200D):
                e += 1
            if s < cur or e <= s or e > next_s:
                continue

            k_up = "ENTITY" if self.opaque_prefix else k.upper()
            buf.append(self.sanitize_and_escape_outbound_unredacted(raw_text[cur:s]))
            raw_slice = raw_text[s:e]
            orig_clean, _ = UTS39IntervalSanitizer.sanitize_outbound_lossless(raw_slice)
            if not orig_clean:
                orig_clean = raw_slice
            canon_surf, _ = UTS39IntervalSanitizer.normalize_with_intervals(raw_slice)
            canon_surf = canon_surf.strip() or orig_clean.strip() or orig_clean

            ctx_win = raw_text[max(0, s - 60) : min(n_raw, e + 60)]
            is_spoof = UTS39IntervalSanitizer.detect_mention_is_spoof(
                raw_slice, clause_context=ctx_win
            )

            canon_bytes = canon_surf.encode("utf-8")
            orig_bytes = orig_clean.encode("utf-8")
            msg = self.scope_byte + _len_pack(
                doc_part,
                self.principal_id.encode("utf-8"),
                k_up.encode("utf-8"),
                canon_bytes,
            )
            tag_hex = hmac.new(bytes(self._k_hmac), msg, hashlib.sha256).hexdigest()[:12]
            phi = f"[{k_up}_{tag_hex}]"
            aad = self._make_aad(doc_id, phi)

            nonce = os.urandom(12)
            ct = self._cipher.encrypt(nonce, _len_pack(canon_bytes, orig_bytes), aad)
            self._vault_log[phi].append((nonce, ct, is_spoof))
            self._hex_suffixes.add(tag_hex)
            buf.append(phi)
            cur = e

        buf.append(self.sanitize_and_escape_outbound_unredacted(raw_text[cur:]))
        return "".join(buf)

    def rehydrate(
        self,
        llm_output: str,
        doc_id: str = "doc_0",
        sink: str = "INTERNAL_AUTHORIZED",
    ) -> str:
        """Single-pass sink-gated restoration of authorized placeholders."""
        norm_y = self._normalize_inbound_brackets(llm_output)

        def _repl(m: re.Match[str]) -> str:
            tildes, body = m.group(1), m.group(2)
            phi = f"[{body}]"
            if sink != "INTERNAL_AUTHORIZED":
                if phi in self._vault_log:
                    return "[BLOCKED_SENSITIVE_SINK]"
                return m.group(0)
            if len(tildes) >= 1:
                return f"[{tildes[1:]}{body}]"
            recs = self._vault_log.get(phi)
            if not recs:
                return "[BLOCKED_UNAUTHORIZED_TAG]"
            aad = self._make_aad(doc_id, phi)
            canon_ref: bytes | None = None
            best_clean_orig: bytes | None = None
            first_any_orig: bytes | None = None
            for nonce, ct, is_spoof in recs:
                try:
                    pt = self._cipher.decrypt(nonce, ct, aad)
                except Exception:
                    continue
                c_b, o_b = _len_unpack_pair(pt)
                if canon_ref is None:
                    canon_ref = c_b
                elif c_b != canon_ref:
                    raise RuntimeError("HMAC canonical witness collision detected")
                if first_any_orig is None:
                    first_any_orig = o_b
                if (not is_spoof) and best_clean_orig is None:
                    best_clean_orig = o_b
            if first_any_orig is None:
                return "[BLOCKED_UNAUTHORIZED_TAG]"
            chosen = best_clean_orig if best_clean_orig is not None else first_any_orig
            return chosen.decode("utf-8")

        out = self._TOK_RE.sub(_repl, norm_y)
        if sink != "INTERNAL_AUTHORIZED" and self._hex_suffixes:
            hex_re = re.compile(r"\b(?:[A-Z_]+_)?([0-9a-f]{12})\b")
            out = hex_re.sub(
                lambda m: "[BLOCKED_SENSITIVE_SINK]" if m.group(1) in self._hex_suffixes else m.group(0),
                out,
            )
        return out

    def close(self) -> None:
        for i in range(len(self._k_hmac)):
            self._k_hmac[i] = 0
        for i in range(len(self._k_aead)):
            self._k_aead[i] = 0
        self._vault_log.clear()
        self._hex_suffixes.clear()
