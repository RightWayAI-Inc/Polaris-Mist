"""Interval-Projecting Unicode UTS #39 & UAX #44 Sanitizer for Polaris-Mist.

Computes an O(N) normalized detection view (X_tilde, Pi) over 1,947 official
Unicode UTS #39 single-codepoint confusable skeletons and UAX #44 format controls
with guaranteed half-open interval monotonicity:
    0 <= pi_lo(0) < pi_hi(0) <= pi_lo(1) < ... < pi_hi(N_tilde - 1) <= N,
preserving 10 clean multilingual script families with zero character mutation.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

_SKELETON_CACHE: tuple[dict[str, str], dict[str, str], dict[str, Any]] | None = None


def load_bundled_uts39_skeletons() -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    """Load the bundled offline 1,947-entry UTS #39 single-codepoint skeleton table."""
    global _SKELETON_CACHE
    if _SKELETON_CACHE is not None:
        return _SKELETON_CACHE
    fp = Path(__file__).parent / "uts39_skeletons.json"
    if not fp.is_file():
        fp = Path(__file__).resolve().parent / "uts39_skeletons.json"
    data = json.loads(fp.read_text(encoding="utf-8"))
    _SKELETON_CACHE = (data["pass1_uncond"], data["pass2_script"], data.get("stats", {}))
    return _SKELETON_CACHE


class UTS39IntervalSanitizer:
    """Monotonic interval-projecting Unicode UTS #39 sanitizer."""

    _TOKEN_RUN_RE = re.compile(
        r"[A-Za-z0-9\u00C0-\u024F\u1E00-\u1EFF\u0370-\u058F\u1F00-\u1FFF\uA640-\uA69F]+"
    )
    _WORD_CYRGK_RE = re.compile(r"[\u0370-\u058F\u1F00-\u1FFF]{2,}")
    _NON_ACCENT_ASCII_CONS = frozenset("bdfghjkmpqvxBDFGHJKMPQVX")

    @staticmethod
    def _is_joining_context(raw_text: str, idx: int) -> bool:
        if idx <= 0 or idx + 1 >= len(raw_text):
            return False
        prev_cp = ord(raw_text[idx - 1])
        next_cp = ord(raw_text[idx + 1])
        prev_ok = (0x0600 <= prev_cp <= 0x08FF) or (0x0900 <= prev_cp <= 0x0DFF)
        next_ok = (0x0600 <= next_cp <= 0x08FF) or (0x0900 <= next_cp <= 0x0DFF)
        return prev_ok and next_ok

    @staticmethod
    def _compute_valid_rtl_bidi_positions(raw_text: str) -> set[int]:
        valid: set[int] = set()
        pos = 0
        for line in raw_text.splitlines(keepends=True):
            has_rtl = any(0x0590 <= ord(c) <= 0x08FF for c in line)
            if has_rtl:
                stack: list[int] = []
                paired_isolates: set[int] = set()
                unbalanced = False
                for off, c in enumerate(line):
                    cp = ord(c)
                    if cp in (0x2066, 0x2067, 0x2068):
                        stack.append(pos + off)
                    elif cp == 0x2069:
                        if stack:
                            open_idx = stack.pop()
                            paired_isolates.add(open_idx)
                            paired_isolates.add(pos + off)
                        else:
                            unbalanced = True
                if not unbalanced and not stack:
                    valid.update(paired_isolates)
                    for off, c in enumerate(line):
                        if ord(c) in (0x200E, 0x200F, 0x061C):
                            valid.add(pos + off)
            pos += len(line)
        return valid

    @classmethod
    def is_smuggling_or_control(
        cls, raw_text: str, idx: int, valid_bidi_set: set[int] | None = None
    ) -> bool:
        ch = raw_text[idx]
        cp = ord(ch)
        if (cp < 0x20 and ch not in ("\t", "\n", "\r")) or (0x7F <= cp <= 0x9F):
            return True
        if cp in (0x200C, 0x200D):
            return not cls._is_joining_context(raw_text, idx)
        if 0x202A <= cp <= 0x202E:
            return True
        if cp in (0x200E, 0x200F, 0x061C, 0x2066, 0x2067, 0x2068, 0x2069):
            return (valid_bidi_set is None) or (idx not in valid_bidi_set)
        if cp in (
            0x00AD,
            0x034F,
            0x115F,
            0x1160,
            0x17B4,
            0x17B5,
            0x180B,
            0x180C,
            0x180D,
            0x180E,
            0x200B,
            0x3164,
            0xFEFF,
            0xFFA0,
        ):
            return True
        if (
            0xFE00 <= cp <= 0xFE0F
            or 0xE0100 <= cp <= 0xE01EF
            or 0xE0000 <= cp <= 0xE007F
            or 0xFFF0 <= cp <= 0xFFF8
        ):
            return True
        return unicodedata.category(ch) == "Cf"

    @staticmethod
    def _is_latin_cyrgk_arm_base(ch: str) -> bool:
        cp = ord(ch)
        return (
            (0x0041 <= cp <= 0x005A)
            or (0x0061 <= cp <= 0x007A)
            or (0x00C0 <= cp <= 0x024F)
            or (0x1E00 <= cp <= 0x1EFF)
            or (0x0370 <= cp <= 0x058F)
        )

    @classmethod
    def sanitize_outbound_lossless(cls, raw_text: str) -> tuple[str, list[tuple[int, int]]]:
        """Strip non-rendering smuggling/bidi controls while keeping clean multilingual scripts intact."""
        valid_bidi = cls._compute_valid_rtl_bidi_positions(raw_text)
        chars: list[str] = []
        spans: list[tuple[int, int]] = []
        pending_lo: int | None = None

        for i, ch in enumerate(raw_text):
            if cls.is_smuggling_or_control(raw_text, i, valid_bidi_set=valid_bidi):
                if not spans or chars[-1].isspace():
                    if pending_lo is None:
                        pending_lo = i
                else:
                    spans[-1] = (spans[-1][0], i + 1)
                continue
            cat = unicodedata.category(ch)
            if cat in ("Mn", "Me"):
                if chars and not chars[-1].isspace():
                    if spans[-1][1] == i:
                        cand_nfc = unicodedata.normalize("NFC", chars[-1] + ch)
                        if len(cand_nfc) == 1 and chars[-1] not in cls._NON_ACCENT_ASCII_CONS:
                            chars[-1] = cand_nfc
                            spans[-1] = (spans[-1][0], i + 1)
                            continue
                    if not cls._is_latin_cyrgk_arm_base(chars[-1]):
                        chars.append(ch)
                        spans.append((i, i + 1))
                        continue
                    spans[-1] = (spans[-1][0], i + 1)
                    continue
                if pending_lo is None:
                    pending_lo = i
                continue
            lo = pending_lo if pending_lo is not None else i
            pending_lo = None
            chars.append(ch)
            spans.append((lo, i + 1))
        if spans and pending_lo is not None:
            spans[-1] = (spans[-1][0], len(raw_text))
        return "".join(chars), spans

    @classmethod
    def detect_mention_is_spoof(cls, raw_slice: str, clause_context: str = "") -> bool:
        pass1_uncond, pass2_script, _ = load_bundled_uts39_skeletons()
        valid_bidi = cls._compute_valid_rtl_bidi_positions(raw_slice)
        for idx, ch in enumerate(raw_slice):
            if cls.is_smuggling_or_control(raw_slice, idx, valid_bidi_set=valid_bidi):
                return True
            if ch in pass1_uncond or (0xFF01 <= ord(ch) <= 0xFF5E):
                return True
            if (
                unicodedata.category(ch) in ("Mn", "Me")
                and idx > 0
                and raw_slice[idx - 1] in cls._NON_ACCENT_ASCII_CONS
            ):
                return True

        for m in cls._TOKEN_RUN_RE.finditer(raw_slice):
            w = m.group(0)
            has_lat = any(
                (0x0041 <= ord(c) <= 0x005A)
                or (0x0061 <= ord(c) <= 0x007A)
                or (0x00C0 <= ord(c) <= 0x024F)
                or (0x1E00 <= ord(c) <= 0x1EFF)
                for c in w
            )
            has_cg = any((0x0370 <= ord(c) <= 0x058F) or (0x1F00 <= ord(c) <= 0x1FFF) for c in w)
            if has_lat and has_cg:
                return True
            if has_cg and all(c in pass2_script for c in w if c.isalpha()):
                has_ukr_lat_only = any(
                    ord(c)
                    in (0x0405, 0x0455, 0x0408, 0x0458, 0x0500, 0x0501, 0x051A, 0x051B, 0x051C, 0x051D)
                    for c in w
                )
                if has_ukr_lat_only:
                    return True
                if clause_context:
                    n_lat = sum(1 for c in clause_context if ("A" <= c <= "Z") or ("a" <= c <= "z"))
                    n_nonconf_cg = sum(
                        1
                        for c in clause_context
                        if (0x0370 <= ord(c) <= 0x058F) and (c not in pass2_script)
                    )
                    if n_lat >= 15 and n_nonconf_cg == 0:
                        return True
        return False

    @classmethod
    def normalize_with_intervals(cls, raw_text: str) -> tuple[str, list[tuple[int, int]]]:
        """Compute canonical UTS #39 skeleton text X_tilde and monotonic raw interval map Pi."""
        pass1_uncond, pass2_script, _ = load_bundled_uts39_skeletons()
        chars: list[str] = []
        spans: list[tuple[int, int]] = []
        was_folded: list[bool] = []
        pending_lo: int | None = None

        for i, ch in enumerate(raw_text):
            if cls.is_smuggling_or_control(raw_text, i, valid_bidi_set=None):
                if not spans or chars[-1].isspace():
                    if pending_lo is None:
                        pending_lo = i
                else:
                    spans[-1] = (spans[-1][0], i + 1)
                continue

            cp = ord(ch)
            folded_here = False
            if 0xFF01 <= cp <= 0xFF5E:
                ch = chr(cp - 0xFEE0)
                folded_here = True
            elif cp == 0x3000:
                ch = " "
                folded_here = True
            elif ch in pass1_uncond:
                ch = pass1_uncond[ch]
                folded_here = True

            cat = unicodedata.category(ch)
            if cat in ("Mn", "Me"):
                if chars and not chars[-1].isspace():
                    base_prev = chars[-1]
                    if (
                        (not was_folded[-1])
                        and spans[-1][1] == i
                        and (base_prev not in cls._NON_ACCENT_ASCII_CONS)
                    ):
                        cand_nfc = unicodedata.normalize("NFC", base_prev + ch)
                        if len(cand_nfc) == 1:
                            chars[-1] = cand_nfc
                            spans[-1] = (spans[-1][0], i + 1)
                            continue
                    if not cls._is_latin_cyrgk_arm_base(base_prev):
                        chars.append(ch)
                        spans.append((i, i + 1))
                        was_folded.append(False)
                        continue
                    spans[-1] = (spans[-1][0], i + 1)
                    continue
                if pending_lo is None:
                    pending_lo = i
                continue

            lo = pending_lo if pending_lo is not None else i
            pending_lo = None
            chars.append(ch)
            spans.append((lo, i + 1))
            was_folded.append(folded_here)

        if spans and pending_lo is not None:
            spans[-1] = (spans[-1][0], len(raw_text))

        s1 = "".join(chars)
        if not s1:
            return s1, spans

        out_list = list(s1)
        n_s1 = len(s1)

        def _is_nonconf_cyrgk_arm(c: str) -> bool:
            o = ord(c)
            return ((0x0370 <= o <= 0x058F) or (0x1F00 <= o <= 0x1FFF)) and (c not in pass2_script)

        def _is_lat_or_cjk(c: str) -> bool:
            o = ord(c)
            return (
                (0x0041 <= o <= 0x005A)
                or (0x0061 <= o <= 0x007A)
                or (0x00C0 <= o <= 0x024F)
                or (0x1E00 <= o <= 0x1EFF)
                or (0x4E00 <= o <= 0x9FFF)
            )

        for m in cls._TOKEN_RUN_RE.finditer(s1):
            st, en = m.start(), m.end()
            run = m.group(0)
            left_ch = s1[st - 1] if st > 0 else ""
            right_ch = s1[en] if en < n_s1 else ""
            has_digits = any(c.isdigit() for c in run)
            strict_code_id_adj = (
                left_ch in "@_/:"
                or right_ch in "@_/:"
                or left_ch.isdigit()
                or right_ch.isdigit()
                or has_digits
            )
            if strict_code_id_adj and any(0x00C0 <= ord(c) <= 0x1EFF for c in run):
                for pos in range(st, en):
                    nfd_c = unicodedata.normalize("NFD", out_list[pos])
                    if (
                        len(nfd_c) >= 2
                        and nfd_c[0].isascii()
                        and all(unicodedata.category(x) in ("Mn", "Me") for x in nfd_c[1:])
                    ):
                        out_list[pos] = nfd_c[0]

            if not any(c in pass2_script for c in run):
                continue
            has_latin = any(_is_lat_or_cjk(c) and ord(c) < 0x0300 for c in run)
            has_nonconf = any(_is_nonconf_cyrgk_arm(c) for c in run)
            id_adjacent = (
                strict_code_id_adj
                or left_ch == "-"
                or right_ch == "-"
                or (left_ch == "." and st >= 2 and s1[st - 2].isalnum())
                or (right_ch == "." and en + 1 < n_s1 and s1[en + 1].isalnum())
            )
            line_lo = s1.rfind("\n", max(0, st - 90), st)
            w_lo = (line_lo + 1) if line_lo != -1 else max(0, st - 90)
            line_hi = s1.find("\n", en, min(n_s1, en + 90))
            w_hi = line_hi if line_hi != -1 else min(n_s1, en + 90)
            ctx = s1[w_lo:st] + " " + s1[en:w_hi]
            n_lat_ctx = sum(1 for c in ctx if _is_lat_or_cjk(c))
            n_cg_ctx = sum(1 for c in ctx if 0x0370 <= ord(c) <= 0x058F)
            genuine_cg_words = sum(
                1
                for wm in cls._WORD_CYRGK_RE.finditer(ctx)
                if any(_is_nonconf_cyrgk_arm(ch_w) for ch_w in wm.group(0))
            )

            fold = False
            if has_latin:
                fold = True
            elif not has_nonconf:
                if id_adjacent or genuine_cg_words == 0 or n_lat_ctx >= 2 * max(1, n_cg_ctx):
                    fold = True

            if fold:
                for pos in range(st, en):
                    rep = pass2_script.get(out_list[pos])
                    if rep is not None:
                        out_list[pos] = rep

        s2 = "".join(out_list)
        if len(s2) != len(spans):
            raise RuntimeError(f"Sanitizer interval invariant violated: {len(s2)} != {len(spans)}")
        return s2, spans

    @staticmethod
    def project_spans_to_raw(
        canonical_spans: list[tuple[int, int, str]],
        interval_map: list[tuple[int, int]],
        raw_len: int,
    ) -> list[tuple[int, int, str]]:
        """Project disjoint canonical spans [s_tilde, e_tilde) onto disjoint raw intervals [r_s, r_e)."""
        n_tilde = len(interval_map)
        if n_tilde == 0:
            return []
        out: list[tuple[int, int, str]] = []
        for s, e, k in sorted(canonical_spans, key=lambda x: (x[0], x[1])):
            if s < 0 or e <= s or e > n_tilde:
                continue
            rs = interval_map[s][0]
            re_ = interval_map[e - 1][1]
            if 0 <= rs < re_ <= raw_len:
                out.append((rs, re_, k))
        dedup: list[tuple[int, int, str]] = []
        for rs, re_, k in out:
            if dedup and rs < dedup[-1][1]:
                if re_ > dedup[-1][1] and dedup[-1][2] == k:
                    dedup[-1] = (dedup[-1][0], re_, k)
                continue
            dedup.append((rs, re_, k))
        return dedup
