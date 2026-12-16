"""Inference & Reversible Gateway SDK for Polaris-Mist v2."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from polaris_mist.gateway import PolarisReversibleGateway
from polaris_mist.modeling import (
    NUM_TAGS,
    TASK_PREFIX,
    PolarisMistModel,
    SelectiveMaskCausalWrapper,
    count_overlapping_before,
    decode_bioes_to_spans,
    format_target_output,
    make_backbone_bidirectional,
    tokenize_doc_with_offsets,
)
from polaris_mist.sanitizer import UTS39IntervalSanitizer


class PolarisMistPipeline:
    """Single-pass non-autoregressive semantic redaction & reversible gateway pipeline.

    Supports:
      - Native 8K bidirectional encoders (`Polaris-Mist` 1.0B),
      - Selective bidirectional architectures (`Polaris-Mist Pro` 8B, layers 0-17 causal / 18-35 bi) & All-Bi backbones,
      - Emission-stitched 4K strided inference for arbitrarily long documents,
      - Interval-projecting UTS #39 confusable & invisible-character sanitization,
      - Two-dimensional decoupled Viterbi risk calibration (beta_nc, beta_cl),
      - Policy-bound reversible HMAC pseudonymization with sink-gated restoration.
    """

    def __init__(
        self,
        model: PolarisMistModel,
        tokenizer,
        prefix_ids: list[int],
        punct_isolated: bool = True,
        device: torch.device | str = "cuda",
        recommended_beta_nc: float = 0.0,
        recommended_beta_cl: float = 0.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prefix_ids = prefix_ids
        self.prefix_len = len(prefix_ids)
        self.punct_isolated = punct_isolated
        self.device = torch.device(device)
        self.recommended_beta_nc = float(recommended_beta_nc)
        self.recommended_beta_cl = float(recommended_beta_cl)
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        # Document sequences are sliced into <=4K windows in `_encode_stitched_emissions`,
        # so suppress false HuggingFace >8192 length warnings during full-doc offset tokenization.
        if getattr(tokenizer, "model_max_length", 0) and tokenizer.model_max_length < 1_000_000:
            tokenizer.model_max_length = 1_000_000
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path = "RightWayAI/Polaris-Mist",
        base_model: str | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        merge_lora: bool = True,
        attn_implementation: str = "sdpa",
        token: str | bool | None = None,
    ) -> "PolarisMistPipeline":
        """Load Polaris-Mist from Hugging Face Hub (`RightWayAI/Polaris-Mist`) or a local directory."""
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        if dtype is None:
            dtype = torch.bfloat16

        candidate = Path(model_name_or_path)
        if candidate.is_dir():
            wdir = candidate
        else:
            from huggingface_hub import snapshot_download

            wdir = Path(snapshot_download(repo_id=str(model_name_or_path), token=token))

        head_path = wdir / "span_head_crf.pt"
        if not head_path.exists():
            raise FileNotFoundError(f"Missing Polaris-Mist CRF checkpoint: {head_path}")

        ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
        tok_mode = ckpt.get("tokenization_mode")
        if tok_mode is not None:
            punct_isolated = tok_mode != "default_bpe"
        else:
            punct_isolated = bool(ckpt.get("punct_isolated", True))
        task_prefix = ckpt.get("task_prefix", TASK_PREFIX)
        native_enc = bool(ckpt.get("native_encoder", True))
        tune_mode = ckpt.get("tune_mode", "full")
        bi_start = int(ckpt.get("bi_start_layer", 0))
        rec_bnc = float(ckpt.get("recommended_beta_nc", 0.0))
        rec_bcl = float(ckpt.get("recommended_beta_cl", 0.0))

        if (wdir / "backbone").is_dir():
            backbone_dir = wdir / "backbone"
        elif tune_mode == "full" and (wdir / "full_backbone").is_dir():
            backbone_dir = wdir / "full_backbone"
        elif (wdir / "lora_adapter").is_dir():
            backbone_dir = wdir / "lora_adapter"
        else:
            backbone_dir = wdir

        tok = AutoTokenizer.from_pretrained(str(backbone_dir), trust_remote_code=False, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.sep_token
        prefix_ids = tok(task_prefix, add_special_tokens=True)["input_ids"]
        for stop_id in (tok.sep_token_id, tok.eos_token_id):
            if stop_id is not None and prefix_ids and prefix_ids[-1] == stop_id:
                prefix_ids = prefix_ids[:-1]

        def _load_model_compat(loader, target: str, cfg=None):
            kw: dict[str, Any] = {
                "attn_implementation": attn_implementation,
                "trust_remote_code": False,
            }
            if cfg is not None:
                kw["config"] = cfg
            try:
                return loader.from_pretrained(target, dtype=dtype, **kw)
            except TypeError:
                return loader.from_pretrained(target, torch_dtype=dtype, **kw)

        if native_enc:
            if tune_mode == "full":
                cfg = AutoConfig.from_pretrained(str(backbone_dir), trust_remote_code=False)
                if hasattr(cfg, "reference_compile"):
                    cfg.reference_compile = False
                backbone = _load_model_compat(AutoModel, str(backbone_dir), cfg=cfg)
                hidden_size = cfg.hidden_size
            else:
                from peft import PeftModel

                model_id = base_model or ckpt["base_model"]
                cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
                if hasattr(cfg, "reference_compile"):
                    cfg.reference_compile = False
                base = _load_model_compat(AutoModel, model_id, cfg=cfg)
                hidden_size = cfg.hidden_size
                peft_model = PeftModel.from_pretrained(base, str(backbone_dir))
                backbone = peft_model.merge_and_unload() if merge_lora else peft_model
            span_model = PolarisMistModel(
                backbone, hidden_size=hidden_size, native_encoder=True, dropout=0.0
            )
        else:
            from peft import PeftModel

            model_id = base_model or ckpt["base_model"]
            base = _load_model_compat(AutoModelForCausalLM, model_id)
            if hasattr(base, "lm_head"):
                base.lm_head = nn.Identity()

            if bi_start > 0:
                peft_model = PeftModel.from_pretrained(base, str(backbone_dir))
                core_llm = peft_model.merge_and_unload() if merge_lora else peft_model
                wrapped = SelectiveMaskCausalWrapper(core_llm, bi_start_layer=bi_start)
                hidden_size = base.config.hidden_size
                span_model = PolarisMistModel(
                    wrapped, hidden_size=hidden_size, native_encoder=True, dropout=0.0
                )
            else:
                make_backbone_bidirectional(base)
                peft_model = PeftModel.from_pretrained(base, str(backbone_dir))
                if merge_lora:
                    backbone = peft_model.merge_and_unload()
                    make_backbone_bidirectional(backbone)
                else:
                    backbone = peft_model
                hidden_size = base.config.hidden_size
                span_model = PolarisMistModel(
                    backbone, hidden_size=hidden_size, native_encoder=False, dropout=0.0
                )

        span_model.norm.load_state_dict(ckpt["norm"])
        span_model.classifier.load_state_dict(ckpt["classifier"])
        span_model.crf.load_state_dict(ckpt["crf"])
        span_model.to(device=device)
        span_model.eval()

        return cls(
            model=span_model,
            tokenizer=tok,
            prefix_ids=prefix_ids,
            punct_isolated=punct_isolated,
            device=device,
            recommended_beta_nc=rec_bnc,
            recommended_beta_cl=rec_bcl,
        )

    @torch.inference_mode()
    def encode_cognitive_features(
        self,
        token_ids: list[int],
        prefix_override_ids: list[int] | None = None,
        residual_weight: torch.Tensor | None = None,
        max_window_tokens: int = 3968,
        stride_overlap: int = 512,
        return_raw_normed: bool = False,
    ) -> Any:
        """Encode single document into (emissions [L, 49], unit_hidden [L, D]) with dynamic RABE prefix & neural residual head."""
        active_prefix = prefix_override_ids if prefix_override_ids is not None else self.prefix_ids
        active_prefix_len = len(active_prefix)
        eff_window = max(512, min(max_window_tokens, 4096 - active_prefix_len - 16))
        n_tok = len(token_ids)
        hidden_dim = int(getattr(self.model, "hidden_size", self.model.classifier.in_features))
        if n_tok == 0:
            e0 = torch.empty((0, NUM_TAGS), dtype=torch.float32, device=self.device)
            h0 = torch.empty((0, hidden_dim), dtype=torch.float32, device=self.device)
            return (e0, h0, h0) if return_raw_normed else (e0, h0)

        if n_tok <= eff_window:
            raw_len = active_prefix_len + n_tok
            # Pad to 64-token bucket to prevent Apple Silicon MPS Metal JIT shader recompilation!
            bucket_len = ((raw_len + 63) // 64) * 64
            pad_n = bucket_len - raw_len
            in_ids = torch.tensor(
                [active_prefix + token_ids + [self.pad_id] * pad_n],
                dtype=torch.long,
                device=self.device,
            )
            amask = torch.tensor(
                [[1] * raw_len + [0] * pad_n],
                dtype=torch.long,
                device=self.device,
            )
            dmask = torch.tensor(
                [[True] * n_tok + [False] * pad_n],
                dtype=torch.bool,
                device=self.device,
            )
            out = self.model(
                input_ids=in_ids,
                attention_mask=amask,
                doc_start_idx=active_prefix_len,
                doc_mask=dmask,
                tags=None,
                residual_weight=residual_weight,
                return_normed_hidden=True,
            )
            if return_raw_normed:
                return out["emissions"][0, :n_tok, :], out["normed_hidden"][0, :n_tok, :], out["raw_normed"][0, :n_tok, :]
            return out["emissions"][0, :n_tok, :], out["normed_hidden"][0, :n_tok, :]

        full_e = torch.empty((n_tok, NUM_TAGS), dtype=torch.float32, device=self.device)
        full_h = torch.empty((n_tok, hidden_dim), dtype=torch.float32, device=self.device)
        full_rn = torch.empty((n_tok, hidden_dim), dtype=torch.float32, device=self.device) if return_raw_normed else None
        step = max(256, eff_window - stride_overlap)
        half_ov = stride_overlap // 2
        windows: list[tuple[int, int]] = []
        st = 0
        while st < n_tok:
            en = min(n_tok, st + eff_window)
            windows.append((st, en))
            if en >= n_tok:
                break
            st += step

        for w_idx, (st_w, en_w) in enumerate(windows):
            sub = token_ids[st_w:en_w]
            nd = len(sub)
            in_ids = torch.tensor([active_prefix + sub], dtype=torch.long, device=self.device)
            amask = torch.ones((1, active_prefix_len + nd), dtype=torch.long, device=self.device)
            dmask = torch.ones((1, nd), dtype=torch.bool, device=self.device)
            out = self.model(
                input_ids=in_ids,
                attention_mask=amask,
                doc_start_idx=active_prefix_len,
                doc_mask=dmask,
                tags=None,
                residual_weight=residual_weight,
                return_normed_hidden=True,
            )
            c_lo = 0 if w_idx == 0 else half_ov
            c_hi = nd if w_idx == len(windows) - 1 else max(c_lo + 1, nd - half_ov)
            full_e[st_w + c_lo : st_w + c_hi, :] = out["emissions"][0, c_lo:c_hi, :]
            full_h[st_w + c_lo : st_w + c_hi, :] = out["normed_hidden"][0, c_lo:c_hi, :]
            if full_rn is not None:
                full_rn[st_w + c_lo : st_w + c_hi, :] = out["raw_normed"][0, c_lo:c_hi, :]
        return (full_e, full_h, full_rn) if full_rn is not None else (full_e, full_h)

    def _encode_stitched_emissions(
        self,
        token_seqs: list[list[int]],
        batch_size: int = 8,
        max_window_tokens: int = 3968,
        stride_overlap: int = 512,
        prefix_override_ids: list[int] | None = None,
    ) -> list[torch.Tensor]:
        """Compute full-document FP32 emissions [L_doc, 49], stitching overlapping 4K windows for long docs."""
        active_prefix = prefix_override_ids if prefix_override_ids is not None else self.prefix_ids
        active_prefix_len = len(active_prefix)
        eff_window = max(512, min(max_window_tokens, 4096 - active_prefix_len - 16))
        n_docs = len(token_seqs)
        doc_em: list[torch.Tensor | None] = [None] * n_docs
        short_idxs = [i for i, ids in enumerate(token_seqs) if 0 < len(ids) <= eff_window]
        long_idxs = [i for i, ids in enumerate(token_seqs) if len(ids) > eff_window]

        short_idxs.sort(key=lambda i: len(token_seqs[i]))
        for b0 in range(0, len(short_idxs), batch_size):
            b_idx = short_idxs[b0 : b0 + batch_size]
            raw_max = active_prefix_len + max(len(token_seqs[i]) for i in b_idx)
            bucket_total = ((raw_max + 63) // 64) * 64
            max_doc = bucket_total - active_prefix_len
            in_ids, amask, dmask = [], [], []
            for i in b_idx:
                seq = token_seqs[i]
                nd = len(seq)
                pad_n = max_doc - nd
                in_ids.append(active_prefix + seq + [self.pad_id] * pad_n)
                amask.append([1] * (active_prefix_len + nd) + [0] * pad_n)
                dmask.append([1] * nd + [0] * pad_n)
            out = self.model(
                input_ids=torch.tensor(in_ids, dtype=torch.long, device=self.device),
                attention_mask=torch.tensor(amask, dtype=torch.long, device=self.device),
                doc_start_idx=active_prefix_len,
                doc_mask=torch.tensor(dmask, dtype=torch.bool, device=self.device),
                tags=None,
            )
            em_batch = out["emissions"]
            for k, doc_i in enumerate(b_idx):
                doc_em[doc_i] = em_batch[k, : len(token_seqs[doc_i]), :]

        step = max(256, eff_window - stride_overlap)
        half_ov = stride_overlap // 2
        for doc_i in long_idxs:
            seq = token_seqs[doc_i]
            n_tok = len(seq)
            full_e = torch.empty((n_tok, NUM_TAGS), dtype=torch.float32, device=self.device)
            windows: list[tuple[int, int]] = []
            st = 0
            while st < n_tok:
                en = min(n_tok, st + eff_window)
                windows.append((st, en))
                if en >= n_tok:
                    break
                st += step

            for wb0 in range(0, len(windows), batch_size):
                w_slice = windows[wb0 : wb0 + batch_size]
                max_w = max(en - st for st, en in w_slice)
                in_ids, amask, dmask = [], [], []
                for st_w, en_w in w_slice:
                    sub = seq[st_w:en_w]
                    nd = len(sub)
                    pad_n = max_w - nd
                    in_ids.append(active_prefix + sub + [self.pad_id] * pad_n)
                    amask.append([1] * (active_prefix_len + nd) + [0] * pad_n)
                    dmask.append([1] * nd + [0] * pad_n)
                out = self.model(
                    input_ids=torch.tensor(in_ids, dtype=torch.long, device=self.device),
                    attention_mask=torch.tensor(amask, dtype=torch.long, device=self.device),
                    doc_start_idx=active_prefix_len,
                    doc_mask=torch.tensor(dmask, dtype=torch.bool, device=self.device),
                    tags=None,
                )
                em_w = out["emissions"]
                for wk, (st_w, en_w) in enumerate(w_slice):
                    w_idx = wb0 + wk
                    c_lo = 0 if w_idx == 0 else half_ov
                    c_hi = (en_w - st_w) if w_idx == len(windows) - 1 else max(c_lo + 1, (en_w - st_w) - half_ov)
                    full_e[st_w + c_lo : st_w + c_hi, :] = em_w[wk, c_lo:c_hi, :]
            doc_em[doc_i] = full_e

        return [e if e is not None else torch.empty((0, NUM_TAGS), device=self.device) for e in doc_em]

    @torch.inference_mode()
    def detect_batch(
        self,
        texts: list[str],
        batch_size: int = 8,
        include_char_offsets: bool = True,
        sanitize_unicode: bool = True,
        beta_nc: float | None = None,
        beta_cl: float | None = None,
        use_recommended_calibration: bool = False,
        max_window_tokens: int = 3968,
    ) -> list[list[dict[str, Any]]]:
        """Detect exact D12 sensitive spans across a batch of documents."""
        if not texts:
            return []

        b_nc = (
            self.recommended_beta_nc
            if (beta_nc is None and use_recommended_calibration)
            else float(beta_nc or 0.0)
        )
        b_cl = (
            self.recommended_beta_cl
            if (beta_cl is None and use_recommended_calibration)
            else float(beta_cl or 0.0)
        )

        norm_texts: list[str] = []
        imaps: list[list[tuple[int, int]] | None] = []
        for raw_t in texts:
            if sanitize_unicode:
                nt, mp = UTS39IntervalSanitizer.normalize_with_intervals(raw_t)
                norm_texts.append(nt)
                imaps.append(mp)
            else:
                norm_texts.append(raw_t)
                imaps.append(None)

        encs = [
            tokenize_doc_with_offsets(self.tokenizer, nt, punct_isolated=self.punct_isolated)
            for nt in norm_texts
        ]
        token_seqs = [e["input_ids"] for e in encs]
        em_list = self._encode_stitched_emissions(
            token_seqs, batch_size=batch_size, max_window_tokens=max_window_tokens
        )

        results: list[list[dict[str, Any]]] = [[] for _ in texts]
        non_empty = [i for i, e in enumerate(em_list) if e.shape[0] > 0]
        non_empty.sort(key=lambda i: em_list[i].shape[0])

        for b0 in range(0, len(non_empty), batch_size):
            b_idx = non_empty[b0 : b0 + batch_size]
            max_l = max(em_list[i].shape[0] for i in b_idx)
            em_pad = torch.zeros((len(b_idx), max_l, NUM_TAGS), dtype=torch.float32, device=self.device)
            mk_pad = torch.zeros((len(b_idx), max_l), dtype=torch.bool, device=self.device)
            for k, doc_i in enumerate(b_idx):
                ln = em_list[doc_i].shape[0]
                em_pad[k, :ln, :] = em_list[doc_i]
                mk_pad[k, :ln] = True

            paths = self.model.crf.viterbi_decode(em_pad, mk_pad, beta_nc=b_nc, beta_cl=b_cl)
            for k, doc_i in enumerate(b_idx):
                raw_txt = texts[doc_i]
                norm_txt = norm_texts[doc_i]
                canon_spans = decode_bioes_to_spans(norm_txt, encs[doc_i]["offset_mapping"], paths[k])
                mp = imaps[doc_i]
                if mp is not None:
                    raw_spans = UTS39IntervalSanitizer.project_spans_to_raw(
                        canon_spans, mp, len(raw_txt)
                    )
                else:
                    raw_spans = canon_spans

                mentions: list[dict[str, Any]] = []
                emap: dict[tuple[str, str], str] = {}
                for rs, re_, kind in raw_spans:
                    raw_slice = raw_txt[rs:re_]
                    stripped = raw_slice.strip()
                    if not stripped:
                        continue
                    lead = len(raw_slice) - len(raw_slice.lstrip())
                    adj_s = rs + lead
                    adj_e = adj_s + len(stripped)
                    if raw_txt[adj_s:adj_e] != stripped:
                        continue
                    occ = count_overlapping_before(raw_txt, stripped, adj_s)
                    canon_key, _ = UTS39IntervalSanitizer.normalize_with_intervals(stripped)
                    ref = emap.setdefault((kind, canon_key or stripped), f"e{len(emap)}")
                    item: dict[str, Any] = {
                        "quote": stripped,
                        "occurrence": occ,
                        "kind": kind,
                        "entity_ref": ref,
                    }
                    if include_char_offsets:
                        item["start"] = adj_s
                        item["end"] = adj_e
                    mentions.append(item)
                results[doc_i] = mentions

        return results

    def detect(
        self,
        text: str,
        include_char_offsets: bool = True,
        sanitize_unicode: bool = True,
        beta_nc: float | None = None,
        beta_cl: float | None = None,
        use_recommended_calibration: bool = False,
    ) -> list[dict[str, Any]]:
        """Detect sensitive D12 spans in a single document."""
        return self.detect_batch(
            [text],
            batch_size=1,
            include_char_offsets=include_char_offsets,
            sanitize_unicode=sanitize_unicode,
            beta_nc=beta_nc,
            beta_cl=beta_cl,
            use_recommended_calibration=use_recommended_calibration,
        )[0]

    def detect_compact(self, text: str, sanitize_unicode: bool = True) -> str:
        """Return compact tuple JSON `[["quote", occ, "kind"], ...]`."""
        mentions = self.detect(text, include_char_offsets=False, sanitize_unicode=sanitize_unicode)
        return format_target_output(mentions, protocol="compact")

    def redact(
        self,
        text: str,
        placeholder_fmt: str = "[{kind_upper}_{entity_ref}]",
        sanitize_unicode: bool = True,
        beta_nc: float | None = None,
        beta_cl: float | None = None,
        use_recommended_calibration: bool = False,
    ) -> dict[str, Any]:
        """Redact all detected spans reversibly and return redacted text + span mapping."""
        mentions = self.detect(
            text,
            include_char_offsets=True,
            sanitize_unicode=sanitize_unicode,
            beta_nc=beta_nc,
            beta_cl=beta_cl,
            use_recommended_calibration=use_recommended_calibration,
        )
        valid = sorted(
            [m for m in mentions if m.get("start", -1) >= 0 and m.get("end", -1) > m["start"]],
            key=lambda x: x["start"],
        )
        pieces: list[str] = []
        cursor = 0
        for m in valid:
            st, en = m["start"], m["end"]
            if st < cursor:
                continue
            pieces.append(text[cursor:st])
            pieces.append(
                placeholder_fmt.format(
                    kind=m["kind"],
                    kind_upper=m["kind"].upper(),
                    entity_ref=m["entity_ref"],
                )
            )
            cursor = en
        pieces.append(text[cursor:])
        return {"redacted_text": "".join(pieces), "mentions": valid}

    def create_gateway(
        self,
        master_key: bytes | None = None,
        session_id: str = "default_session",
        principal_id: str = "authorized_caller",
        scope: str = "session",
        opaque_prefix: bool = False,
    ) -> PolarisReversibleGateway:
        """Create a policy-bound reversible HMAC pseudonymization gateway."""
        return PolarisReversibleGateway(
            master_key=master_key,
            session_id=session_id,
            principal_id=principal_id,
            scope=scope,
            opaque_prefix=opaque_prefix,
        )

    def pseudonymize(
        self,
        text: str,
        gateway: PolarisReversibleGateway | None = None,
        doc_id: str = "doc_0",
        beta_nc: float | None = None,
        beta_cl: float | None = None,
        use_recommended_calibration: bool = True,
    ) -> dict[str, Any]:
        """Detect spans under UTS #39 sanitization and emit HMAC-pseudonymized prompt + gateway."""
        gw = gateway or self.create_gateway()
        mentions = self.detect(
            text,
            include_char_offsets=True,
            sanitize_unicode=True,
            beta_nc=beta_nc,
            beta_cl=beta_cl,
            use_recommended_calibration=use_recommended_calibration,
        )
        spans = [(m["start"], m["end"], m["kind"]) for m in mentions]
        prompt = gw.pseudonymize(text, spans, doc_id=doc_id)
        return {"pseudonymized_text": prompt, "mentions": mentions, "gateway": gw}


def main() -> None:
    ap = argparse.ArgumentParser(description="Polaris-Mist v2 Semantic Redaction & Gateway CLI")
    ap.add_argument("--model", default="RightWayAI/Polaris-Mist", help="HF model ID or local path")
    ap.add_argument("--device", default=None, help="Device override (cuda or cpu)")
    ap.add_argument("--text", default=None, help="Input text to detect/redact")
    ap.add_argument("--input-file", default=None, help="Optional UTF-8 text file to process")
    ap.add_argument("--redact", action="store_true", help="Include reversibly redacted text")
    ap.add_argument("--hmac-gateway", action="store_true", help="Emit cryptographic HMAC placeholders")
    ap.add_argument("--beta-nc", type=float, default=None, help="Non-clause log-odds shift (<= 0)")
    ap.add_argument("--beta-cl", type=float, default=None, help="Clause log-odds shift (>= 0)")
    args = ap.parse_args()

    if not args.text and not args.input_file:
        ap.error("Provide --text or --input-file")
    text = args.text if args.text is not None else Path(args.input_file).read_text(encoding="utf-8")

    t_load = time.perf_counter()
    pipe = PolarisMistPipeline.from_pretrained(args.model, device=args.device)
    load_s = time.perf_counter() - t_load

    t0 = time.perf_counter()
    if args.hmac_gateway:
        gw_out = pipe.pseudonymize(text, beta_nc=args.beta_nc, beta_cl=args.beta_cl)
        res = {"pseudonymized_text": gw_out["pseudonymized_text"], "mentions": gw_out["mentions"]}
    elif args.redact:
        res = pipe.redact(text, beta_nc=args.beta_nc, beta_cl=args.beta_cl)
    else:
        res = {"mentions": pipe.detect(text, beta_nc=args.beta_nc, beta_cl=args.beta_cl)}
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print(
        json.dumps(
            {"load_s": round(load_s, 2), "latency_ms": round(dt_ms, 1), **res},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
