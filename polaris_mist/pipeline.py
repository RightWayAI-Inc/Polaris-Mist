"""Inference SDK for Polaris-Mist Semantic Redaction."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from polaris_mist.modeling import (
    TASK_PREFIX,
    PolarisMistModel,
    count_overlapping_before,
    decode_bioes_to_mentions,
    format_target_output,
    make_backbone_bidirectional,
    resolve_occurrence_start,
    tokenize_doc_with_offsets,
)


class PolarisMistPipeline:
    """Single-forward-pass non-autoregressive semantic redaction pipeline.

    Example:
        from polaris_mist import PolarisMistPipeline

        pipe = PolarisMistPipeline.from_pretrained("RightWayAI/Polaris-Mist")
        result = pipe.redact("Contact Sarah Jenkins at s.jenkins@northstar.io regarding $183.00.")
        print(result["redacted_text"])
    """

    def __init__(
        self,
        model: PolarisMistModel,
        tokenizer,
        prefix_ids: list[int],
        punct_isolated: bool = True,
        device: torch.device | str = "cuda",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prefix_ids = prefix_ids
        self.prefix_len = len(prefix_ids)
        self.punct_isolated = punct_isolated
        self.device = torch.device(device)
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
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
        """Load Polaris-Mist from a Hugging Face Hub repository ID or a local directory."""
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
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
        punct_isolated = bool(ckpt.get("punct_isolated", True))
        task_prefix = ckpt.get("task_prefix", TASK_PREFIX)
        native_enc = bool(ckpt.get("native_encoder", True))
        tune_mode = ckpt.get("tune_mode", "full")

        # Support clean `backbone/` layout as well as legacy `full_backbone/` or `lora_adapter/`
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
        if tok.sep_token_id is not None and prefix_ids and prefix_ids[-1] == tok.sep_token_id:
            prefix_ids = prefix_ids[:-1]
        elif tok.eos_token_id is not None and prefix_ids and prefix_ids[-1] == tok.eos_token_id:
            prefix_ids = prefix_ids[:-1]

        def _from_pretrained_compat(loader, target: str):
            try:
                return loader.from_pretrained(
                    target,
                    dtype=dtype,
                    attn_implementation=attn_implementation,
                    trust_remote_code=False,
                )
            except TypeError:
                return loader.from_pretrained(
                    target,
                    torch_dtype=dtype,
                    attn_implementation=attn_implementation,
                    trust_remote_code=False,
                )

        if native_enc:
            if tune_mode == "full":
                backbone = _from_pretrained_compat(AutoModel, str(backbone_dir))
                hidden_size = backbone.config.hidden_size
            else:
                from peft import PeftModel

                model_id = base_model or ckpt["base_model"]
                base = _from_pretrained_compat(AutoModel, model_id)
                hidden_size = base.config.hidden_size
                peft_model = PeftModel.from_pretrained(base, str(backbone_dir))
                backbone = peft_model.merge_and_unload() if merge_lora else peft_model
            span_model = PolarisMistModel(
                backbone, hidden_size=hidden_size, native_encoder=True, dropout=0.0
            )
        else:
            from peft import PeftModel

            model_id = base_model or ckpt["base_model"]
            base = _from_pretrained_compat(AutoModelForCausalLM, model_id)
            if hasattr(base, "lm_head"):
                base.lm_head = nn.Identity()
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
        )

    @torch.inference_mode()
    def detect_batch(
        self,
        texts: list[str],
        batch_size: int = 8,
        include_char_offsets: bool = True,
    ) -> list[list[dict[str, Any]]]:
        """Detect D12 sensitive spans across a batch of documents in one forward + Viterbi pass."""
        if not texts:
            return []

        results: list[list[dict[str, Any]]] = [[] for _ in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))

        for b0 in range(0, len(order), batch_size):
            b_idx = order[b0 : b0 + batch_size]
            b_texts = [texts[i] for i in b_idx]
            encs = [
                tokenize_doc_with_offsets(self.tokenizer, t, punct_isolated=self.punct_isolated)
                for t in b_texts
            ]

            non_empty = [j for j, e in enumerate(encs) if len(e["input_ids"]) > 0]
            if not non_empty:
                continue

            sub_encs = [encs[j] for j in non_empty]
            max_doc = max(len(e["input_ids"]) for e in sub_encs)
            in_ids, amask, dmask = [], [], []
            for e in sub_encs:
                nd = len(e["input_ids"])
                pad_n = max_doc - nd
                in_ids.append(self.prefix_ids + e["input_ids"] + [self.pad_id] * pad_n)
                amask.append([1] * (self.prefix_len + nd) + [0] * pad_n)
                dmask.append([1] * nd + [0] * pad_n)

            dmask_t = torch.tensor(dmask, dtype=torch.bool, device=self.device)
            out = self.model(
                input_ids=torch.tensor(in_ids, dtype=torch.long, device=self.device),
                attention_mask=torch.tensor(amask, dtype=torch.long, device=self.device),
                doc_start_idx=self.prefix_len,
                doc_mask=dmask_t,
                tags=None,
            )
            paths = self.model.crf.viterbi_decode(out["emissions"], dmask_t)

            for sub_k, j in enumerate(non_empty):
                orig_idx = b_idx[j]
                txt = b_texts[j]
                mentions = decode_bioes_to_mentions(
                    txt, sub_encs[sub_k]["offset_mapping"], paths[sub_k], count_overlapping_before
                )
                if include_char_offsets:
                    for m in mentions:
                        st = resolve_occurrence_start(txt, m["quote"], m["occurrence"])
                        m["start"] = st
                        m["end"] = st + len(m["quote"]) if st != -1 else -1
                results[orig_idx] = mentions

        return results

    def detect(self, text: str, include_char_offsets: bool = True) -> list[dict[str, Any]]:
        """Detect sensitive D12 spans in a single document."""
        return self.detect_batch([text], batch_size=1, include_char_offsets=include_char_offsets)[0]

    def detect_compact(self, text: str) -> str:
        """Return compact tuple JSON `[["quote", occ, "kind"], ...]`."""
        mentions = self.detect(text, include_char_offsets=False)
        return format_target_output(mentions, protocol="compact")

    def redact(
        self,
        text: str,
        placeholder_fmt: str = "[{kind_upper}_{entity_ref}]",
    ) -> dict[str, Any]:
        """Redact all detected spans reversibly and return redacted text + span mapping."""
        mentions = self.detect(text, include_char_offsets=True)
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Polaris-Mist Semantic Redaction CLI")
    ap.add_argument(
        "--model",
        default="RightWayAI/Polaris-Mist",
        help="Hugging Face model ID or local checkpoint directory",
    )
    ap.add_argument("--device", default=None, help="Device override (cuda or cpu)")
    ap.add_argument("--text", default=None, help="Input text to detect/redact")
    ap.add_argument("--input-file", default=None, help="Optional UTF-8 text file to process")
    ap.add_argument("--redact", action="store_true", help="Include reversibly redacted text")
    args = ap.parse_args()

    if not args.text and not args.input_file:
        ap.error("Provide --text or --input-file")
    text = args.text if args.text is not None else Path(args.input_file).read_text(encoding="utf-8")

    t_load = time.perf_counter()
    pipe = PolarisMistPipeline.from_pretrained(args.model, device=args.device)
    load_s = time.perf_counter() - t_load

    t0 = time.perf_counter()
    res = pipe.redact(text) if args.redact else {"mentions": pipe.detect(text)}
    dt_ms = (time.perf_counter() - t0) * 1000.0

    print(
        json.dumps(
            {
                "load_s": round(load_s, 2),
                "latency_ms": round(dt_ms, 1),
                **res,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
