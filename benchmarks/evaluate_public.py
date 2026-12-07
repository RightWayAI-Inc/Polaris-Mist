"""Reproduce Polaris-Mist evaluation on official third-party public PII test splits.

Evaluates `RightWayAI/Polaris-Mist` (or a local checkpoint directory) across the three
150-document official test splits reported in arXiv:2612.00074 Table 2:
  1. `nvidia/Nemotron-PII` (`test` split, 150 diverse documents)
  2. `gretelai/gretel-pii-masking-en-v1` (`test` split, 150 English business documents)
  3. `piimb/pii-masking-benchmark` (`full_text/test`, 150 multilingual documents)

Scoring follows the exact untyped Common-PII merged span protocol (greedy 1-to-1 matching
at IoU >= 0.50 plus character-level recall/precision/F1).
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from polaris_mist import PolarisMistPipeline

COMMON_D12_KINDS = {
    "name",
    "phone",
    "email",
    "address",
    "id",
    "account",
    "organization",
    "credential",
}

NEMOTRON_KEEP_LABELS = {
    "first_name", "last_name", "name", "full_name",
    "phone_number", "fax_number",
    "email",
    "street_address", "address",
    "ssn", "tax_id", "national_id", "passport_number", "driver_license", "license_plate",
    "medical_record_number", "employee_id", "customer_id", "certificate_license_number",
    "account_number", "bank_routing_number", "credit_debit_card", "iban", "swift_bic", "cvv", "pin",
    "company_name", "organization",
    "api_key", "password", "user_name", "username",
}

GRETEL_KEEP_LABELS = {
    "name", "first_name", "last_name",
    "phone_number", "email", "street_address", "address",
    "ssn", "national_id", "passport_number", "driver_license", "tax_id", "medical_record_number",
    "customer_id", "employee_id", "account_number", "credit_debit_card", "iban", "swift_bic",
    "bank_routing_number", "company_name", "organization", "api_key", "password", "user_name",
}

PIIMB_KEEP_LABELS = {
    "GIVENNAME", "SURNAME", "FIRSTNAME", "LASTNAME", "FULLNAME", "NAME", "PERSON",
    "TELEPHONENUM", "PHONENUMBER", "PHONE", "EMAIL",
    "STREET", "BUILDINGNUM", "ADDRESS", "STREETADDRESS",
    "IDCARDNUM", "SSN", "SOCIALNUM", "DRIVERLICENSENUM", "PASSPORTNUM", "TAXNUM", "NATIONALID",
    "ACCOUNTNUM", "CREDITCARDNUMBER", "IBAN", "BIC", "BANKACCOUNT",
    "COMPANYNAME", "ORGANIZATION", "ORG", "PASSWORD", "USERNAME", "APIKEY",
}


def merge_adjacent_spans(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or whitespace-adjacent spans (e.g. first_name + ' ' + last_name)."""
    clean: list[tuple[int, int]] = []
    for st, en in sorted(spans):
        st = max(0, min(len(text), int(st)))
        en = max(0, min(len(text), int(en)))
        if en <= st:
            continue
        seg = text[st:en]
        s_strip = seg.strip()
        if not s_strip:
            continue
        lead = len(seg) - len(seg.lstrip())
        st2 = st + lead
        en2 = st2 + len(s_strip)
        if clean and st2 <= clean[-1][1] + 1 and text[clean[-1][1] : st2].strip() == "":
            clean[-1] = (clean[-1][0], max(clean[-1][1], en2))
        else:
            clean.append((st2, en2))
    return clean


def span_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def score_char_spans(
    docs: list[dict[str, Any]],
    pred_spans_list: list[list[tuple[int, int]]],
    latencies_s: list[float],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Compute span-level F1 (IoU >= 0.50 greedy matching) and character-level coverage."""
    tp = fp = fn = 0
    neg_cases = neg_fp = 0
    char_tp = char_gold = char_pred = 0

    for doc, raw_preds in zip(docs, pred_spans_list):
        txt = doc["text"]
        gold = merge_adjacent_spans(txt, doc["gold_spans"])
        preds = merge_adjacent_spans(txt, raw_preds)

        if not gold:
            neg_cases += 1
            if preds:
                neg_fp += 1

        used_p = set()
        matched_g = 0
        for g in gold:
            best_j, best_iou = -1, 0.0
            for j, p in enumerate(preds):
                if j in used_p:
                    continue
                iou = span_iou(g, p)
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j != -1:
                used_p.add(best_j)
                matched_g += 1
        tp += matched_g
        fn += len(gold) - matched_g
        fp += len(preds) - len(used_p)

        g_mask = bytearray(len(txt))
        p_mask = bytearray(len(txt))
        for st, en in gold:
            for i in range(st, en):
                g_mask[i] = 1
        for st, en in preds:
            for i in range(st, en):
                p_mask[i] = 1
        for i in range(len(txt)):
            if g_mask[i]:
                char_gold += 1
                if p_mask[i]:
                    char_tp += 1
            if p_mask[i]:
                char_pred += 1

    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    c_rec = char_tp / char_gold if char_gold else 1.0
    c_prec = char_tp / char_pred if char_pred else 1.0
    c_f1 = 2 * c_prec * c_rec / (c_prec + c_rec) if (c_prec + c_rec) else 0.0

    return {
        "n_docs": len(docs),
        "gold_spans": tp + fn,
        "pred_spans": tp + fp,
        "span_precision": round(prec, 4),
        "span_recall": round(rec, 4),
        "span_f1": round(f1, 4),
        "privacy_leak_rate": round(1.0 - rec, 4),
        "char_recall": round(c_rec, 4),
        "char_precision": round(c_prec, 4),
        "char_f1": round(c_f1, 4),
        "neg_cases": neg_cases,
        "neg_fp": neg_fp,
        "avg_latency_ms": round((sum(latencies_s) / max(1, len(latencies_s))) * 1000, 1),
    }


def load_public_splits(max_docs: int = 500) -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    benches: dict[str, list[dict[str, Any]]] = {}

    ds_nem = load_dataset("nvidia/Nemotron-PII", split="test", streaming=True)
    nem_docs = []
    for idx, row in enumerate(ds_nem):
        if len(nem_docs) >= max_docs:
            break
        txt = row.get("text") or ""
        if len(txt) < 80 or len(txt) > 2200:
            continue
        raw_sp = row.get("spans")
        if isinstance(raw_sp, str):
            raw_sp = ast.literal_eval(raw_sp)
        gspans = [
            (int(sp["start"]), int(sp["end"]))
            for sp in (raw_sp or [])
            if str(sp.get("label", "")).lower().strip() in NEMOTRON_KEEP_LABELS
        ]
        if gspans:
            nem_docs.append({"id": f"nem_test_{idx}", "text": txt, "gold_spans": gspans})
    benches[f"nemotron_pii_test_{max_docs}"] = nem_docs

    ds_gret = load_dataset("gretelai/gretel-pii-masking-en-v1", split="test", streaming=True)
    gret_docs = []
    for idx, row in enumerate(ds_gret):
        if len(gret_docs) >= max_docs:
            break
        txt = row.get("text") or ""
        if len(txt) < 80 or len(txt) > 2200:
            continue
        ents = row.get("entities")
        if isinstance(ents, str):
            ents = ast.literal_eval(ents)
        gspans = []
        for e in ents or []:
            types = [str(t).lower() for t in (e.get("types") or [])]
            if not any(t in GRETEL_KEEP_LABELS for t in types):
                continue
            val = str(e.get("entity", "")).strip()
            if len(val) < 2:
                continue
            pos = 0
            while True:
                p = txt.find(val, pos)
                if p == -1:
                    break
                gspans.append((p, p + len(val)))
                pos = p + len(val)
        if gspans:
            gret_docs.append({"id": f"gretel_test_{idx}", "text": txt, "gold_spans": gspans})
    benches[f"gretel_pii_en_test_{max_docs}"] = gret_docs

    ds_piimb = load_dataset("piimb/pii-masking-benchmark", "full_text", split="test", streaming=True)
    piimb_docs = []
    lang_counts: Counter[str] = Counter()
    max_per_lang = max(35, (max_docs // 5) + 15)
    for idx, row in enumerate(ds_piimb):
        if len(piimb_docs) >= max_docs:
            break
        lang = str(row.get("language", "en")).lower()
        if lang_counts[lang] >= max_per_lang:
            continue
        txt = row.get("text") or ""
        if len(txt) < 80 or len(txt) > 2200:
            continue
        ents = row.get("entities")
        if isinstance(ents, str):
            ents = ast.literal_eval(ents)
        gspans = [
            (int(e["start"]), int(e["end"]))
            for e in (ents or [])
            if str(e.get("label", "")).upper().strip() in PIIMB_KEEP_LABELS
        ]
        if gspans:
            lang_counts[lang] += 1
            piimb_docs.append({"id": f"piimb_{lang}_{idx}", "text": txt, "gold_spans": gspans})
    benches[f"piimb_multilingual_test_{max_docs}"] = piimb_docs

    return benches


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Polaris-Mist on public PII benchmarks")
    ap.add_argument("--model", default="RightWayAI/Polaris-Mist", help="HF repo ID or local path")
    ap.add_argument("--device", default=None, help="Device override (cuda or cpu)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-docs", type=int, default=500, help="Documents per public split (default: 500)")
    ap.add_argument("--output", default=None, help="Optional JSON file path to save results")
    args = ap.parse_args()

    pipe = PolarisMistPipeline.from_pretrained(args.model, device=args.device)
    benches = load_public_splits(max_docs=args.max_docs)

    summary: dict[str, Any] = {"model": args.model, "benchmarks": {}}
    for bname, docs in benches.items():
        texts = [d["text"] for d in docs]
        t0 = time.perf_counter()
        batch_mentions = pipe.detect_batch(texts, batch_size=args.batch_size)
        avg_dt = (time.perf_counter() - t0) / max(1, len(texts))

        preds = [
            [
                (m["start"], m["end"])
                for m in ms
                if m.get("start", -1) >= 0 and m["kind"] in COMMON_D12_KINDS
            ]
            for ms in batch_mentions
        ]
        metrics = score_char_spans(docs, preds, [avg_dt] * len(docs))
        summary["benchmarks"][bname] = metrics
        print(
            f"[{bname:28s}] F1={metrics['span_f1']:.4f} "
            f"(P={metrics['span_precision']:.4f}, R={metrics['span_recall']:.4f}) | "
            f"CharRecall={metrics['char_recall']:.4f} | Lat={metrics['avg_latency_ms']:.1f}ms"
        )

    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
