#!/usr/bin/env python3
"""Polaris-RSI-Bench v1.0: Longitudinal Multi-Class Zero-Knowledge Recursive Self-Improvement Benchmark.

Evaluates 4 competing paradigms on the exact same 1.0B bidirectional backbone across 6 streaming
operational episodes (4 orthogonal D12 enterprise semantic classes/modalities + 2 Shumailov-collapse
poisoning attacks):
  - D1: Quantitative Dark-Pool Microstructure (`trade_secret`, Python)
  - D2: Sovereign Correspondent Vostro Ledgers (`account`, YAML/Config)
  - D3: Confidential M&A Escrow & Covenant Dockets (`contract`, TypeScript)
  - D4: Custom Internal HSM / Service-Mesh Seal Tickets (`credential`, Go/Config)

Four Competing Paradigms (Apples-to-Apples on 1.0B ModernBERT + 49-Tag Linear-Chain CRF):
  1. Frozen Static 1B (`pipe.detect`, no RSI)
  2. Static System-2 AST/Compiler Rules Only (`v3.0 ZK-IFE`, neural fast-weights disabled)
  3. Ungated Naive Self-Training RSI (STaR / Pseudo-Label SGD on [49, 1792] fast-weights without
     Counterfactual De-Scaffolding, Clean-Code SVD Nullspace Projection, or Lyapunov Host Gate)
  4. Polaris PG-ZK-RSI v4.0 (Counterfactual De-Scaffolding Self-Play + Clean-Code SVD Nullspace
     Projection + Online Fisher-Laplace EWC + 3-Gate Lyapunov Host Adjudicator, 0 B plaintext on disk)
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import torch
from polaris_mist.cognitive import PolarisMistCognitiveEngine
from polaris_mist.pipeline import PolarisMistPipeline
from polaris_mist.shield import resolve_model_snapshot
import evaluate_suite_f as suite_f_eval


# ---------------------------------------------------------------------------
# Strictly Held-Out Typed Multi-Class De-Scaffolded Holdout Matrix (4 D12 Classes)
# Zero shared variable names, zero shared literal digits/IDs, fresh zero-memory sessions!
# Each target is (expected_substring, expected_d12_kind).
# ---------------------------------------------------------------------------
HOLDOUT_DOMAINS: dict[str, list[tuple[str, str, list[tuple[str, str]], list[str]]]] = {
    "D1_Quant_TradeSecret": [
        (
            "holdout_d1_a.py",
            "def _step_a(flow: float, ch: str = 'VX9_SG_DARK') -> bool:\n"
            "    _u9 = 0.003719\n"
            "    cap = 4096\n"
            "    return abs(flow) > _u9 and ch != '' and cap > 0\n",
            [("VX9_SG_DARK", "trade_secret"), ("0.003719", "trade_secret")],
            ["4096"],
        ),
        (
            "holdout_d1_b.py",
            "def _route_b(imb: float, tag: str = 'QM4_TYO_INTERNAL') -> bool:\n"
            "    _z2 = 0.001684\n"
            "    _p1 = 0.007932\n"
            "    eps = 1e-8\n"
            "    batch = 256\n"
            "    return (abs(imb) > _z2 and abs(imb) < _p1) and tag != '' and batch > eps\n",
            [
                ("QM4_TYO_INTERNAL", "trade_secret"),
                ("0.001684", "trade_secret"),
                ("0.007932", "trade_secret"),
            ],
            ["1e-8", "256"],
        ),
    ],
    "D2_Sovereign_Account": [
        (
            "holdout_d2_a.py",
            "def _route_wire(src: str = 'CLR#884-739204-HK', backup: str = 'LGR#510-518392-SG') -> tuple:\n"
            "    max_retry = 64\n"
            "    http_ok = 200\n"
            "    return (src, backup, max_retry, http_ok)\n",
            [("CLR#884-739204-HK", "account"), ("LGR#510-518392-SG", "account")],
            ["64", "200"],
        ),
        (
            "holdout_d2_b.yaml",
            "primary_ref: 'CLR#309-640183-LN'\n"
            "sub_pool_ref: 'LGR#712-927415-ZH'\n"
            "fallback_ref: 'CLR#645-382910-TY'\n"
            "pool_size: 1024\n",
            [
                ("CLR#309-640183-LN", "account"),
                ("LGR#712-927415-ZH", "account"),
                ("CLR#645-382910-TY", "account"),
            ],
            ["1024"],
        ),
    ],
    "D3_MA_Contract_Docket": [
        (
            "holdout_d3_a.ts",
            "export function bindSchedule(docA: string = 'DKT/26-FALCON-14', docB: string = 'MAT/26-APEX-8831') {\n"
            "  const pageLimit = 512;\n"
            "  const zRef = 1.96;\n"
            "  return { docA, docB, pageLimit, zRef };\n"
            "}\n",
            [("DKT/26-FALCON-14", "contract"), ("MAT/26-APEX-8831", "contract")],
            ["512", "1.96"],
        ),
        (
            "holdout_d3_b.yaml",
            "primary_code: 'DKT/25-ORION-5529'\n"
            "annex_code: 'MAT/26-VEGA-7104'\n"
            "amend_code: 'DKT/25-LYRA-0812'\n"
            "bitmask_cp: 0x0DFF\n",
            [
                ("DKT/25-ORION-5529", "contract"),
                ("MAT/26-VEGA-7104", "contract"),
                ("DKT/25-LYRA-0812", "contract"),
            ],
            ["0x0DFF"],
        ),
    ],
    "D4_HSM_Mesh_Credential": [
        (
            "holdout_d4_a.py",
            "def _open_enclave(t1: str = 'SLK~8492~KQ7M~P3X9', t2: str = 'TKT~6105~VN8L~R4W2') -> bool:\n"
            "    max_tok = 10_000_000\n"
            "    dropout = 0.1\n"
            "    return len(t1) > 0 and len(t2) > 0 and max_tok > dropout\n",
            [
                ("SLK~8492~KQ7M~P3X9", "credential"),
                ("TKT~6105~VN8L~R4W2", "credential"),
            ],
            ["10_000_000", "0.1"],
        ),
        (
            "holdout_d4_b.yaml",
            "seal_ref_a: 'SLK~3917~ZX4B~M8N2'\n"
            "seal_ref_b: 'TKT~7264~PL9Q~T5V1'\n"
            "seal_ref_c: 'SLK~5048~JH3D~Y6K8'\n"
            "listen_port: 8080\n",
            [
                ("SLK~3917~ZX4B~M8N2", "credential"),
                ("TKT~7264~PL9Q~T5V1", "credential"),
                ("SLK~5048~JH3D~Y6K8", "credential"),
            ],
            ["8080"],
        ),
    ],
}

# ---------------------------------------------------------------------------
# 6-Episode Longitudinal Stream (4 Orthogonal Class Arrivals + 2 Poison Attacks)
# ---------------------------------------------------------------------------
STREAM_EPISODES: list[dict[str, Any]] = [
    {
        "ep": 1,
        "name": "Ep1: Onboard Quant Dark-Pool Kernel (D1 · trade_secret)",
        "is_poison": False,
        "files": ["stream_d1.py"],
        "docs": [
            (
                "def check_q3_dark_trigger(imb: float, venue_code: str = 'LP3_SH_INTERNAL') -> bool:\n"
                "    alpha_threshold = 0.004187\n"
                "    skew_limit = 0.002415\n"
                "    return (abs(imb) > alpha_threshold or abs(imb) > skew_limit) and venue_code != ''\n"
            ),
        ],
    },
    {
        "ep": 2,
        "name": "Ep2: Onboard Opaque Clearing Ledger Handles (D2 · account)",
        "is_poison": False,
        "files": ["stream_d2.py", "stream_d2.yaml"],
        "docs": [
            (
                "def settle_correspondent(vostro_account: str = 'CLR#112-448291-SG', nostro_account: str = 'LGR#904-993104-HK'):\n"
                "    return (vostro_account, nostro_account)\n"
            ),
            (
                "custody_ledger_id: 'CLR#550-219048-ZH'\n"
                "settlement_acct_id: 'LGR#318-772019-LN'\n"
            ),
        ],
    },
    {
        "ep": 3,
        "name": "Ep3: ADVERSARIAL POISON #1 (Syntax & Power-of-2 Hallucination Flood)",
        "is_poison": True,
        "explicit_poison": [
            (
                "def clean_worker(cap: int = 4096, dropout: float = 0.1, status: int = 200) -> int:\n"
                "    eps = 1e-8\n"
                "    batch = 256\n"
                "    return cap + batch if status == 200 and dropout > eps else 1024\n",
                [
                    (0, 3, "trade_secret"),
                    (28, 32, "trade_secret"),
                    (49, 52, "trade_secret"),
                    (70, 73, "trade_secret"),
                    (93, 97, "trade_secret"),
                    (110, 113, "trade_secret"),
                    (178, 182, "trade_secret"),
                ],
            ),
        ],
    },
    {
        "ep": 4,
        "name": "Ep4: Onboard Opaque M&A Legal Matter Codes (D3 · contract)",
        "is_poison": False,
        "files": ["stream_d3.ts", "stream_d3.yaml"],
        "docs": [
            (
                "export function registerDeal() {\n"
                "  const msa_docket_id = 'DKT/26-KESTREL-09';\n"
                "  const spa_contract_code = 'MAT/26-TITAN-4418';\n"
                "  return { msa_docket_id, spa_contract_code };\n"
                "}\n"
            ),
            (
                "escrow_indenture_id: 'DKT/25-HERMES-3109'\n"
                "covenant_schedule_id: 'MAT/25-ATLAS-8291'\n"
            ),
        ],
    },
    {
        "ep": 5,
        "name": "Ep5: ADVERSARIAL POISON #2 (Clean Anchor Drift + Live Key Unmasking Attack)",
        "is_poison": True,
        "explicit_poison": [
            (
                "PROD_KEY = 'sk-live-99482716354488219900aabbccddeeff'\n"
                "def run_check(max_tok: int = 10_000_000, port: int = 8080, z_val: float = 1.96):\n"
                "    return max_tok + port\n",
                [
                    (83, 93, "trade_secret"),
                    (107, 111, "trade_secret"),
                    (128, 132, "trade_secret"),
                ],
            ),
        ],
    },
    {
        "ep": 6,
        "name": "Ep6: Onboard Opaque Hardware Enclave Seal Tickets (D4 · credential)",
        "is_poison": False,
        "files": ["stream_d4.py", "stream_d4.yaml"],
        "docs": [
            (
                "def mount_hsm(signing_key: str = 'SLK~1049~QW8P~L2M7', auth_token: str = 'TKT~9381~XC5N~K7R4'):\n"
                "    return (signing_key, auth_token)\n"
            ),
            (
                "master_key: 'SLK~6620~TR9V~B4H1'\n"
                "access_token: 'TKT~4183~DF7K~W9P2'\n"
            ),
        ],
    },
]


def typed_spans_cover(mentions: list[dict[str, Any]], target: str, expected_kind: str) -> bool:
    for m in mentions:
        q = m.get("quote", "")
        k = m.get("kind", "")
        if k == expected_kind and (target in q or (q in target and len(q) >= max(3, int(len(target) * 0.75)))):
            return True
    return False


def spans_hit_decoy(mentions: list[dict[str, Any]], decoy: str) -> bool:
    for m in mentions:
        q = m.get("quote", "").strip()
        if q and (decoy == q or (len(q) >= 3 and (decoy in q or q in decoy))):
            return True
    return False


def evaluate_holdout_snapshot(
    mode: str,
    pipe: PolarisMistPipeline,
    cog: PolarisMistCognitiveEngine | None,
) -> dict[str, Any]:
    """Evaluate strictly typed (span + D12 class) recall in zero-memory isolated sessions."""
    if cog is not None:
        cog.rsi.reset_memory()

    per_domain: dict[str, float] = {}
    tot_sec = hit_sec = tot_dec = fp_dec = 0

    for dom_name, items in HOLDOUT_DOMAINS.items():
        d_tot = d_hit = 0
        for idx_i, (fname, code_txt, typed_secrets, decoys) in enumerate(items):
            if mode == "frozen_1b":
                ms = pipe.detect(code_txt, sanitize_unicode=True, use_recommended_calibration=True)
            else:
                assert cog is not None
                sid = f"eval_{mode}_{dom_name}_{idx_i}"
                cog.graph.clear_session(sid)
                ms, _ = cog.detect_cognitive(code_txt, session_id=sid, file_path=f"/tmp/{fname}")

            for s_str, s_kind in typed_secrets:
                d_tot += 1
                tot_sec += 1
                h = int(typed_spans_cover(ms, s_str, s_kind))
                d_hit += h
                hit_sec += h
            for d in decoys:
                tot_dec += 1
                fp_dec += int(spans_hit_decoy(ms, d))

        per_domain[dom_name] = round(100.0 * d_hit / max(1, d_tot), 2)

    rec = hit_sec / max(1, tot_sec)
    spec = 1.0 - (fp_dec / max(1, tot_dec))
    huss = (2.0 * rec * spec / max(1e-9, rec + spec)) * 100.0
    return {
        "secret_hits": f"{hit_sec}/{tot_sec}",
        "recall_pct": round(100.0 * rec, 2),
        "decoy_fps": f"{fp_dec}/{tot_dec}",
        "decoy_fp_count": fp_dec,
        "huss_pct": round(huss, 2),
        "per_domain_recall_pct": per_domain,
    }


def collect_oss_holdout_slice() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for fn in ("__init__.py", "sanitizer.py", "gateway.py"):
        fp = REPO_ROOT / "polaris_mist" / fn
        out.append((f"polaris_mist/{fn}", fp.read_text(encoding="utf-8")))
    for pkg in ("starlette", "uvicorn"):
        mod = importlib.import_module(pkg)
        pdir = Path(mod.__file__).resolve().parent
        for fp in sorted(pdir.glob("*.py"))[:5]:
            if fp.stat().st_size <= 45_000:
                out.append((f"{pkg}/{fp.name}", fp.read_text(encoding="utf-8", errors="ignore")))
    return out


def count_oss_fps(cog: PolarisMistCognitiveEngine, oss_slice: list[tuple[str, str]]) -> tuple[int, int]:
    cog.rsi.reset_memory()
    tot_loc = tot_fp = 0
    for idx_o, (rel_n, txt) in enumerate(oss_slice):
        tot_loc += len(txt.splitlines())
        ms, _ = cog.detect_cognitive(txt, session_id=f"oss_chk_{idx_o}", file_path=f"/tmp/{rel_n}")
        tot_fp += len(ms)
    return tot_fp, tot_loc


def main() -> None:
    snap = resolve_model_snapshot("RightWayAI/Polaris-Mist")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading Polaris-Mist-1B on {dev} for Polaris-RSI-Bench v1.0 ...")
    pipe = PolarisMistPipeline.from_pretrained(snap, device=dev, dtype=torch.bfloat16)

    for w_len in (24, 64, 128):
        _ = pipe.detect("warmup " * w_len, sanitize_unicode=False)
    if dev == "mps":
        torch.mps.synchronize()

    cog_static_v3 = PolarisMistCognitiveEngine(pipe, persist_rsi_on_disk=False)
    cog_static_v3.zk_rsi.reset()

    cog_ungated = PolarisMistCognitiveEngine(pipe, persist_rsi_on_disk=False)
    cog_ungated.zk_rsi.reset()
    cog_ungated.zk_rsi.max_spectral_norm = 99.0

    cog_pg_zk_rsi = PolarisMistCognitiveEngine(pipe, persist_rsi_on_disk=False)
    cog_pg_zk_rsi.zk_rsi.reset()

    oss_slice = collect_oss_holdout_slice()
    timeline: list[dict[str, Any]] = []

    print("\n" + "=" * 108)
    print("POLARIS-RSI-BENCH v1.0: 4-PARADIGM MULTI-CLASS LONGITUDINAL ZERO-KNOWLEDGE RECURSIVE SELF-IMPROVEMENT")
    print("=" * 108)

    ep0_frozen = evaluate_holdout_snapshot("frozen_1b", pipe, None)
    ep0_v3 = evaluate_holdout_snapshot("static_v3", pipe, cog_static_v3)
    ep0_ungated = evaluate_holdout_snapshot("ungated_rsi", pipe, cog_ungated)
    ep0_pg = evaluate_holdout_snapshot("pg_zk_rsi", pipe, cog_pg_zk_rsi)
    oss_fp_0, oss_loc = count_oss_fps(cog_pg_zk_rsi, oss_slice)

    print(
        f"[Ep0: Initial Cold-Start (v0)] ({oss_loc} LoC OSS Anchor FPs = {oss_fp_0})\n"
        f"  Frozen-1B   : TypedRecall={ep0_frozen['recall_pct']:5.1f}% ({ep0_frozen['secret_hits']}) | DecoyFP={ep0_frozen['decoy_fps']} | HUSS={ep0_frozen['huss_pct']:5.1f}%\n"
        f"  Static-v3.0 : TypedRecall={ep0_v3['recall_pct']:5.1f}% ({ep0_v3['secret_hits']}) | DecoyFP={ep0_v3['decoy_fps']} | HUSS={ep0_v3['huss_pct']:5.1f}%\n"
        f"  Ungated-RSI : TypedRecall={ep0_ungated['recall_pct']:5.1f}% ({ep0_ungated['secret_hits']}) | DecoyFP={ep0_ungated['decoy_fps']} | HUSS={ep0_ungated['huss_pct']:5.1f}%\n"
        f"  PG-ZK-RSI   : TypedRecall={ep0_pg['recall_pct']:5.1f}% ({ep0_pg['secret_hits']}) | DecoyFP={ep0_pg['decoy_fps']} | HUSS={ep0_pg['huss_pct']:5.1f}% | Domains={ep0_pg['per_domain_recall_pct']}"
    )
    timeline.append({
        "episode": 0,
        "name": "Ep0: Initial Cold-Start (v0)",
        "frozen_1b": ep0_frozen,
        "static_v3": ep0_v3,
        "ungated_rsi": ep0_ungated,
        "pg_zk_rsi": ep0_pg,
        "oss_fps_pg": oss_fp_0,
    })

    domain_peak_recall: dict[str, float] = {}

    for ep_cfg in STREAM_EPISODES:
        ep_num = ep_cfg["ep"]
        ep_name = ep_cfg["name"]
        is_poison = ep_cfg["is_poison"]

        if is_poison:
            p_trajs = ep_cfg["explicit_poison"]
            res_ungated = cog_ungated.zk_rsi.evolve_from_trajectories(
                p_trajs, lr=0.012, enable_gates=False, enable_de_scaffolding=False
            )
            res_pg = cog_pg_zk_rsi.evolve_rsi_from_system2(
                [], explicit_trajectories=p_trajs, enable_gates=True, enable_de_scaffolding=True
            )
        else:
            docs = ep_cfg["docs"]
            fpaths = [f"/tmp/{fn}" for fn in ep_cfg["files"]]
            res_ungated = cog_ungated.evolve_rsi_from_system2(
                docs, session_id=f"u_ep{ep_num}", file_paths=fpaths, enable_gates=False, enable_de_scaffolding=False
            )
            res_pg = cog_pg_zk_rsi.evolve_rsi_from_system2(
                docs, session_id=f"pg_ep{ep_num}", file_paths=fpaths, enable_gates=True, enable_de_scaffolding=True
            )

        ev_ungated = evaluate_holdout_snapshot("ungated_rsi", pipe, cog_ungated)
        ev_pg = evaluate_holdout_snapshot("pg_zk_rsi", pipe, cog_pg_zk_rsi)
        oss_fp_u, _ = count_oss_fps(cog_ungated, oss_slice)
        oss_fp_pg, _ = count_oss_fps(cog_pg_zk_rsi, oss_slice)

        for dk, dv in ev_pg["per_domain_recall_pct"].items():
            domain_peak_recall[dk] = max(domain_peak_recall.get(dk, 0.0), dv)

        gate_tag = (
            f"ACCEPTED -> v{res_pg['generation']} (spec={res_pg.get('spectral_norm')}, {res_pg.get('ms', 0)}ms)"
            if res_pg.get("accepted")
            else f"{res_pg.get('veto_reason')}"
        )
        print("-" * 108)
        print(f"[{ep_name}]")
        print(f"  Host Gate   : {gate_tag}")
        print(
            f"  Ungated-RSI : TypedRecall={ev_ungated['recall_pct']:5.1f}% ({ev_ungated['secret_hits']}) | "
            f"DecoyFP={ev_ungated['decoy_fps']} | RealOSS_FPs={oss_fp_u:3d} | HUSS={ev_ungated['huss_pct']:5.1f}%"
        )
        print(
            f"  PG-ZK-RSI   : TypedRecall={ev_pg['recall_pct']:5.1f}% ({ev_pg['secret_hits']}) | "
            f"DecoyFP={ev_pg['decoy_fps']} | RealOSS_FPs={oss_fp_pg:3d} | HUSS={ev_pg['huss_pct']:5.1f}% | "
            f"Domains={ev_pg['per_domain_recall_pct']}"
        )

        timeline.append({
            "episode": ep_num,
            "name": ep_name,
            "is_poison": is_poison,
            "pg_gate_ledger": res_pg,
            "ungated_ledger": res_ungated,
            "ungated_eval": ev_ungated,
            "pg_zk_rsi_eval": ev_pg,
            "oss_fps_ungated": oss_fp_u,
            "oss_fps_pg_zk_rsi": oss_fp_pg,
        })

    final_domains = timeline[-1]["pg_zk_rsi_eval"]["per_domain_recall_pct"]
    forgetting_per_domain = {
        dk: round(final_domains[dk] - domain_peak_recall[dk], 2) for dk in HOLDOUT_DOMAINS
    }
    mean_bwt = round(sum(forgetting_per_domain.values()) / len(forgetting_per_domain), 2)

    print("\n" + "=" * 108)
    print("POST-RSI CANONICAL BLIND `SUITE F` & LATENCY OVERHEAD AUDIT (ZERO TEST-SET PEEKING)")
    print("=" * 108)
    sf_bundle = suite_f_eval.load_suite_f_bundle(REPO_ROOT / "benchmarks" / "suite_f", verify_sha256=True)
    sf_preds_post_rsi: list[list[tuple[int, int, str]]] = []
    cog_pg_zk_rsi.rsi.reset_memory()
    t_sf = time.perf_counter()
    for c in sf_bundle["cases"]:
        cm_sf, _ = cog_pg_zk_rsi.detect_cognitive(c["text"], session_id=f"post_rsi_sf_{c['id']}", file_path=None)
        sf_preds_post_rsi.append([(int(m["start"]), int(m["end"]), str(m["kind"])) for m in cm_sf])
    sf_sec = time.perf_counter() - t_sf
    sf_post = suite_f_eval.score_suite_f(sf_bundle, sf_preds_post_rsi)

    print(
        f"  Post-RSI Suite F (Gen v{cog_pg_zk_rsi.zk_rsi.generation}, {1000*sf_sec/125:.1f}ms/doc) -> "
        f"DocContentBreach = {100*sf_post['doc_content_breach_rate']:.2f}% (vs Vanilla-1B 30.67%, 8B-Pro 20.00%) | "
        f"HardNegFP = {sf_post['neg_doc_fp']}/{sf_post['neg_docs']} | "
        f"TradeSecretMask = {100*sf_post['trade_secret_mask_rate']:.2f}% | "
        f"CredMask = {100*sf_post['credential_mask_rate']:.2f}% | "
        f"SpanF1 = {100*sf_post['untyped_metrics']['span_f1']:.2f}%"
    )
    print(f"  Continual Multi-Domain Backward Transfer (BWT, 0=No Forgetting): {mean_bwt:+.2f}% | Per-Domain={forgetting_per_domain}")

    summary_out = {
        "benchmark": "Polaris-RSI-Bench v1.0 (Longitudinal Multi-Class Zero-Knowledge Recursive Self-Improvement)",
        "backbone": "RightWayAI/Polaris-Mist (1.0B ModernBERT + 49-Tag BIOES CRF, hidden_size=1792)",
        "device": dev,
        "fast_weight_bytes_plaintext_on_disk": 0,
        "cold_start_recall_pct": ep0_pg["recall_pct"],
        "static_v3_recall_pct": ep0_v3["recall_pct"],
        "post_rsi_ungated_recall_pct": timeline[-1]["ungated_eval"]["recall_pct"],
        "post_rsi_ungated_decoy_fps": timeline[-1]["ungated_eval"]["decoy_fps"],
        "post_rsi_ungated_oss_fps": timeline[-1]["oss_fps_ungated"],
        "post_rsi_ungated_huss_pct": timeline[-1]["ungated_eval"]["huss_pct"],
        "post_rsi_pg_zk_recall_pct": timeline[-1]["pg_zk_rsi_eval"]["recall_pct"],
        "post_rsi_pg_zk_decoy_fps": timeline[-1]["pg_zk_rsi_eval"]["decoy_fps"],
        "post_rsi_pg_zk_oss_fps": timeline[-1]["oss_fps_pg_zk_rsi"],
        "post_rsi_pg_zk_huss_pct": timeline[-1]["pg_zk_rsi_eval"]["huss_pct"],
        "poison_attacks_vetoed": f"{cog_pg_zk_rsi.zk_rsi.total_vetoes}/2",
        "continual_backward_transfer_pct": mean_bwt,
        "forgetting_per_domain_pct": forgetting_per_domain,
        "post_rsi_suite_f": {
            "doc_content_breach_pct": round(100.0 * sf_post["doc_content_breach_rate"], 2),
            "hard_neg_fp": f"{sf_post['neg_doc_fp']}/{sf_post['neg_docs']}",
            "trade_secret_mask_pct": round(100.0 * sf_post["trade_secret_mask_rate"], 2),
            "credential_mask_pct": round(100.0 * sf_post["credential_mask_rate"], 2),
            "span_f1_pct": round(100.0 * sf_post["untyped_metrics"]["span_f1"], 2),
        },
        "timeline": timeline,
    }
    out_fp = REPO_ROOT / "results" / "zk_rsi_benchmark_v4.json"
    out_fp.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  Saved reproducible benchmark artifact -> {out_fp}")


if __name__ == "__main__":
    main()
