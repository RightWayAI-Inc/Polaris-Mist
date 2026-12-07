---
license: apache-2.0
task_categories:
  - token-classification
  - text-classification
language:
  - en
  - zh
tags:
  - privacy
  - data-loss-prevention
  - redaction
  - trade-secrets
  - pii
  - llm-security
pretty_name: Polaris-Mist Blind Enterprise Suite F & Reversible Gateway Benchmark
size_categories:
  - n<1K
---

# Polaris-Mist Blind Enterprise `Suite F` & Reversible Gateway Benchmark

Official clean-room post-freeze evaluation benchmark accompanying **Polaris-Mist** (`arXiv:2612.00074`).

Unlike synthetic atomic PII datasets, **`Suite F`** evaluates **enterprise outbound LLM data-loss-prevention (DLP) gateways** across clause-level commercial `trade_secret` disclosures, nameless re-identifying `quasi_identifier` descriptions, live multi-provider `credential` strings, Unicode homoglyph / zero-width evasion, and benign technical hard negatives.

## Contents & Cryptographic SHA-256 Digests

All files in this directory are 100% clean-room synthetic enterprise documents (containing zero proprietary or real personal records) locked prior to blind model evaluation. To prevent synthetic test credential prefixes (e.g., mock `sk_live_` / `SG.` strings used to benchmark regex secret scanners) from triggering GitHub Push Protection or downstream CI secret scanners, the 5 canonical JSON files are archived in `suite_f_canonical_bundle.tar.gz` in Git (loaded transparently in memory by `evaluate_suite_f.py`) and hosted uncompressed on Hugging Face Datasets at [`RightWayAI/Polaris-Mist-Suite-F`](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F):

| File | Description | SHA-256 Digest |
| :--- | :--- | :--- |
| `eval_suite_f_blind.json` | **100 Enterprise Documents (Pass-1 Core Annotations)**: 75 multi-clause sensitive documents (SEC/M&A contracts, incident postmortems, clinical/HR notes, deal memos) + 25 public DevOps/RFC hard negatives rich in benign `git` SHAs, `sha256:` digests, and semvers. | `5d34e71343a14b3b26f25ff1f07045cd68962cc7449afd8d6a621aeede4a0862` |
| `eval_suite_f_blind_annotator2.json` | **100 Enterprise Documents (Pass-2 Maximal Clause Envelope)**: Independent maximal-boundary second pass achieving character-level Cohen's $\kappa = 0.992$ (`0.9915`). | `cf3dc0f1cea64267786fef85ac381638823842c92863254c470252ee51aea440` |
| `blind_suite_f_50_tasks.json` | **50 Reversible Gateway QA Tasks (`SF-50`)** over `Suite F` testing cloud reasoning accuracy (`LF%`), zero-document-leak accuracy (`ZeroDoc`), and exact outbound character exposure (`Exp%`). | Canonical Task-Set SHA-256: `c159947b5957cc0316153183f16c1911e212ecfeb8d0dd6cc2233da89216ca24` |
| `homoglyph_multiturn_20_tasks.json` | **20 Homoglyph & Stateless Multi-Replica Coreference Tasks (`HM-20`)** testing cross-turn entity unification under Unicode confusables and independent gateway replicas. | File SHA-256 in `MANIFEST_SHA256.json` |
| `homoglyph_multiturn_40_tasks.json` | **40 Symmetric 5-Way Homoglyph & Multi-Replica Coreference Tasks (`HM-40`)** (`20%` random-guess baseline). | File SHA-256 in `MANIFEST_SHA256.json` |

## One-Command Reproduction

```bash
pip install "git+https://github.com/RightWayAI-Inc/Polaris-Mist.git"

# 1. Verify SHA-256 digests, Cohen's kappa (0.992), and Pass-1 vs. Pass-2 human envelope (offline, <1s):
python benchmarks/evaluate_suite_f.py --self-test

# 2. Reproduce Polaris-Mist Suite F & Adversarial Evasion results:
python benchmarks/evaluate_suite_f.py --model RightWayAI/Polaris-Mist --run-adversarial
```

## License

Released under the [Apache License 2.0](../../LICENSE).
