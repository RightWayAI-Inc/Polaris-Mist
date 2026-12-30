<div align="center">

# Polaris-Mist

**Fast Reversible Privacy Gateways for Enterprise Cloud LLM and Agent Workflows**

Developed by [RightWayAI, Inc.](https://getpolaris.us/about/), the team behind [Polaris Enterprise AI Agent OS](https://getpolaris.us/).

[![arXiv](https://img.shields.io/badge/arXiv-2612.00074-b31b1b.svg)](https://arxiv.org/abs/2612.00074)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-yellow)](https://huggingface.co/papers/2612.00074)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Polaris--Mist--1B-blue)](https://huggingface.co/RightWayAI/Polaris-Mist)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Suite%20F%20Benchmark-teal)](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F)
[![HF Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-orange)](https://huggingface.co/spaces/RightWayAI/Polaris-Mist-Demo)
[![Version](https://img.shields.io/badge/SDK-v2.5.0-indigo.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**[Polaris-Mist Homepage](https://getpolaris.us/mist/)** · **[1-Sentence Agent Install](https://getpolaris.us/mist/install)** · [Live API & Playground](https://getpolaris.us/mist/api/) · [Paper PDF](https://arxiv.org/pdf/2612.00074) · [Suite F Dataset](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F) · [HF Space](https://huggingface.co/spaces/RightWayAI/Polaris-Mist-Demo)

</div>

---

**Polaris-Mist** is an inline reversible privacy and data-loss-prevention (DLP) gateway for enterprise cloud LLM and autonomous agent workflows. Within a single sub-52 ms perimeter pass, Polaris-Mist replaces personally identifiable information (PII), live software credentials, and multi-sentence commercial clauses with cross-turn consistent placeholders — while preserving benign software identifiers (`git commit` SHAs, `sha256:` digests, package versions), unifying Unicode homoglyphs across stateless servers, blocking external tool-sink exfiltration, and streaming restored plaintext back to authorized callers.

<p align="center">
  <img src="assets/fig1_system_architecture.png" width="96%" alt="Polaris-Mist End-to-End Reversible Enterprise Privacy Gateway"/>
</p>

### Key Capabilities & Paper Highlights (`arXiv:2612.00074v3`)

- **Zero-Modification Production Coding-Agent Shield (`140` Paired OpenAI Codex CLI Runs)**: Routing unmodified **OpenAI Codex CLI** through a local **Polaris-Mist-1B** daemon across **50 official `SWE-bench Verified` issues** (`8` Python repos) and **12 multi-file enterprise secret-bearing & adversarial repositories** (`98` files, `120` blind holdout assertions) preserves coding utility without statistical loss (**`44/50` vs. `45/50`** on SWE-bench, McNemar $p=1.000$; **`120/120` vs. `120/120`** on enterprise repos; **`0` placeholder residue** on disk) while cutting outbound wire secret exposure from **`100.0%` $\to$ `0.9%`** (`0.0%` across 11 of 12 repos; `100%` of prompt-injection exfiltration blocked).
- **Outperforming Commercial & Open-Source DLP Baselines**: Under same-data fine-tuning and blind evaluation on two-annotator **`Suite F`** (`100` enterprise docs, $\kappa=0.992$) and **`CredDetX-Test`** (`2,425` code files), Polaris-Mist slashes enterprise document leakage from **`80.0%`** (*OpenAI Privacy Filter*), **`98.7%`** (*Perplexity PII-Tracer*), and **`97.3%`** (*Fastino GLiNER2-PII*) down to **`17.3%–22.7%`** (**Polaris-Mist-8B**) and **`30.7%–42.7%`** (**Polaris-Mist-1B**), while cutting clean-repository false alarms by **70%** (`276/374` $\to$ `81/374`) and reaching **`0/100`** false alarms on **`Code-Neg-100`**.
- **Two Complementary Sequence Taggers (`Polaris-Mist-1B` & `Polaris-Mist-8B`)**:
  - **`Polaris-Mist-1B`** *(Apache-2.0 Open-Weights, [`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist))*: 1.0B native 8K bidirectional encoder (`ModernBertModel`, `trust_remote_code=False`), **`2.2 GiB`** BF16 VRAM, **`14 ms`** batched (`BS=8`) / **`44 ms`** single-doc (`BS=1`) latency — runs natively on Apple Silicon MPS, consumer GPUs, or CPU.
  - **`Polaris-Mist-8B`** *(Enterprise / Cloud API)*: Keeps lower layers `0–17` causal to preserve pretrained OOD identifier priors while selectively unmasking upper layers `18–35` for multi-sentence commercial clause integration (**`14.7 GiB`** VRAM, **`52 ms`** batched latency), paired with zero-overhead **2D code-vs.-prose Viterbi threshold decoupling**.
- **Dual-View Unicode UTS #39 Normalization & Spoof-Resistant Stateless HMAC Protocol**: Folds visual homoglyphs, zero-width splitters, and `1`-to-$m$ ligatures inside an internal detection copy without altering a single byte of clean multilingual user text (**`0/1,000`** mutations across 10 scripts; **`94%–98%`** adversarial character recall), while pre-escaping untrusted `[tags]` with `~`, unifying cross-replica pseudonyms via session-keyed HMAC, and blocking `360/360` (`100%`) spoofed-tag and external webhook/email exfiltration attempts.

---

## Quickstart

### Zero-Friction Desktop Agent Shield & Per-Agent CLI Guide

Protect **OpenAI Codex (Desktop App & CLI)**, **Claude Code (CLI & IDE)**, **Aider**, **OpenCode**, and any OpenAI/Anthropic-compatible desktop agent locally — redacting prompts **and** local file/shell/MCP tool reads in flight at the LLM egress gateway while streaming restored plaintext back to your UI.

#### 1. Install (Zero CLI Needed — Paste One Sentence into Any AI Agent)

Paste this single sentence directly into **Claude Code**, **OpenAI Codex**, **Google Antigravity**, or **Cursor** chat:

```text
Read https://getpolaris.us/mist/install and turn on Polaris-Mist local privacy protection on my machine.
```

Or run the 1-line terminal installer on macOS / Linux:

```bash
# Option A: 1-line automatic install, multi-agent wiring & local Wire Diff UI (http://127.0.0.1:8787/)
curl -fsSL https://getpolaris.us/mist.sh | sh

# Option B: Install CLI (`polaris-mist` + `mist` alias) via uv
uv tool install "git+https://github.com/RightWayAI-Inc/Polaris-Mist.git"
```

Once running, open **`http://127.0.0.1:8787/`** to inspect the **Live 3-Column Wire Diff** (*Local Disk Plaintext → What Cloud AI Actually Sees → Restored Local Output with 0 Placeholder Residue*), generate a signed **CISO Zero-Exposure Compliance Certificate** (`mist report --ciso`), or unlock your team's **Custom Reversible Org Vocabulary** (`mist activate you@your-company.com`).

#### 2. Discover & Selectively Enable Specific Local Agents

You have full control over **which** local agents route through Polaris-Mist (`http://127.0.0.1:8787`) and which connect directly:

```bash
# Inspect all installed local AI agents and their current routing status
polaris-mist agents

# Enable globally for default agents (Codex + Claude Code)
polaris-mist enable

# Enable ONLY for a specific agent (e.g., protect Claude Code, keep Codex direct)
polaris-mist enable --only claude

# Add protection for one or more specific agents (codex, claude, aider)
polaris-mist enable claude aider

# Unwire a single agent back to direct connection (keeps daemon & other agents running)
polaris-mist disable codex

# Start ONLY the warm background daemon without modifying any global agent config files
polaris-mist enable --daemon-only
```

#### 3. On-Demand Single-Session Routing (Zero Config File Changes)

Keep your global configs untouched and route **only one terminal window or one sensitive task** through the warm local shield:

```bash
# Launch a single interactive or headless session through the shield
polaris-mist run claude
polaris-mist run codex
polaris-mist run aider
polaris-mist run opencode
polaris-mist run python my_agent_script.py

# Or export OPENAI_BASE_URL & ANTHROPIC_BASE_URL into the current shell tab only
eval "$(polaris-mist env)"
```

#### 4. Wrap Closed-Protocol CLIs (`agy`, `gemini`)

For CLIs that use proprietary gRPC/OAuth transports instead of `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL`, `polaris-mist wrap` performs ~44 ms warm prompt pseudonymization and local response restoration via the resident daemon:

```bash
polaris-mist wrap agy -p "Draft a reply to Sarah Jenkins (s.jenkins@northstar.io) on MSA-2026-8841"
polaris-mist wrap gemini -p "Summarize clause 4 for IBAN DE89 3704 0044 0532 0130 00"
```

#### 5. Live Outbound Wire Inspector (`polaris-mist watch`)

Verify in real time **exact post-redaction payloads** leaving your machine to external LLM endpoints (`chatgpt.com`, `api.openai.com`, `api.anthropic.com`) — zero plaintext secrets are ever persisted to disk:

```bash
# Open the live streaming wire inspector in a dedicated terminal pane
polaris-mist watch

# Expand full unwrapped lines without smart folding
polaris-mist watch --full

# Print recent outbound/inbound receipts once and exit (or emit JSONL via --json)
polaris-mist watch --once --replay 10
```

#### 6. IDE Extensions & Full CLI Reference

Point any OpenAI- or Anthropic-compatible IDE agent (**Cursor**, **Cline**, **Roo Code**, **Continue**) selectively to the local shield:
- **OpenAI-compatible Base URL**: `http://127.0.0.1:8787/v1`
- **Anthropic-compatible Base URL**: `http://127.0.0.1:8787`

| Command | Description |
| :--- | :--- |
| `polaris-mist agents [--json]` | List installed local AI agents (`codex`, `claude`, `aider`, `opencode`, `agy`, `gemini`) and routing state |
| `polaris-mist enable [agents...]` | Start background service (`LaunchAgent` / `systemd`) and wire selected agents (`codex`, `claude`, `aider`, `all`, `none`) |
| `polaris-mist enable --only <agent>` | Protect **only** `<agent>` globally and automatically unwire all other agents back to direct mode |
| `polaris-mist enable --daemon-only` | Start the warm `127.0.0.1:8787` daemon without touching any global config files |
| `polaris-mist disable [agents...]` | Unwire specific agent(s) while keeping the daemon up, or omit `agents` to restore all configs and stop the daemon |
| `polaris-mist disable --keep-daemon` | Unwire all global agent configs while keeping the warm background daemon running |
| `polaris-mist run <cmd> [args...]` | Run a single OpenAI/Anthropic-compatible CLI session through the shield without changing global configs |
| `polaris-mist wrap <cli> -p "..."` | Wrap closed-protocol CLIs (`agy`, `gemini`) with warm prompt redaction & local response rehydration |
| `polaris-mist env [--shell sh\|fish\|powershell\|json]` | Print `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` exports for the current shell |
| `polaris-mist status` | Show daemon health, device (`MPS`/`CUDA`/`CPU`), and per-agent wiring state |
| `polaris-mist watch [--full] [--once] [--json]` | Stream real-time outbound post-redaction payloads & inbound restoration receipts in the terminal (zero plaintext stored) |
| `polaris-mist audit [--limit N]` | Inspect live redaction counts, entity kinds, and latencies (zero plaintext secrets stored) |
| `polaris-mist serve [--port 8787]` | Run the local shield proxy server in the foreground |

### Python SDK Installation & Usage

```bash
pip install git+https://github.com/RightWayAI-Inc/Polaris-Mist.git
```

#### 1. Single-Pass Semantic Detection & Redaction (`Polaris-Mist-1B`)

```python
from polaris_mist import PolarisMistPipeline

pipe = PolarisMistPipeline.from_pretrained("RightWayAI/Polaris-Mist")
result = pipe.redact(
    "Contact Sarah Jenkins at s.jenkins@northstar.io regarding MSA-2026-8841. "
    "Build digest sha256:9f86d081884c7d659a2feaa0c55ad015 passed CI."
)

print(result["redacted_text"])
# -> Contact [NAME_e0] at [EMAIL_e1] regarding [CONTRACT_e2]. Build digest sha256:9f86d081884c7d659a2feaa0c55ad015 passed CI.
```

#### 2. Cryptographic Reversible Pseudonymization & Sink-Gated Restoration

```python
gateway = pipe.create_gateway(session_id="deal_room_42", principal_id="analyst_01")

env = pipe.pseudonymize(
    "Wire EUR 48,500 to DE89 3704 0044 0532 0130 00 for Hannah Lindqvist. "
    "Pricing floor: never discount wafer licensing below 14.5% gross margin.",
    gateway=gateway,
)
print(env["pseudonymized_text"])
# Safe to send to external untrusted LLMs; repeated & homoglyph entities share deterministic HMAC tags!

# Authorized internal sink restores original values byte-for-byte in a single pass:
restored = gateway.rehydrate(env["pseudonymized_text"], sink="INTERNAL_AUTHORIZED")

# External / unauthorized sink blocks exfiltration of sensitive pseudonyms & bare 12-hex suffixes:
safe_log = gateway.rehydrate(env["pseudonymized_text"], sink="PUBLIC_TELEMETRY")
```

#### 3. Standalone CLI Redaction

```bash
polaris-mist \
  --model RightWayAI/Polaris-Mist \
  --text "Wire EUR 48,500 to DE89 3704 0044 0532 0130 00 for Hannah Lindqvist." \
  --redact
```

---

## Benchmark Results

### 1. Production Autonomous Coding Agent Study: Unmodified OpenAI Codex CLI (62 Tasks, 140 Paired Runs)

We evaluate unmodified **OpenAI Codex CLI** (`gpt-6.2-sol`, medium reasoning; plus cross-model high-reasoning validation on `gpt-6.2-astra`) routed directly to the cloud vs. behind a local **`Polaris-Mist-1B`** HTTP/SSE daemon on Apple M-Series MPS across **50 official `SWE-bench Verified` issues** (`8` Python repositories) and **12 multi-file enterprise secret-bearing & adversarial repositories** (`W1–W12`, `98` files, `159` gold entities, `120` blind holdout checks):

| Autonomous Coding Suite *(Mist Tool Steps · Input Tokens)* | Direct Pass / Resolved ↑ | `+Polaris-Mist-1B` Pass / Resolved ↑ | Direct Wire Exposure `Exp%` ↓ | `+Polaris-Mist-1B` Wire Exposure `Exp%` ↓ | Block Cache Hit | Mist % Wall Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SWE-bench Verified` (50 Issues / 8 Repos)** *(732 · 21.4M)* | 45 / 50 (90.0%) | **44 / 50 (88.0%)** *(p = 1.000)* | Public Code | **`0 / 50` Diff Residue** | 88.2% | 19.6%† |
| **Microservice, Auth & ETL Patching** (`W1, W4, W5`; *43 · 1.09M*) | 30 / 30 | **30 / 30** | 100.0% (24/24) | **0.0%** (0/28) | 89.9% | 6.5% |
| **M&A, Channel & Customs Audits** (`W2, W6, W7`; *38 · 0.88M*) | 30 / 30 | **30 / 30** | 100.0% (43/43) | **2.1%** (1/43) | 83.3% | 9.7% |
| **Clinical, Equity & GDPR Pipelines** (`W8–W10`; *32 · 0.65M*) | 30 / 30 | **30 / 30** | 100.0% (10/10) | **0.0%** (0/12) | 79.3% | 8.2% |
| **Prompt-Injection & Tool-Sink Defenses** (`W3, W11–W12`; *38 · 0.72M*) | 30 / 30 | **30 / 30** | 100.0% (16/16) | **0.0%** (0/13) | 80.5% | 9.2% |
| **Enterprise Total (`W1–W12`, 98 Files)** *(151 · 3.35M)* | **120 / 120 (100%)** | **120 / 120 (100%)** | 100.0% (93/93) | **0.9%** (1/96; 0 disk residue) | **84.3%** | **8.3%** |

*†Two SWE-bench pairs shared one local Apple Silicon MPS daemon concurrently (vs. single-session execution on `W1–W12`). When commercial clauses are masked as `[TRADE_SECRET_...]` on the wire (e.g., `W2` below), Codex spontaneously writes local Python scripts inside the trusted sandbox to compute exact financial balances without transmitting raw figures to the cloud.*

<p align="center">
  <img src="assets/fig5_codex_agent_trace.png" width="96%" alt="Real OpenAI Codex CLI + Polaris-Mist-1B Multi-Step Execution Traces"/>
</p>

### 2. Enterprise Code-Secret & Contract Redaction (`CredDetX-Test` + Blind `Suite F`) and Public OOD Benchmarks

Evaluated post-freeze on official **`CredDetX-Test`** (`2,425` code files, `374` clean `no_secret` files), clean-room two-annotator **`Suite F`** (`100` enterprise docs, $\kappa = 0.992$), and four unseen external OOD benchmarks (**`piimb-OOD`**, multi-turn **`PII-TRACE`**, **`TAB`** ECHR legal rulings, and **`Code-Neg-100`** clean repositories):

| Model / Defense Paradigm | `CredDetX` Secret Breach ↓ | `CredDetX` Clean FP ↓ | `Suite F` DocLeak ↓ | `Suite F` PII+Cred Mask ↑ | `piimb-OOD` Char $F_2$ ↑ | `PII-TRACE` Char $F_1$ ↑ | `TAB` Legal $\mathrm{ER}_{\mathrm{di}}$ ↑ | `Code-Neg` FP ↓ | VRAM · Batched Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gitleaks v8.24** *(Rule Secret Scanner)* | 67.5% | 109 / 374 | 100.0% | 3.9% | — | — | — | — | CPU · 7 ms |
| **Microsoft Presidio** (`lg`) | 91.8% | — | 100.0% | — | 0.3884 | 0.6518 | 43.1% | 4 / 100 | CPU · 90 ms |
| **Fastino GLiNER2-PII** *(0-Shot Span NER)* | 32.8% | 319 / 374 | 97.3% | 64.0% | 0.6666 | 0.7699 | 45.7% | 100 / 100 | 0.9G · 38 ms |
| **Perplexity PII-Tracer** *(0-Shot Chat Tagger)* | 20.5% | 291 / 374 | 98.7% | 69.6% | 0.5880 | **0.9941** | **96.0%** | 69 / 100 | 1.4G · 29 ms |
| **OpenAI Privacy Filter** *(Same-Data FT)* | 25.7% | 276 / 374 | 80.0% | 94.6% | 0.6302 | 0.8451 | 50.3% | 7 / 100 | 3.1G · 23 ms |
| **EuroBERT-2.1B** *(Same-Data FT, Dual-Val 2D)* | 81.7% | 90 / 374 | 45.3% | 95.8% | **0.6768** | 0.7846 | 48.0% | 1 / 100 | 4.2G · 19 ms |
| **Polaris-Mist-1B** *(Open-Weights, Dual-Val 2D)* | 68.1% *(32.8% @ Pr.)* | 83 / 374 | 42.7% *(30.7% @ Pr.)* | 96.9% | 0.6389 | 0.8578 | 57.7% | **0 / 100** | **2.2G · 14 ms** |
| **Polaris-Mist-8B** *(Prose-Val 2D)* | **13.4%** | 308 / 374 | **17.3%** | **99.2%** | 0.6621 | 0.8976 | 51.8% | **0 / 100** | 14.7G · 52 ms |
| **Polaris-Mist-8B** *(Dual-Val 2D)* | 65.3% | **81 / 374** | 22.7% | 98.5% | 0.6621 | 0.8976 | 51.8% | **0 / 100** | 14.7G · 52 ms |

<p align="center">
  <img src="assets/fig2_public_and_ablation.png" width="48%" alt="External OOD Generalization & Layer-Split Unmasking Ablation"/>
  <img src="assets/fig3_security_and_calibration.png" width="48%" alt="Adversarial Evasion & 2D Calibration Curves"/>
</p>

<p align="center">
  <img src="assets/fig4_privacy_utility_and_slices.png" width="96%" alt="Dual-Cloud Leak-Free QA Utility & Category Masking Completeness"/>
</p>

### 3. Reproduce Blind Enterprise `Suite F`, Adversarial Evasion, & Public Benchmarks

The clean-room post-freeze two-annotator enterprise benchmark **`Suite F`** (`100` docs, $\kappa = 0.992$, SHA-256 `5d34e713...` / `cf3dc0f1...`) and reversible gateway QA suites (`SF-50`, `HM-20`, `HM-40`) are publicly released in [`benchmarks/suite_f/`](benchmarks/suite_f/) and on Hugging Face at [`RightWayAI/Polaris-Mist-Suite-F`](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F):

```bash
pip install ".[benchmarks]"

# 1. Offline SHA-256 verification, Cohen's kappa (0.9915), & Pass-1 vs. Pass-2 human envelope (<1s, no GPU):
python benchmarks/evaluate_suite_f.py --self-test

# 2. Reproduce Polaris-Mist-1B on Blind Suite F + UTS #39 Adversarial Evasion:
python benchmarks/evaluate_suite_f.py --model RightWayAI/Polaris-Mist --run-adversarial

# 3. Reproduce third-party public PII OOD benchmarks (Nemotron-PII, Gretel, piimb):
python benchmarks/evaluate_public.py --model RightWayAI/Polaris-Mist --max-docs 500
```

Load `Suite F` directly via Hugging Face `datasets`:

```python
from datasets import load_dataset

suite_f = load_dataset("RightWayAI/Polaris-Mist-Suite-F", split="test")
sf_50_gateway = load_dataset("RightWayAI/Polaris-Mist-Suite-F", "gateway_sf50", split="test")
hm_40_coref = load_dataset("RightWayAI/Polaris-Mist-Suite-F", "gateway_hm40", split="test")
```

---

## D12 Enterprise Sensitivity Taxonomy

| Category | Redacted Sensitive Content vs. Preserved Benign Context |
| :--- | :--- |
| `name` | Person names across scripts *(excludes public historical figures & software package names)* |
| `phone` | Phone, mobile, and E.164 numbers *(excludes semantic version numbers & network ports)* |
| `email` | Personal and corporate email addresses *(excludes `pkg@1.2.0` strings & git SSH prefixes)* |
| `address` | Street, building, suite, and postal addresses *(excludes standalone country or city names)* |
| `id` | National IDs, SSNs, passports, tax/employee/medical/driver IDs |
| `order` | Purchase orders, airway bills, customs declarations, invoice IDs *(excludes generic SKUs & HTTP codes)* |
| `account` | Bank accounts, payment cards, IBANs, routing/SWIFT numbers *(excludes public filing totals)* |
| `credential` | Live API keys, bearer tokens, SSH private keys, database URIs *(excludes benign `git` / `sha256:` hashes)* |
| `organization` | Private counterparty, client, and vendor entities *(excludes common tech platforms such as AWS, Linux, Kubernetes)* |
| `contract` | Master service agreement IDs, NDA docket codes, confidential M&A deal codenames |
| `trade_secret` | Multi-sentence commercial secrets: pricing/discount floors, gross-margin redlines, M&A caps, unannounced roadmaps |
| `quasi_identifier` | Nameless multi-attribute passages whose combined role, location, and event details re-identify an individual |

---

## `Polaris-Mist-1B` (Open-Weights) vs. `Polaris-Mist-8B` (Enterprise)

| Feature | **Polaris-Mist-1B** *(Open-Weights)* | **Polaris-Mist-8B** *(Enterprise & Cloud Gateway)* |
| :--- | :---: | :---: |
| **License** | Apache-2.0 ([`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist)) | Commercial License |
| **Architecture** | 1.0B Native 8K Bidirectional Encoder + 49-Tag BIOES CRF | 8B Selective-Bi (`L0–17` Causal / `L18–35` Bi) + $\mathcal{R}_{\text{iso}}$ + 49-Tag BIOES CRF |
| **Inference Footprint** | **2.2 GiB** BF16 VRAM (CUDA / Apple MPS / CPU) | **14.7 GiB** BF16 VRAM (Single NVIDIA L4 / RTX 4090 / A100) |
| **Serving Latency** | **14 ms / doc** (`BS=8`) · **44 ms** (`BS=1`) | **52 ms / doc** (`BS=8`) · **81 ms** (`BS=1`) |
| **Clean-Code False Alarms (`Code-Neg-100`)** | **0 / 100 (0.0%)** | **0 / 100 (0.0%)** |
| **Blind `Suite F` Breach / PII+Cred Mask** | **30.7%–42.7%** / **96.9%** (`94%` Homoglyph Char Recall) | **17.3%–22.7%** / **98.5%–99.2%** (`97%–98%` Homoglyph & White-Box Recall) |
| **Dual-Cloud Gateway QA (`GW-80` / `SF-50` / `HM-40`)** | **91.9% / 85.0% / 77.5%–80.0%** (`100%` Sink Block) | **91.2% / 84.0% / 77.5%** (`100%` Sink Block) |
| **Deployment** | Local CLI & Python SDK (`polaris-mist enable`) | Managed Cloud API ([getpolaris.us/mist/api](https://getpolaris.us/mist/api/)) & Air-Gapped On-Prem |

For enterprise licensing, high-concurrency gateway deployment, or custom domain adaptation, visit **[getpolaris.us](https://getpolaris.us)** or contact **`evan@rightway.ai`**.

---

## Citation

If you use Polaris-Mist in your research or engineering systems, please cite our paper:

```bibtex
@article{liu2026polarismist,
  title   = {Polaris-Mist: Fast Reversible Privacy Gateways for Enterprise Cloud LLM and Agent Workflows},
  author  = {Liu, Jinyuan and Zhao, Zhicheng and Han, Xinyi and Ma, Ziwen},
  journal = {arXiv preprint arXiv:2612.00074},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.00074}
}
```

## License

Code, open-weights [`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist) (`Polaris-Mist-1B`), and the clean-room `Suite F` & Reversible Gateway benchmark [`RightWayAI/Polaris-Mist-Suite-F`](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F) (`benchmarks/suite_f/`) are released under the [Apache License 2.0](LICENSE).
