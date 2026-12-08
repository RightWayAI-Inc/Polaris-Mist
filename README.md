<div align="center">

# Polaris-Mist

**Enterprise Semantic Redaction via Selective Bidirectional Unmasking, Interval-Projecting Sanitization, and Cryptographic Reversible Gateways**

[![arXiv](https://img.shields.io/badge/arXiv-2612.00074-b31b1b.svg)](https://arxiv.org/abs/2612.00074)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-yellow)](https://huggingface.co/papers/2612.00074)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/RightWayAI/Polaris-Mist)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Suite%20F%20Benchmark-teal)](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F)
[![HF Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-orange)](https://huggingface.co/spaces/RightWayAI/Polaris-Mist-Demo)
[![Version](https://img.shields.io/badge/SDK-v2.4.0-indigo.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**RightWay AI Research** · [Website](https://rightway.ai) · [Live API & Playground](https://getpolaris.us/mist/api/) · [Paper PDF](https://arxiv.org/pdf/2612.00074) · [Suite F Dataset](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F) · [HF Space](https://huggingface.co/spaces/RightWayAI/Polaris-Mist-Demo)

</div>

---

**Polaris-Mist (v2)** is a non-autoregressive, pure-model enterprise semantic redaction framework that detects and reversibly pseudonymizes sensitive spans across multilingual contracts, court rulings, financial records, OCR transcripts, structured tables, and DevOps logs — **with zero inference-time regexes, zero blacklists, and zero heuristic post-filters**.

<p align="center">
  <img src="assets/fig1_system_architecture.png" width="96%" alt="Polaris-Mist End-to-End Reversible Enterprise Redaction Architecture"/>
</p>

### What's New in v2.0

- **Compact, Native Open-Weights Model (`Polaris-Mist`, 2.2 GiB BF16)**: [`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist) uses a 1.0B native 8K bidirectional encoder (`ModernBertModel`, `trust_remote_code=False`, compatible out-of-the-box with `transformers >= 4.48` & `5.x`), cutting VRAM in half (**2.2 GiB**, **13 ms/doc** batched) while achieving **12.9%** `CredDetX` breach, **0/100** `Code-Neg` false alarms, and **0/29** `Suites A–E` false alarms.
- **Selective Upper-Half Bidirectional Unmasking (`Polaris-Mist Pro`)**: Keeping lower causal layers `0–17` intact while unmasking upper semantic layers `18–35` prevents representation shock on pretrained causal backbones — cutting `CredDetX` secret breach in half (**30.9% -> 14.2%**) and boosting zero-shot `TAB` ECHR court-ruling direct entity recall from **49.0% -> 66.2%**.
- **Offline Interval-Projecting UTS #39 Sanitizer (`UTS39IntervalSanitizer`)**: Bundles all **1,947** Unicode Technical Standard #39 1-to-1 confusable skeletons offline and strips UAX #44 zero-width/bidi controls via monotonic interval projection $\Pi(j)$, recovering **95–97%** sensitive character recall against homoglyph, combining-mark, and fullwidth evasion with **0/1,000** clean-document mutations across 10 scripts.
- **2D Class-Selective Viterbi Calibration & 4K Emission Stitching**: Tunes non-clause vs. clause (`trade_secret`, `quasi_identifier`) emission priors independently on held-out validation data (`20.0%` `Suite F` blind two-annotator content breach) and stitches long documents (`4096`-token windows, `512`-token stride) in emission space before exact global Viterbi decoding.
- **Collision-Free Cryptographic Reversible Gateway (`PolarisReversibleGateway`)**: Implements bijective tilde pre-escaping ($[\sim^r B]\mapsto[\sim^{r+1} B]$), entity-keyed HMAC-SHA256 pseudonyms, AES-256-GCM-SIV vaulting, and sink-gated single-pass restoration (**100%** multi-hop LLM task completion across 50 `Suite F` workflows with **0** cross-sink leaks).

---

## Quickstart

### Zero-Friction Desktop Agent Shield & Per-Agent CLI Guide

Protect **OpenAI Codex (Desktop App & CLI)**, **Claude Code (CLI & IDE)**, **Google Antigravity (Desktop App, IDE & `agy` CLI)**, **Aider**, **OpenCode**, **Gemini CLI**, and any OpenAI/Anthropic-compatible desktop agent locally — redacting prompts **and** local file/shell tool reads in flight while restoring exact original plaintext locally.

#### 1. Install

```bash
# Option A: 1-line automatic install & enable (macOS / Linux)
curl -fsSL https://raw.githubusercontent.com/RightWayAI-Inc/Polaris-Mist/main/install.sh | sh

# Option B: Install CLI via uv / pip
uv tool install "git+https://github.com/RightWayAI-Inc/Polaris-Mist.git"
```

#### 2. Discover & Selectively Enable Specific Local Agents

You have full control over **which** local agents route through Polaris-Mist (`http://127.0.0.1:8787`) and which connect directly:

```bash
# Inspect all installed local AI agents and their current routing status
polaris-mist agents

# Enable globally for default agents (Codex + Claude Code + Antigravity per-chat plugin if installed)
polaris-mist enable

# Install/enable ONLY the native Google Antigravity per-conversation plugin (zero Marketplace publishing needed)
polaris-mist enable --only antigravity

# Enable ONLY for a specific agent (e.g., protect Claude Code, keep Codex direct)
polaris-mist enable --only claude

# Add protection for one or more specific agents (codex, claude, antigravity, aider)
polaris-mist enable claude antigravity aider

# Unwire a single agent back to direct connection (keeps daemon & other agents running)
polaris-mist disable codex
polaris-mist disable antigravity

# Start ONLY the warm background daemon without modifying any global agent config files
polaris-mist enable --daemon-only
```

#### 3. Google Antigravity (Desktop App & IDE): Side-Pane Composer & Per-Conversation `#mist-on` / `#mist-off`

Because Google Antigravity uses Google's proprietary OAuth transport rather than `OPENAI_BASE_URL`, `polaris-mist enable antigravity` automatically generates and installs a **self-contained native Antigravity plugin** (`~/.gemini/config/plugins/polaris-mist/`) — **requiring zero Marketplace publishing**:

- **Side-Pane Auto-Redacting Composer (MCP App)**: Open **Polaris-Mist 脱敏输入** from Antigravity's right-hand Side Pane `+` menu (or ask the agent to open the Polaris-Mist privacy box). Its bottom-docked chat composer lets you paste prompts containing API keys, PII, contracts, or proprietary code and press `Enter` (`Cmd/Ctrl+Enter` also supported) to pseudonymize sensitive spans into `[KIND_12hex]` locally and dispatch directly into the active conversation — plus a **Local Restore** tab to rehydrate `[KIND_12hex]` placeholders in AI replies back to exact plaintext offline.
- **Zero overhead by default (`opt-in`)**: Every conversation in Antigravity's sidebar defaults to direct passthrough (`0 ms` HTTP overhead).
- **Turn ON for a single conversation**: Type **`#mist-on`** (alone or at the start of your prompt) inside any Antigravity chat window, or run `/polaris-mist`.
  - **`read_file` Auto-Redaction**: Sensitive spans in local files are pseudonymized into deterministic `[KIND_12hex]` tokens locally before reaching the cloud model; clean source code files (`0/100` `Code-Neg` false alarms) pass untouched.
  - **`write_file` / `edit_file` Auto-Restoration**: Any `[KIND_12hex]` tokens written by the agent are restored byte-for-byte back to original plaintext on disk before saving.
  - **Chat Prompt Secret Gate**: If raw PII, API keys, or confidential clauses are pasted directly into the main chat input, `PreInvocation` blocks the outbound call before leaving your machine and outputs a ready-to-send pseudonymized prompt.
- **Turn OFF anytime**: Type **`#mist-off`** in that chat (or manage from terminal via `polaris-mist session list` / `on <id>` / `off <id>` / `mode <opt-in|all>`).

#### 4. On-Demand Single-Session Routing (Zero Config File Changes)

Keep your global configs untouched and route **only one terminal window or one sensitive task** through the warm local shield:

```bash
# Launch a single interactive multi-turn session through the shield
polaris-mist run claude
polaris-mist run codex
polaris-mist run agy
polaris-mist run aider
polaris-mist run opencode
polaris-mist run python my_agent_script.py

# Or export OPENAI_BASE_URL & ANTHROPIC_BASE_URL into the current shell tab only
eval "$(polaris-mist env)"
```

#### 5. Headless Single-Shot Prompt Wrapping (`agy -p`, `gemini -p`)

For non-interactive scripts and CI pipelines using closed-protocol CLIs (`agy`, `gemini`), `polaris-mist wrap` performs ~45 ms warm prompt pseudonymization and local response restoration via the resident daemon:

```bash
polaris-mist wrap agy -p "Draft a reply to Sarah Jenkins (s.jenkins@northstar.io) on MSA-2026-8841"
polaris-mist wrap gemini -p "Summarize clause 4 for IBAN DE89 3704 0044 0532 0130 00"
```

#### 6. IDE Extensions & Full CLI Reference

Point any OpenAI- or Anthropic-compatible IDE agent (**Cursor**, **Cline**, **Roo Code**, **Continue**) selectively to the local shield:
- **OpenAI-compatible Base URL**: `http://127.0.0.1:8787/v1`
- **Anthropic-compatible Base URL**: `http://127.0.0.1:8787`

| Command | Description |
| :--- | :--- |
| `polaris-mist agents [--json]` | List installed local AI agents (`codex`, `claude`, `antigravity`, `aider`, `opencode`, `gemini`) and routing state |
| `polaris-mist enable [agents...]` | Start background service (`LaunchAgent` / `systemd`) and wire selected agents (`codex`, `claude`, `antigravity`, `aider`, `all`, `none`) |
| `polaris-mist enable --only <agent>` | Protect **only** `<agent>` and automatically unwire all other agents back to direct mode |
| `polaris-mist enable --daemon-only` | Start the warm `127.0.0.1:8787` daemon without touching any global config files |
| `polaris-mist disable [agents...]` | Unwire specific agent(s) while keeping the daemon up, or omit `agents` to restore all configs and stop the daemon |
| `polaris-mist disable --keep-daemon` | Unwire all global agent configs while keeping the warm background daemon running |
| `polaris-mist session <list\|on\|off\|mode\|restore>` | Manage per-conversation `#mist-on` / `#mist-off` state and default mode (`opt-in` vs `all`) for Google Antigravity |
| `polaris-mist run <cmd> [args...]` | Run a single interactive session (`claude`, `codex`, `agy`, `aider`, `opencode`) through the shield without changing global configs |
| `polaris-mist wrap <cli> -p "..."` | Wrap headless closed-protocol CLIs (`agy -p`, `gemini -p`) with warm prompt redaction & local response rehydration |
| `polaris-mist env [--shell sh\|fish\|powershell\|json]` | Print `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` exports for the current shell |
| `polaris-mist status` | Show daemon health, device (`MPS`/`CUDA`/`CPU`), and per-agent wiring state |
| `polaris-mist audit [--limit N]` | Inspect live redaction counts, entity kinds, and latencies (zero plaintext secrets stored) |
| `polaris-mist serve [--port 8787]` | Run the local shield proxy server in the foreground |

### Python SDK Installation

```bash
pip install git+https://github.com/RightWayAI-Inc/Polaris-Mist.git
```

### 1. Single-Pass Semantic Detection & Redaction

`PolarisMistPipeline` automatically downloads [`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist) (`2.2 GiB` BF16), applies offline UTS #39 interval sanitization + exact raw character projection, and decodes via constrained 49-tag BIOES Viterbi:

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

### 2. Cryptographic Reversible Pseudonymization & Sink-Gated Restoration

```python
gateway = pipe.create_gateway(session_id="deal_room_42", principal_id="analyst_01")

env = pipe.pseudonymize(
    "Wire EUR 48,500 to DE89 3704 0044 0532 0130 00 for Hannah Lindqvist. "
    "Pricing floor: never discount wafer licensing below 14.5% gross margin.",
    gateway=gateway,
)
print(env["pseudonymized_text"])
# Safe to send to external untrusted LLMs; repeated entities share deterministic HMAC tags!

# Authorized sink restores original values byte-for-byte:
restored = gateway.rehydrate(env["pseudonymized_text"], sink="INTERNAL_AUTHORIZED")

# External / unauthorized sink blocks exfiltration of sensitive pseudonyms:
safe_log = gateway.rehydrate(env["pseudonymized_text"], sink="PUBLIC_TELEMETRY")
```

### CLI Usage

```bash
polaris-mist \
  --model RightWayAI/Polaris-Mist \
  --text "Wire EUR 48,500 to DE89 3704 0044 0532 0130 00 for Hannah Lindqvist." \
  --redact
```

---

## Benchmark Results

### 1. Post-Freeze Blind Enterprise Security & Third-Party OOD Benchmarks

Evaluated post-freeze on clean-room two-annotator **`Suite F`** (`100` docs: `75` sensitive + `25` public hard negatives, $\kappa = 0.992$), full official **`CredDetX-Test`** (`2,425` texts with `7,176` look-alikes), **`TAB`** ECHR court rulings (`127` docs), **`Code-Neg`** (`100` clean repos), and `1,500` official public PII test docs (`Nemotron-500`, `Gretel-500`, `piimb-500`):

| Engine / Model | BF16 VRAM | `Suite F` Blind Breach<br>(`DocLeak@1_cnt` ↓) | `CredDetX` (2,425)<br>Lenient Breach ↓ | `Code-Neg` (100)<br>False Alarms ↓ | `TAB` Legal (127)<br>Direct $\mathrm{ER}_{\mathrm{di}}$ ↑ | Public PII (1,500)<br>Nem / Gret / piimb F1 | Latency<br>BS=1 / BS=8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Microsoft Presidio** (`lg`) | CPU | 100.0% | 91.8% | 54 / 100 | 43.1% | 0.606 / 0.508 / 0.420 | 90 ms |
| **GLiNER-multi-PII-v1** | 1.8 GiB | 96.0% | 62.3% | 26 / 100 | 47.0% | 0.733 / 0.760 / 0.775 | 90 ms |
| **Fastino GLiNER2-PII** *(0-Shot)* | 1.9 GiB | 97.3% | — | 100 / 100 | 45.7% | 0.870 / 0.787 / 0.899 | 58 ms |
| **OpenAI Privacy Filter** *(D12-FT)* | 3.1 GiB | 80.0% | 25.7% | 7 / 100 | 49.6% | 0.896 / 0.876 / 0.819 | 161 / 126 ms |
| **DeBERTa-v3-Large** *(Same-Data FT)* | 1.6 GiB | 46.7% | 19.1% | 4 / 100 | 46.2% | 0.929 / 0.879 / 0.903 | 59 / 15 ms |
| **Polaris-Mist** *(Open-Weights)* | **2.2 GiB** | **37.3%** *(1/25 FP)* | **12.9%** | **0 / 100** | **57.7%** | **0.934 / 0.902 / 0.891** | **45 / 13 ms** |
| **Polaris-Mist Pro** *(Enterprise API)* | 14.7 GiB | **20.0%** *(2/25 FP)* | **14.2%** | 3 / 100 | **66.2%** | **0.933 / 0.904 / 0.911** | 75 / 52 ms |

<p align="center">
  <img src="assets/fig2_public_and_ablation.png" width="48%" alt="Public OOD Generalization & Layerwise Unmasking Ablation"/>
  <img src="assets/fig3_security_and_calibration.png" width="48%" alt="Adversarial Sanitization & 2D Calibration Frontier"/>
</p>

<p align="center">
  <img src="assets/fig4_privacy_utility_and_slices.png" width="96%" alt="Privacy-Utility Tradeoff & Blind Modality Breakdown"/>
</p>

### 2. Reproduce Blind Enterprise `Suite F`, Adversarial Evasion, & Public Benchmarks

The clean-room post-freeze two-annotator enterprise benchmark **`Suite F`** (`100` docs, $\kappa = 0.992$, SHA-256 `5d34e713...` / `cf3dc0f1...`) and reversible gateway QA suites (`SF-50`, `HM-20`, `HM-40`) are publicly released in [`benchmarks/suite_f/`](benchmarks/suite_f/) and on Hugging Face at [`RightWayAI/Polaris-Mist-Suite-F`](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F):

```bash
pip install ".[benchmarks]"

# 1. Offline SHA-256 verification, Cohen's kappa (0.9915), & Pass-1 vs. Pass-2 human envelope (<1s, no GPU):
python benchmarks/evaluate_suite_f.py --self-test

# 2. Reproduce Polaris-Mist on Blind Suite F + UTS #39 Adversarial Evasion:
python benchmarks/evaluate_suite_f.py --model RightWayAI/Polaris-Mist --run-adversarial

# 3. Reproduce third-party public PII OOD benchmarks (Nemotron-PII, Gretel, piimb):
python benchmarks/evaluate_public.py --model RightWayAI/Polaris-Mist --max-docs 500
```

You can also load `Suite F` directly via Hugging Face `datasets`:

```python
from datasets import load_dataset

suite_f = load_dataset("RightWayAI/Polaris-Mist-Suite-F", split="test")
sf_50_gateway = load_dataset("RightWayAI/Polaris-Mist-Suite-F", "gateway_sf50", split="test")
```

Aggregate empirical tables and validation metadata are archived in [`results/benchmark_summary.json`](results/benchmark_summary.json).

---

## D12 Semantic Redaction Taxonomy

| Category | Scope |
| :--- | :--- |
| `name` | Full personal names across scripts |
| `phone` | Telephone, mobile, and fax numbers |
| `email` | Personal and corporate email addresses |
| `address` | Street, building, suite, and postal addresses |
| `id` | National IDs, SSNs, passports, tax/employee/medical/driver IDs |
| `order` | Purchase orders, airway bills, customs declarations, invoice IDs *(excludes generic SKUs/HTTP codes)* |
| `account` | Bank accounts, payment cards, IBANs, routing/SWIFT numbers |
| `credential` | API keys, secret tokens, passwords, PINs, private keys *(excludes public git SHAs & container digests)* |
| `organization` | Specific non-public legal entities, clients, counterparties, and vendors |
| `contract` | Master service agreement IDs, NDA docket codes, non-public deal codenames |
| `trade_secret` | Confidential pricing/discount floors, M&A/settlement caps, proprietary formulas & yield specs |
| `quasi_identifier` | Multi-attribute combinations capable of re-identifying a specific individual without an explicit name |

---

## Open-Weights vs. Polaris-Mist Enterprise

| Feature | **Polaris-Mist** *(Open-Weights)* | **Polaris-Mist Pro & Cloud Gateway** |
| :--- | :---: | :---: |
| **License** | Apache-2.0 | Commercial License |
| **Architecture** | 1.0B Native 8K Encoder (`ModernBertModel`) + 49-Tag CRF | 8B Selective-Bi (`L0–17` Causal / `L18–35` Bi) + $\mathcal{R}_{\text{iso}}$ + 49-Tag CRF |
| **Inference Footprint** | **2.2 GiB** BF16 VRAM (or CPU) | **14.7 GiB** BF16 VRAM (Single NVIDIA L4 / RTX 4090) |
| **Throughput Latency** | **13 ms / doc** (`BS=8`) · **45 ms** (`BS=1`) | **52 ms / doc** (`BS=8`) · **75 ms** (`BS=1`) |
| **`CredDetX` Secret Breach / `Code-Neg` FP** | **12.9%** / **0 / 100 (0.0%)** | **14.2%** / **3 / 100** |
| **Blind `Suite F` Breach (`DocLeak@1_cnt`)** | **37.3%** (`95%` Homoglyph Char Recall w/ Sanitizer) | **20.0%** (`97%` Homoglyph/WB-HotFlip Char Recall w/ Sanitizer) |
| **Development `Suites A–E` Strict Document EM** | 139 / 180 (`0 / 29` Neg FP) | **164 / 180 (`91.1%`)** |
| **Production Rust Vault Gateway & Live Cloud SLA** | Local Python SDK (`PolarisReversibleGateway`) | Managed Cloud API ([getpolaris.us/mist/api](https://getpolaris.us/mist/api/)) & Air-Gapped On-Prem |

For enterprise licensing, high-concurrency Rust gateway deployment, or custom domain adaptation, visit **[rightway.ai](https://rightway.ai)** or contact **`evan@rightway.ai`**.

---

## Citation

If you use Polaris-Mist in your research or engineering systems, please cite our paper:

```bibtex
@article{liu2026polarismist,
  title   = {Polaris-Mist: Enterprise Semantic Redaction via Selective Bidirectional Unmasking, Interval-Projecting Sanitization, and Cryptographic Reversible Gateways},
  author  = {Liu, Jinyuan and Zhao, Zhicheng and Han, Xinyi and Ma, Ziwen},
  journal = {arXiv preprint arXiv:2612.00074},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.00074}
}
```

## License

Code, open-weights [`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist), and the clean-room `Suite F` & Reversible Gateway benchmark [`RightWayAI/Polaris-Mist-Suite-F`](https://huggingface.co/datasets/RightWayAI/Polaris-Mist-Suite-F) (`benchmarks/suite_f/`) are released under the [Apache License 2.0](LICENSE).
