<div align="center">

# Polaris-Mist

**Enterprise Semantic Redaction via Unmasked Bidirectional Contextualizers and Punctuation-Isolated CRFs**

[![arXiv](https://img.shields.io/badge/arXiv-2612.00074-b31b1b.svg)](https://arxiv.org/abs/2612.00074)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-yellow)](https://huggingface.co/papers/2612.00074)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/RightWayAI/Polaris-Mist)
[![HF Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-orange)](https://huggingface.co/spaces/RightWayAI/Polaris-Mist-Demo)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**RightWay AI Research** · [Website](https://rightway.ai) · [Live API & Playground](https://getpolaris.us/mist/api/) · [Paper PDF](https://arxiv.org/pdf/2612.00074) · [HF Space](https://huggingface.co/spaces/RightWayAI/Polaris-Mist-Demo)

</div>

---

**Polaris-Mist** is a non-autoregressive, model-only enterprise semantic redaction architecture that detects and reversibly masks sensitive spans across multilingual contracts, financial records, OCR transcripts, structured tables, and DevOps logs — **with zero inference-time regexes, zero blacklists, and zero heuristic post-filters**.

<p align="center">
  <img src="assets/fig1_arena_pareto.png" width="94%" alt="Polaris-Mist Public Arena & Enterprise Pareto Frontier"/>
</p>

### Key Capabilities

- **Semantic Context Beyond Regex & Lightweight NER**: Captures unstructured **`trade_secret`** clauses (pricing floors, M&A caps, proprietary formulas) and **`quasi_identifier`** re-identification descriptions alongside standard PII (`name`, `phone`, `email`, `address`, `id`, `order`, `account`, `credential`, `organization`, `contract`).
- **Zero Technical False Alarms (`0/29` Negative FPR)**: Distinguishes real credentials and secrets from benign software artifacts such as public `git commit` SHAs, Docker `sha256:` image digests, compiler hashes, SKUs, and prompt-injection strings.
- **Single-Pass Structured Prediction**: Combines bidirectional transformer contextualization, punctuation-isolated pre-tokenization ($\mathcal{R}_{\text{iso}}$), and an exact 49-tag BIOES linear-chain CRF — eliminating autoregressive tail fatigue, JSON schema failures, and multi-second decoding latency (**9–15 ms/doc** in **4.51 GiB** BF16 VRAM).

---

## Architecture Overview

<p align="center">
  <img src="assets/fig2_architecture_punct.png" width="94%" alt="Polaris-Mist Three-Stage Non-Autoregressive Architecture"/>
</p>

Polaris-Mist formulates span redaction as single-pass structured sequence labeling over 49 constrained BIOES tags ($\mathcal{T} = \{\texttt{O}\} \cup \{\texttt{B-k}, \texttt{I-k}, \texttt{E-k}, \texttt{S-k}\}_{k=1}^{12}$):

1. **Punctuation-Isolated Pre-Tokenization ($\mathcal{R}_{\text{iso}}$)**: Pre-segments input Unicode text so subword tokens preserve native space-prefixed word representations while strictly isolating punctuation boundaries (`.,`, `."`, `<token>`, CJK delimiters), eliminating subword boundary straddling on bilingual legal and operational documents.
2. **Bidirectional Transformer Contextualizer**: Supports both native long-context bidirectional encoders and unmasked pure-attention causal backbones (`is_causal=False` with 4D padding-only masks and pruned vocabulary heads), giving every token full leftward and rightward disambiguating context.
3. **Constrained 49-Tag BIOES Linear-Chain CRF**: Enforces hard structural transition legality at both training (length-normalized negative log-likelihood, preventing false-positive drift on clean documents) and inference (exact batched Viterbi decoding).

---

## Quickstart

### Installation

```bash
pip install git+https://github.com/RightWayAI-Inc/Polaris-Mist.git
```

### 3-Line Python Inference

`PolarisMistPipeline` automatically downloads weights from [`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist) on Hugging Face Hub and selects CUDA or CPU:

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

### CLI Usage

```bash
polaris-mist \
  --model RightWayAI/Polaris-Mist \
  --text "Wire EUR 48,500 to DE89 3704 0044 0532 0130 00 for Hannah Lindqvist." \
  --redact
```

---

## Benchmark Results

### 1. Third-Party Public Benchmarks & Enterprise Evaluation (`IoU ≥ 0.50` Span F1)

Evaluated out-of-the-box on 150-document official `test` splits of **`nvidia/Nemotron-PII`**, **`gretelai/gretel-pii-masking-en-v1`**, and multilingual **`piimb/pii-masking-benchmark`** (`en/bg/cs/da/de`), plus frozen enterprise benchmarks (`Suite D` and blind chaotic OOD `Suite E`):

| System / Model | BF16 VRAM | Nemotron-PII `test`<br>F1 / Miss / Lat | Gretel EN `test`<br>F1 / Miss / Lat | piimb Multilang `test`<br>F1 / Miss / Lat | Suite D (Common)<br>F1 / negFP | Suite E OOD (Common)<br>F1 / negFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Microsoft Presidio** *(Regex + spaCy lg)* | CPU | 0.6417 / 42.0% / 22.2ms | 0.4806 / 55.9% / 12.6ms | 0.4153 / 52.6% / 14.4ms | 0.5231 / 11/19 | 0.3475 / 8/9 |
| **Piiranha-v1 (280M)** | 1.1 GiB | 0.7073 / 36.0% / 21.3ms | 0.4880 / 53.3% / 17.4ms | 0.8151 / 16.0% / 18.7ms | 0.3961 / 10/19 | 0.4095 / 3/9 |
| **GLiNER-multi-PII-v1** | 1.8 GiB | 0.7172 / 24.0% / 21.8ms | 0.6601 / 37.9% / 18.5ms | 0.7511 / 25.8% / 19.5ms | 0.7878 / 16/19 | 0.7157 / 5/9 |
| **Polaris-Mist** *(Open-Weights)* | **4.51 GiB** | **0.9208** / 4.5% / **14.7ms** | **0.8985** / 4.4% / **13.6ms** | **0.8780** / 15.1% / **9.4ms** | **1.0000** / **0/19** | **0.9942** / **0/9** |
| **Polaris-Mist Pro** *(Enterprise Flagship)* | 15.16 GiB | **0.9251** / **4.5%** / 42.5ms | **0.9066** / **3.0%** / 59.3ms | **0.8995** / **10.7%** / 26.9ms | **0.9990** / **0/19** | **0.9934** / **0/9** |

<p align="center">
  <img src="assets/fig3_suite_e_slices.png" width="94%" alt="Blind Chaotic OOD Suite E Breakdown Across 8 Document Modalities"/>
</p>

### 2. Reproduce Public Benchmark Scores

```bash
pip install ".[benchmarks]"
python benchmarks/evaluate_public.py --model RightWayAI/Polaris-Mist
```

Sanitized aggregate metrics and cryptographic audit digests for frozen enterprise evaluation suites are provided in [`results/benchmark_summary.json`](results/benchmark_summary.json).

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

| Feature | **Polaris-Mist** *(Open-Weights)* | **Polaris-Mist Pro & Gateway** *(Enterprise)* |
| :--- | :---: | :---: |
| **License** | Apache-2.0 | Commercial License |
| **Inference Footprint** | **4.51 GiB** BF16 VRAM (or CPU) | 15.2–17.6 GiB BF16 VRAM (Single RTX 4090 / L4) |
| **Throughput Latency** | **9–21 ms / doc** | 20–100 ms / doc |
| **Blind Chaotic OOD (`Suite E`) Strict EM / Coverage** | 73.4% EM / 0.9973 IoU F1 | **81.2% EM / 0.9987 IoU F1 (99.56% Char Recall)** |
| **Negative False-Alarm Rate (`Suites A–E`)** | **0 / 29 (0.0%)** | **0 / 29 (0.0%)** |
| **High-Concurrency Rust Redaction/Restoration Gateway** | — | Included (Stateful Reversible Token Vault & Policy Engine) |
| **On-Premise Air-Gapped Deployment & SLA** | — | Included |

For enterprise licensing, on-premise gateway deployment, or custom domain adaptation, visit **[rightway.ai](https://rightway.ai)** or contact **`evan@rightway.ai`**.

---

## Citation

If you use Polaris-Mist in your research or engineering systems, please cite our paper:

```bibtex
@article{liu2026polarismist,
  title   = {Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs},
  author  = {Liu, Jinyuan and Zhao, Zhicheng and Han, Xinyi and Ma, Ziwen},
  journal = {arXiv preprint arXiv:2612.00074},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.00074}
}
```

## License

Code and open-weights [`RightWayAI/Polaris-Mist`](https://huggingface.co/RightWayAI/Polaris-Mist) are released under the [Apache License 2.0](LICENSE).
