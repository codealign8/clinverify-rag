<div align="center">

# ClinVerify-RAG

**Verifiable Epistemic Reasoning over Evolving Clinical Knowledge**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Active Research](https://img.shields.io/badge/Status-Active%20Research-blue.svg)](#research-roadmap)

[Overview](#overview) • [Architecture](#system-architecture) • [Roadmap](#research-roadmap) • [Quickstart](#quickstart) • [Benchmarks](#evaluation--benchmark-tracker) • [Citation](#citation)

</div>

---

## Overview

Standard Retrieval-Augmented Generation (RAG) treats outdated or superseded clinical literature identically to current medical consensus. In high-stakes healthcare settings, flat vector retrieval triggers three critical failure modes:

1. **Stale-Document Poisoning:** High-similarity older abstracts override newer randomized controlled trials (RCTs) or updated guidelines.
2. **Deceptive Grounding:** Real citations are misattributed across drugs, dosages, or patient subpopulations.
3. **Uncalibrated Confidence:** Models generate fluent, unsupported clinical answers instead of abstaining when evidence conflicts.

**ClinVerify-RAG** is an open-source research codebase investigating lightweight, single-GPU verification mechanisms for medical LLMs. By combining hybrid biomedical retrieval (`BM25 + MedCPT`), claim-level temporal-conflict gating, and **Conformal Risk Control (CRC)**, the framework aims to enforce statistically bounded error rates and calibrated clinical abstention on compact open-weight models (7B–8B).

---

## System Architecture

```mermaid
flowchart LR
    Q["Clinical Query"] --> R["Hybrid Retriever<br/>BM25 + MedCPT (RRF-2)"]
    R --> M["PubMed Metadata &<br/>Temporal Indexing"]
    M --> G["Quantized Open LLM<br/>4-bit, T = 0.0"]
    G --> V1["Claim Decomposition &<br/>Entity Attribution"]
    V1 --> V2["Temporal-Causal<br/>Conflict Gate"]
    V2 --> CRC{"Conformal Risk Control<br/>(Risk ≤ α)"}
    CRC -->|Verified| OUT["Grounded Answer +<br/>Citation Trace"]
    CRC -->|Conflict / Low Support| ABS["Calibrated Abstention<br/>(Defer to Clinician)"]
```

---

## Research Roadmap

### Phase 1: Prototype 0.1 *(In Progress)*
- [ ] **Deterministic Baseline Reproduction:** Evaluate 4-bit quantized 7B–8B open-weight LLMs (`T = 0.0`, `seed = 42`) with hybrid `BM25 + MedCPT (RRF-2)` retrieval on **MIRAGE** (`PubMedQA*` and `BioASQ-Y/N`).
- [ ] **Temporal-Conflict Stress Test:** Construct a controlled evaluation slice pairing superseded vs. current PubMed abstracts via PMID publication metadata to quantify vanilla RAG flip rates.
- [ ] **Verification & Conformal Abstention:** Implement claim-level entailment, entity-attribution checks, temporal applicability gating, and Conformal Risk Control (CRC) at target risk levels $\alpha \in \{0.05, 0.10\}$.

### Long-Term Research Agenda
| Stage | Focus Area | Core Contribution |
|---|---|---|
| **Stage 1** | Temporal-Causal Grounding | Replace static flat vector chunks with time-indexed clinical evidence graphs tracking supersession edges. |
| **Stage 2** | Neuro-Symbolic Belief Revision | Couple compact LLMs with formal non-monotonic belief revision and provable conformal risk bounds. |
| **Stage 3** | Longitudinal Auditing & Benchmark | Extend verification to longitudinal clinical notes and release an open temporal-conflict benchmark. |

---

## Repository Structure

```text
clinverify-rag/
├── configs/                 # YAML configs for baselines, retrievers, and CRC thresholds
├── data/
│   ├── raw/                 # MIRAGE & PubMedQA downloads (gitignored)
│   ├── processed/           # Normalized splits enriched with PMID publication years
│   └── conflict_bench/      # Controlled superseded-vs-current clinical test pairs
├── src/
│   ├── retrieval/           # Hybrid BM25 + MedCPT (RRF-2) & PubMed metadata utilities
│   ├── generation/          # Deterministic 4-bit LLM runner & citation-enforced prompts
│   ├── verification/        # Claim decomposition, NLI, entity attribution & temporal gate
│   └── evaluation/          # Accuracy, Macro-F1, Flip Rate, ECE & error-audit scripts
├── scripts/                 # Single-command reproduction & ablation runners
├── results/                 # Predictions, logs, and figures
├── tests/                   # Unit tests for claim parsing and metric computation
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup
```bash
git clone [https://github.com/](https://github.com/)<your-username>/clinverify-rag.git
cd clinverify-rag

conda create -n clinverify python=3.10 -y
conda activate clinverify
pip install -r requirements.txt
```

### 2. Core Dependencies
- **Models & Quantization:** Open-weight 7B–8B LLMs (`bitsandbytes` 4-bit NF4), `ncbi/MedCPT` query/article encoders
- **Retrieval & Data:** `faiss-cpu`, `rank_bm25`, HuggingFace `datasets` (`qiaojin/PubMedQA`), **MIRAGE**
- **Compute Target:** Single 15–16 GB GPU (Google Colab T4 / Kaggle P100)

### 3. Run Baseline Evaluation *(Upcoming)*
```bash
bash scripts/01_run_baseline.sh --config configs/baseline_medrag.yaml
```

---

## Evaluation & Benchmark Tracker

All runs follow MIRAGE's **Zero-Shot Learning (ZSL)** and **Question-Only Retrieval (QOR)** settings at `temperature = 0.0`.

| Method | Retriever | `PubMedQA*` Acc (↑) | `BioASQ-Y/N` Acc (↑) | Temporal Flip Rate (↓) | Risk @ $\alpha = 0.05$ |
|---|---|---:|---:|---:|---:|
| Zero-Shot CoT (8B, 4-bit) | None | *In Progress* | *In Progress* | — | — |
| Vanilla MedRAG | BM25 + MedCPT (RRF-2) | *In Progress* | *In Progress* | *In Progress* | — |
| **ClinVerify-RAG (Ours)** | **RRF-2 + Temporal Gate + CRC** | *Planned* | *Planned* | *Planned* | *Planned* |

---

## Core References

- **MIRAGE & MedRAG:** Xiong et al., *Benchmarking Retrieval-Augmented Generation for Medicine*, ACL 2024 Findings ([arXiv:2402.13178](https://arxiv.org/abs/2402.13178))
- **MedCPT:** Jin et al., *MedCPT: Contrastive Pre-trained Transformers with Large-scale PubMed Search Logs for Zero-shot Biomedical Information Retrieval*, Bioinformatics 2023 ([arXiv:2307.00589](https://arxiv.org/abs/2307.00589))
- **Conformal Risk Control:** Angelopoulos et al., *Conformal Risk Control*, ICLR 2024 ([arXiv:2208.02814](https://arxiv.org/abs/2208.02814))
- **PubMedQA:** Jin et al., *PubMedQA: A Dataset for Biomedical Research Question Answering*, EMNLP 2019 ([HuggingFace Dataset](https://huggingface.co/datasets/qiaojin/PubMedQA))

---

## Citation

If you use this codebase or benchmark construction scripts in your research, please cite:

```bibtex
@misc{yadav2026clinverifyrag,
  author       = {Abhishek Yadav},
  title        = {ClinVerify-RAG: Verifiable Epistemic Reasoning over Evolving Clinical Knowledge},
  year         = {2026},
  howpublished = {\url{[https://github.com/](https://github.com/codealign8/)<codealign8>/clinverify-rag}}
}
```

## License

This project is released under the [MIT License](LICENSE).
