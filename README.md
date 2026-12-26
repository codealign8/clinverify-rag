<div align="center">

# ClinVerify-RAG

**Reproducible Benchmarking & Failure Analysis for Clinical Retrieval-Augmented Generation**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Active](https://img.shields.io/badge/Status-Active%20Development-blue.svg)](#current-scope)

[Overview](#overview) • [Pipeline](#evaluation-pipeline) • [Scope](#current-scope) • [Quickstart](#quickstart) • [Benchmarks](#benchmark-tracker) • [References](#references)

</div>

---

## Overview

Retrieval-Augmented Generation (RAG) is widely used to ground Large Language Models (LLMs) in biomedical literature, yet standard dense/hybrid pipelines remain vulnerable to citation misattribution, conflicting abstracts, and outdated clinical evidence.

**ClinVerify-RAG** is a lightweight, single-GPU research codebase built for deterministic evaluation and error diagnostics of compact open-weight LLMs (7B–8B) on medical QA benchmarks. The repository provides clean, reproducible baselines on **MIRAGE** and **PubMedQA** along with tooling to audit retrieval faithfulness and evidence consistency.

---

## Evaluation Pipeline

```mermaid
flowchart LR
    Q["Clinical Query"] --> R["Hybrid Retriever<br/>BM25 + MedCPT (RRF-2)"]
    R --> M["PubMed Metadata<br/>Alignment"]
    M --> G["Quantized Open LLM<br/>4-bit NF4, T = 0.0"]
    G --> E["Diagnostics & Metrics<br/>Accuracy • Macro-F1 • Faithfulness"]
```

---

## Current Scope

- [ ] **Deterministic Baselines:** Reproducible evaluation (`temperature = 0.0`, `seed = 42`) of 4-bit quantized 7B–8B open-weight models on **MIRAGE** (`PubMedQA*` and `BioASQ-Y/N`).
- [ ] **Hybrid Biomedical Retrieval:** Clean integration of `BM25 + MedCPT` using Reciprocal Rank Fusion (`RRF-2`) with PubMed PMID metadata extraction.
- [ ] **Failure-Mode Auditing:** Structured logging and manual audit exports for retrieval noise, entity misattribution, and conflicting-context sensitivity.
- [ ] **Verification Modules:** *(Under active private development — code and methodology will be released alongside the accompanying technical report/preprint.)*

---

## Repository Structure

```text
clinverify-rag/
├── configs/                 # YAML configs for model, retriever, and evaluation settings
├── data/
│   ├── raw/                 # MIRAGE & PubMedQA downloads (gitignored)
│   └── processed/           # Normalized JSONL splits with PMID metadata
├── src/
│   ├── retrieval/           # Hybrid BM25 + MedCPT (RRF-2) & PubMed metadata loaders
│   ├── generation/          # Deterministic 4-bit LLM runner & prompt templates
│   └── evaluation/          # Accuracy, Macro-F1, and stratified error-audit scripts
├── scripts/                 # Single-command baseline reproduction scripts
├── results/                 # Prediction logs, metrics, and summary tables
├── tests/                   # Unit tests for data loading and metric computation
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup
```bash
git clone [https://github.com/codealign8/clinverify-rag.git](https://github.com/codealign8/clinverify-rag.git)
cd clinverify-rag

conda create -n clinverify python=3.10 -y
conda activate clinverify
pip install -r requirements.txt
```

### 2. Hardware & Core Stack
- **Models:** Open-weight 7B–8B LLMs (`bitsandbytes` 4-bit NF4), `ncbi/MedCPT` encoders
- **Retrieval & Datasets:** `faiss-cpu`, `rank_bm25`, HuggingFace `datasets` (`qiaojin/PubMedQA`), **MIRAGE**
- **Compute Target:** Single 15–16 GB GPU (Google Colab T4 / Kaggle P100)

### 3. Run Baseline *(Upcoming)*
```bash
bash scripts/01_run_baseline.sh --config configs/baseline_medrag.yaml
```

---

## Benchmark Tracker

Evaluated under MIRAGE's **Zero-Shot Learning (ZSL)** and **Question-Only Retrieval (QOR)** protocols at `temperature = 0.0`.

| Configuration | Retriever | `PubMedQA*` Acc (↑) | `BioASQ-Y/N` Acc (↑) |
|---|---|---:|---:|
| Zero-Shot CoT (8B, 4-bit) | None | *In Progress* | *In Progress* |
| Hybrid RAG Baseline | BM25 + MedCPT (RRF-2) | *In Progress* | *In Progress* |
| Extended Verification *(TBA)* | *To be released with paper* | *Upcoming* | *Upcoming* |

---

## References

- **MIRAGE & MedRAG:** Xiong et al., *Benchmarking Retrieval-Augmented Generation for Medicine*, ACL 2024 Findings ([arXiv:2402.13178](https://arxiv.org/abs/2402.13178))
- **MedCPT:** Jin et al., *MedCPT: Contrastive Pre-trained Transformers with Large-scale PubMed Search Logs for Zero-shot Biomedical Information Retrieval*, Bioinformatics 2023 ([arXiv:2307.00589](https://arxiv.org/abs/2307.00589))
- **PubMedQA:** Jin et al., *PubMedQA: A Dataset for Biomedical Research Question Answering*, EMNLP 2019 ([HuggingFace Dataset](https://huggingface.co/datasets/qiaojin/PubMedQA))

---

## Citation

```bibtex
@misc{yadav2026clinverifyrag,
  author       = {Abhishek Yadav},
  title        = {ClinVerify-RAG: Reproducible Benchmarking and Failure Analysis for Clinical RAG},
  year         = {2026},
  howpublished = {\url{[https://github.com/codealign8/clinverify-rag](https://github.com/codealign8/clinverify-rag)}}
}
```

## License

Released under the [MIT License](LICENSE).
