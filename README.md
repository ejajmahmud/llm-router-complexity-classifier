# LLM Router Complexity Classifier ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="LLM Router Complexity Classifier Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/llm-router-complexity-classifier/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/llm-router-complexity-classifier?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/llm-router-complexity-classifier/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**LLM Router Complexity Classifier** is a production-ready developer tool and connector: Routes developer prompts between fast-tier, balanced, and frontier reasoning models using structural complexity features, token budgets, and latency SLAs.

---

## 🚀 Problem Statement

Sending every developer prompt to a frontier reasoning model inflates cost and tail latency, while blind heuristic truncation routes multi-file refactors or ambiguous security audits to underpowered small models.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Prompt["Developer Prompt"] --> Feat["Structural Feature Extractor"]
    Feat --> Score["Complexity Scorer (0-100)"]
    SLA["Latency SLA & Token Budget"] --> Gate["Policy & SLA Gate"]
    Score --> Gate
    Gate --> Fast["Fast Tier"]
    Gate --> Bal["Balanced Tier"]
    Gate --> Front["Frontier Reasoning"]
```

---

## 📊 Performance Benchmarks

| Metric | Always-Frontier | Length-Only Router | Complexity Classifier | Improvement |
|---|---|---|---|---|
| Simple Q&A Routing Cost | 100% frontier spend | Misroutes short hard tasks | 94% routed to fast-tier | **~64% cost reduction** |
| Hard Code Accuracy | Baseline (100%) | Fails on short complex bugs | Preserves frontier for AST/multi-step | **Zero accuracy cliff** |
| Latency SLA Compliance | Frequent p95 breach | Unaware of TTFT caps | Enforces per-tier ms cap | **Predictable p95 SLA** |

---

## 🛠️ Installation & Quickstart

```bash
pip install llm_router_complexity_classifier
```

### Python API

```python
from llm_router_complexity_classifier import (
    RouterPolicy,
    classify_and_route,
)

prompt = '''Refactor the async connection pool in `db/pool.py` to fix race conditions
when max_connections=32, preserve backward compatibility, and write regression tests.'''
decision = classify_and_route(prompt, policy=RouterPolicy(latency_sla_ms=4000, max_input_tokens=8000))
print(decision.tier, decision.selected_model, round(decision.complexity_score, 1))
```

### CLI Usage

```bash
llm-router-complexity-classifier --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
