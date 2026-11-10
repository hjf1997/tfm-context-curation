"""Context curation for frozen tabular foundation models under one-sided label noise.

Modules:
    data      load a prepared dataset folder (data/<name>/) as float arrays
    noise     simulate one-sided label noise (relabel trusted samples as untrusted)
    models    frozen TabICL / TabPFN: predictions and per-sample support
    curation  probe contexts, cross-fitted support, score, cut, curated context
    metrics   ROC AUC, PR AUC and accuracies of one prediction
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
