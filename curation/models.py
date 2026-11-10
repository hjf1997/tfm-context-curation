"""Frozen tabular foundation models (no training, no fine-tuning).

TabICL (pip tabicl==2.2.0, checkpoint tabicl-classifier-v2-20260212.ckpt) and TabPFN v2 (pip tabpfn==2.2.1,
checkpoint tabpfn-v2-classifier.ckpt, the vanilla v2 classifier). Both use 8 ensemble members, softmax
temperature 0.9 and random_state 42, and cache the context once per fit (TabICL kv_cache, TabPFN
fit_with_cache). TabICL keeps its default use_amp="auto" (half precision on large inputs), as in the paper.

Each prediction fits a fresh classifier on one context and predicts the query samples in chunks.
Everything runs in-process on one device (cuda > mps > cpu).
"""
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from . import ROOT

FAMILIES = ("tabicl", "tabpfn")
CHECKPOINTS = {
    "tabicl": ROOT / "checkpoints" / "tabicl-classifier-v2-20260212.ckpt",
    "tabpfn": ROOT / "checkpoints" / "tabpfn-v2-classifier.ckpt",
}

# Query chunk sizes (as in the paper runs; chunking only bounds memory). TabICL: a memory estimate profiled
# for a 16 GB GPU; TabPFN: fixed 1000 rows.
_ROW_COEFS = (-2.07e-05, 2.27e-04, 5.37e-03)
_ROW_INTERCEPT = 138.54  # MB
TABPFN_QUERY_CHUNK = 1000


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def tabicl_query_chunk(n_context: int, n_features: int, n_estimators: int,
                       gpu_memory_mb: float = 16384.0, safety_factor: float = 0.7) -> int:
    available = gpu_memory_mb * safety_factor
    c0, c1, c2 = _ROW_COEFS
    rhs = available - c1 * n_features - _ROW_INTERCEPT
    per_sample_cost = (c0 + c2 * n_features) * n_estimators
    max_query = int(rhs / per_sample_cost) - n_context
    return max(100, min(max_query, 50000))


class FrozenTFM:
    def __init__(self, family: str = "tabicl", checkpoint: Optional[str] = None, device: Optional[str] = None,
                 n_estimators: int = 8, softmax_temperature: float = 0.9, random_state: int = 42):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        self.family = family
        self.checkpoint = str(checkpoint or CHECKPOINTS[family])
        if not Path(self.checkpoint).exists():
            raise FileNotFoundError(f"checkpoint not found: {self.checkpoint} (download it with bash scripts/download_checkpoints.sh)")
        self.device = device or default_device()
        self.n_estimators = n_estimators
        if family == "tabicl":
            self.kwargs = dict(n_estimators=n_estimators, batch_size=8, softmax_temperature=softmax_temperature,
                               kv_cache=True, random_state=random_state, verbose=False, model_path=self.checkpoint)
        else:
            # Inputs are already float64 (data.py), so no column is declared categorical.
            self.kwargs = dict(n_estimators=n_estimators, softmax_temperature=softmax_temperature,
                               random_state=random_state, fit_mode="fit_with_cache", memory_saving_mode="auto",
                               ignore_pretraining_limits=True, categorical_features_indices=[],
                               model_path=self.checkpoint)

    def _classifier(self):
        if self.family == "tabicl":
            from tabicl import TabICLClassifier
            return TabICLClassifier(device=self.device, **self.kwargs)
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(device=self.device, **self.kwargs)

    def _chunk(self, n_context: int, n_features: int) -> int:
        if self.family == "tabicl":
            return tabicl_query_chunk(n_context, n_features, self.n_estimators)
        return TABPFN_QUERY_CHUNK

    def _release_cache(self):
        if str(self.device).startswith("mps"):
            import torch
            torch.mps.empty_cache()

    def _fit_predict(self, X_ctx, y_ctx, X_query):
        clf = self._classifier()
        clf.fit(X_ctx, y_ctx)
        chunk = self._chunk(len(X_ctx), X_ctx.shape[1])
        proba = np.vstack([clf.predict_proba(X_query[i:i + chunk]) for i in range(0, len(X_query), chunk)])
        classes = np.asarray(clf.classes_)
        del clf
        self._release_cache()
        return proba, classes

    def predict_proba(self, X_ctx: np.ndarray, y_ctx: np.ndarray, X_query: np.ndarray) -> np.ndarray:
        """(n_query, 2) class probabilities, columns in label order (0, 1)."""
        return self._fit_predict(X_ctx, y_ctx, X_query)[0]

    def support(self, contexts: List[Tuple[np.ndarray, np.ndarray]], X_query: np.ndarray, label: int,
                desc: str = "probe contexts") -> np.ndarray:
        """(n_query, K): probability of `label` for every query sample under each of the K contexts."""
        out = np.zeros((len(X_query), len(contexts)))
        for k in tqdm(range(len(contexts)), desc=desc, unit="context"):
            proba, classes = self._fit_predict(*contexts[k], X_query)
            out[:, k] = proba[:, int(np.flatnonzero(classes == label)[0])]
        return out
