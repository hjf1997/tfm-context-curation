"""Context curation (Section 3 of the paper).

1. Score. Every untrusted sample is predicted by the frozen model with K probe contexts. Each probe context
   holds m/2 trusted and m/2 untrusted samples drawn at random from the training data. The probability the
   model gives to the sample's own (untrusted) label is its support under that context. Scoring is
   cross-fitted: the untrusted samples are split into F folds, and the samples of one fold are scored only by
   probe contexts drawn from the trusted samples and the untrusted samples of the other folds, so no sample
   sits in a context that scores it. The score of a sample is the mean minus the standard deviation of its K
   supports (high only when the support is high and stable).
2. Cut. A cut c removes the c% lowest-scoring untrusted samples. If fewer samples remain than the context
   needs, the needed number of highest-scoring samples is kept instead.
3. Context. The curated context of size n holds n_T random trusted samples and n_U random samples drawn from
   the kept untrusted samples, with the class ratio of the (noisy) training data.

The cut is chosen per (pi, n) from a candidate grid by the mean ROC AUC on the noisy validation split over R
random draws (scripts/run_experiment.py).
"""
from typing import List, Tuple

import numpy as np

FOLD_SEED_OFFSET = 700001
PROBE_SEED_STEP = 100003
TRUSTED_DRAW_STEP = 7919


def context_counts(size: int, n_trusted: int, n_untrusted: int) -> Tuple[int, int]:
    """(trusted, untrusted) counts of a context of `size` samples at the observed class ratio."""
    n_t = int(round(size * n_trusted / (n_trusted + n_untrusted)))
    return n_t, size - n_t


def probe_contexts(X: np.ndarray, y: np.ndarray, K: int, size: int, trusted: int,
                   seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """K random contexts of `size` samples: size//2 trusted and the rest untrusted, each drawn without
    replacement."""
    rng = np.random.default_rng(seed)
    t_idx = np.where(y == trusted)[0]
    u_idx = np.where(y != trusted)[0]
    n_t = size // 2
    n_u = size - n_t
    out = []
    for _ in range(K):
        a = rng.choice(t_idx, size=min(n_t, len(t_idx)), replace=False)
        b = rng.choice(u_idx, size=min(n_u, len(u_idx)), replace=False)
        idx = np.concatenate([a, b])
        out.append((X[idx], y[idx]))
    return out


def crossfit_support(model, X: np.ndarray, y_noisy: np.ndarray, untrusted_idx: np.ndarray, trusted: int,
                     untrusted: int, K: int, probe_size: int, n_folds: int, seed: int, pi: float):
    """Support of every untrusted sample (rows of X[untrusted_idx]) under K probe contexts, cross-fitted over
    n_folds folds. Returns (support (n_untrusted, K), fold id per untrusted sample)."""
    n = len(untrusted_idx)
    rng = np.random.default_rng(seed + int(round(pi * 1000)) + FOLD_SEED_OFFSET)
    fold = np.empty(n, dtype=int)
    fold[rng.permutation(n)] = np.arange(n) % n_folds
    trusted_rows = np.where(y_noisy == trusted)[0]
    support = np.empty((n, K))
    for f in range(n_folds):
        in_f = fold == f
        pool = np.concatenate([trusted_rows, untrusted_idx[~in_f]])
        ctx = probe_contexts(X[pool], y_noisy[pool], K=K, size=probe_size, trusted=trusted,
                             seed=seed + PROBE_SEED_STEP * (f + 1))
        support[in_f] = model.support(ctx, X[untrusted_idx[in_f]], label=untrusted,
                                      desc=f"pi={pi:.2f} scoring fold {f + 1}/{n_folds}")
    return support, fold


def score(support: np.ndarray) -> np.ndarray:
    """Mean minus standard deviation of the K supports of each sample."""
    return support.mean(axis=1) - support.std(axis=1)


def kept_mask(scores: np.ndarray, cut: float, needed: int) -> np.ndarray:
    """Untrusted samples kept by cut c (score >= the c-th percentile), or the `needed` highest-scoring
    samples if the cut keeps fewer than `needed`."""
    kept = scores >= np.percentile(scores, cut)
    if kept.sum() >= needed:
        return kept
    keep = np.zeros(len(scores), dtype=bool)
    keep[np.argsort(-scores, kind="stable")[:needed]] = True
    return keep


def draw(candidates: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n candidates drawn without replacement (all of them if there are at most n)."""
    if len(candidates) <= n:
        return candidates.copy()
    return candidates[rng.choice(len(candidates), size=n, replace=False)]


def trusted_draw(n_trusted_pool: int, n: int, seed: int, r: int) -> np.ndarray:
    """Indices of the random trusted half of draw r, shared by the random, oracle and curated contexts."""
    rng = np.random.default_rng(seed + TRUSTED_DRAW_STEP * (r + 1))
    return rng.choice(n_trusted_pool, size=min(n, n_trusted_pool), replace=False)
