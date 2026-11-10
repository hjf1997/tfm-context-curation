"""Simulated one-sided label noise: some samples of the trusted class are relabeled as untrusted.

The trusted class keeps correct labels. The untrusted class receives relabeled trusted samples, so that a
share pi of the untrusted class truly belongs to the trusted class:

    n_relabel = round(pi * n_untrusted / (1 - pi)),   n_untrusted = untrusted samples before relabeling.

Two schemes choose WHICH trusted samples are relabeled:

  logistic (paper)  Feature-dependent (selected at random, SAR), the single-feature scheme S1 of
                    Teisseyre et al. (2024, "Verifying the Selected Completely at Random Assumption in
                    Positive-Unlabeled Learning"). The k features (paper: k = 1) with the highest univariate
                    ROC AUC on the clean training labels feed a logistic regression fit on the clean labels;
                    s(x) is its log-odds of the trusted class. A trusted sample keeps its label with
                    probability e(x) = sigmoid(g * s(x) + a), so it is relabeled with weight 1 - e(x). The
                    offset a is solved by bisection so that the expected number of relabeled samples equals
                    n_relabel. Exactly n_relabel samples are then drawn without replacement, with probability
                    proportional to 1 - e(x). Samples that look least like the trusted class are relabeled
                    most often.
  random            Uniform (selected completely at random, SCAR): every trusted sample is equally likely.

The training and validation splits are relabeled independently with the same rule (the validation split
gets its own offset a and seed). The test split is never relabeled.
"""
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

SCHEMES = ("logistic", "random")
VAL_SEED_OFFSET = 500009


def n_relabel(pi: float, n_untrusted: int) -> int:
    return int(round(pi * n_untrusted / (1.0 - pi)))


@dataclass
class Propensity:
    """Log-odds s(x) of the trusted class from a logistic regression on the clean training labels."""
    s_train: np.ndarray
    s_val: np.ndarray
    feature_idx: np.ndarray
    feature_auc: np.ndarray


def fit_propensity(X_train, y_train, X_val, trusted: int, n_features: Optional[int] = 1) -> Propensity:
    """n_features = k uses the k features with the highest univariate ROC AUC (max(AUC, 1 - AUC), median
    imputation) on the clean training labels; None uses all features. Median imputation and standardization
    precede the logistic regression. Training samples are scored in-sample."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    target = (np.asarray(y_train) == trusted).astype(int)
    Xi = SimpleImputer(strategy="median").fit_transform(X_train)
    auc = np.array([roc_auc_score(target, Xi[:, j]) if np.ptp(Xi[:, j]) > 0 else 0.5 for j in range(Xi.shape[1])])
    auc = np.maximum(auc, 1 - auc)
    cols = np.arange(X_train.shape[1]) if n_features is None else np.argsort(-auc, kind="stable")[:n_features]
    with warnings.catch_warnings():   # scikit-learn 1.6 passes a solver option newer SciPy no longer knows
        warnings.filterwarnings("ignore", message="Unknown solver options")
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(max_iter=5000)).fit(X_train[:, cols], target)
    return Propensity(lr.decision_function(X_train[:, cols]), lr.decision_function(X_val[:, cols]), cols, auc[cols])


def relabel_weights(s, y, pi: float, trusted: int, untrusted: int, g: float = 1.0):
    """Weight 1 - sigmoid(g * s + a) for trusted samples (0 elsewhere), with the offset a solved so the
    expected number of relabeled samples equals n_relabel. Returns (weights, a)."""
    y = np.asarray(y)
    tr = y == trusted
    n = n_relabel(pi, int((y == untrusted).sum()))
    st = s[tr]
    expected = lambda a: (1.0 - 1.0 / (1.0 + np.exp(-(g * st + a)))).sum()
    lo, hi = -60.0, 60.0                       # expected() decreases in a
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if expected(mid) > n else (lo, mid)
    a = 0.5 * (lo + hi)
    w = np.zeros(len(y))
    w[tr] = np.clip(1.0 - 1.0 / (1.0 + np.exp(-(g * st + a))), 1e-12, 1.0)
    return w, a


def relabel(y, pi: float, trusted: int, untrusted: int, rng: np.random.Generator, weights=None):
    """Relabel n_relabel trusted samples as untrusted, drawn without replacement (uniformly, or
    proportionally to `weights`). Returns (noisy labels, sorted indices of the relabeled samples)."""
    y = np.asarray(y)
    if pi <= 0:
        return y.copy(), np.array([], dtype=int)
    t_idx = np.where(y == trusted)[0]
    n = n_relabel(pi, int((y == untrusted).sum()))
    if n > len(t_idx):
        raise ValueError(f"pi={pi} needs {n} relabeled samples but the trusted class has only {len(t_idx)}")
    if weights is None:
        chosen = rng.choice(t_idx, size=n, replace=False)
    else:
        w = np.asarray(weights, dtype=float)[t_idx]
        chosen = rng.choice(t_idx, size=n, replace=False, p=w / w.sum())
    y_noisy = y.copy()
    y_noisy[chosen] = untrusted
    return y_noisy, np.sort(chosen)


def noise_seed(seed: int, pi: float) -> int:
    """Seed of the training-split draw for (seed, pi); the validation draw adds VAL_SEED_OFFSET."""
    return seed + int(round(pi * 1000))


def make_noisy_labels(y_train, y_val, pi: float, seed: int, trusted: int, untrusted: int,
                      scheme: str = "logistic", propensity: Optional[Propensity] = None, g: float = 1.0):
    """Noisy training and validation labels for one (pi, seed). `propensity` is required for the logistic
    scheme (fit it once per dataset with fit_propensity; it does not depend on pi or seed).
    Returns dict(y_train, relabeled_train, y_val, relabeled_val, offset_train, offset_val)."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    w_train = w_val = None
    a_train = a_val = None
    if scheme == "logistic":
        w_train, a_train = relabel_weights(propensity.s_train, y_train, pi, trusted, untrusted, g)
        w_val, a_val = relabel_weights(propensity.s_val, y_val, pi, trusted, untrusted, g)
    y_tr, idx_tr = relabel(y_train, pi, trusted, untrusted, np.random.default_rng(noise_seed(seed, pi)), w_train)
    y_va, idx_va = relabel(y_val, pi, trusted, untrusted,
                           np.random.default_rng(noise_seed(seed, pi) + VAL_SEED_OFFSET), w_val)
    return dict(y_train=y_tr, relabeled_train=idx_tr, y_val=y_va, relabeled_val=idx_va,
                offset_train=a_train, offset_val=a_val)
