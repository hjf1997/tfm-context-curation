"""Load a prepared dataset folder.

A dataset folder (written by scripts/prepare_datasets.py) holds train.csv, val.csv and test.csv, each with
the columns sample_id, <features...>, label, and features.csv listing the feature columns. All features are
used. Non-numeric columns are ordinal-encoded with codes fit on the training split only (categories sorted
as strings); categories unseen in training and missing categories map to -1. Numeric missing values stay NaN,
because both models handle them. Every split is returned as float64.
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from . import ROOT

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
ID_COL, LABEL_COL = "sample_id", "label"
SPLITS = ("train", "val", "test")
UNSEEN_CODE = -1


@dataclass
class Split:
    X: np.ndarray      # (n, d) float64
    y: np.ndarray      # (n,) int labels 0/1
    ids: np.ndarray    # (n,) sample ids (str)


def fit_ordinal_encoding(X_train: pd.DataFrame) -> Dict[str, Dict]:
    """{column: {category: code}} for every non-numeric column, from the training split only."""
    enc = {}
    for col in X_train.columns:
        if not is_numeric_dtype(X_train[col]):
            cats = sorted(X_train[col].dropna().unique(), key=str)
            enc[col] = {c: i for i, c in enumerate(cats)}
    return enc


def apply_ordinal_encoding(X: pd.DataFrame, enc: Dict[str, Dict]) -> pd.DataFrame:
    for col, mapping in enc.items():
        X[col] = X[col].map(mapping).fillna(UNSEEN_CODE)
    return X.astype(np.float64)


def load_dataset(name: str, data_dir: Path = DATA_DIR) -> Tuple[Dict[str, Split], List[str]]:
    """Returns ({'train': Split, 'val': Split, 'test': Split}, feature names)."""
    folder = Path(data_dir) / name
    if not (folder / "features.csv").exists():
        raise FileNotFoundError(f"{folder} not found: download the datasets first with "
                                "python scripts/prepare_datasets.py")
    features = pd.read_csv(folder / "features.csv")["feature"].tolist()
    frames = {s: pd.read_csv(folder / f"{s}.csv") for s in SPLITS}
    enc = fit_ordinal_encoding(frames["train"][features])
    if enc:
        logger.info("%s: ordinal-encoding %d non-numeric column(s)", name, len(enc))
    out = {}
    for s, df in frames.items():
        X = apply_ordinal_encoding(df[features].copy(), enc)
        out[s] = Split(X.values, df[LABEL_COL].values, df[ID_COL].astype(str).values)
    return out, features
