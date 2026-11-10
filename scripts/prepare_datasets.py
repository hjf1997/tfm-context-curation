"""Download the five public finance datasets from OpenML and write data/<name>/.

Per dataset: all features are kept (no selection); the smaller class becomes label 0 and the larger class
label 1 (the trusted class in the paper); the three largest datasets are reduced to a stratified random subset
of 25,000 samples; the samples are split 64/16/20 into train/val/test, stratified by label, with seed 42.
Each folder gets train.csv, val.csv, test.csv (columns sample_id, <features...>, label), features.csv and
manifest.json (source, class mapping, split sizes and sha256 of the three split files).

The output is deterministic: data/SHA256SUMS lists the expected file hashes (check with --verify).

Usage:
    python scripts/prepare_datasets.py                    # all five datasets (needs internet)
    python scripts/prepare_datasets.py --datasets bank_churn,credit_default
    python scripts/prepare_datasets.py --verify           # compare data/ with data/SHA256SUMS
"""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from curation.data import DATA_DIR, ID_COL, LABEL_COL, SPLITS  # noqa: E402

logger = logging.getLogger("prepare_datasets")

# name -> OpenML data id, expected number of rows (guards against id drift) and loading options
DATASETS = {
    "bank_churn": {"data_id": 46911, "expected_rows": 10000, "title": "Bank customer churn"},
    "credit_default": {"data_id": 42477, "expected_rows": 30000, "title": "Default of credit card clients"},
    "santander": {"data_id": 42395, "expected_rows": 200000, "parquet": True, "target": "target",
                  "drop_columns": ["ID_code"], "max_rows": 25000, "title": "Santander customer transactions"},
    "bnp_cardif": {"data_id": 46856, "expected_rows": 114321, "parquet": True, "target": "target",
                   "drop_columns": ["ID"], "max_rows": 25000, "title": "BNP Paribas Cardif claims"},
    "home_credit": {"data_id": 45567, "expected_rows": 307511, "parquet": True, "target": "TARGET",
                    "drop_columns": ["SK_ID_CURR"], "max_rows": 25000,
                    "title": "Home Credit default risk (main application table)"},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(spec):
    if spec.get("parquet"):
        # Large OpenML ARFF downloads can fail their checksum; OpenML's parquet copy is read instead.
        import urllib.request
        desc = json.load(urllib.request.urlopen(
            f"https://www.openml.org/api/v1/json/data/{spec['data_id']}", timeout=60))["data_set_description"]
        frame = pd.read_parquet(desc["parquet_url"])
        y = frame.pop(spec["target"])
        return frame, y
    from sklearn.datasets import fetch_openml
    return fetch_openml(data_id=spec["data_id"], as_frame=True, return_X_y=True)


def prepare(name, spec, out_root: Path, train_frac=0.64, val_frac=0.16, seed=42):
    logger.info("fetching %s (OpenML %d)", name, spec["data_id"])
    X, y = fetch(spec)
    if len(X) != spec["expected_rows"]:
        raise ValueError(f"{name}: got {len(X)} rows, expected {spec['expected_rows']}")
    if spec.get("drop_columns"):
        X = X.drop(columns=spec["drop_columns"])
    if spec.get("max_rows") and len(X) > spec["max_rows"]:
        keep, _ = train_test_split(np.arange(len(X)), train_size=spec["max_rows"], stratify=y.astype(str),
                                   random_state=seed)
        keep = np.sort(keep)
        X, y = X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True)
    counts = y.value_counts()
    minority = counts.idxmin()
    label = np.where(y.astype(str) == str(minority), 0, 1)

    df = X.copy()
    df.insert(0, ID_COL, [f"{name}_{i:06d}" for i in range(len(df))])
    df[LABEL_COL] = label
    train, rest = train_test_split(df, train_size=train_frac, stratify=df[LABEL_COL], random_state=seed)
    val, test = train_test_split(rest, train_size=val_frac / (1.0 - train_frac), stratify=rest[LABEL_COL],
                                 random_state=seed)
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    for split, part in zip(SPLITS, (train, val, test)):
        part.to_csv(out / f"{split}.csv", index=False)
    pd.DataFrame({"feature": [c for c in df.columns if c not in (ID_COL, LABEL_COL)]}) \
        .to_csv(out / "features.csv", index=False)
    manifest = {
        "name": name, "title": spec["title"],
        "source": {"repository": "OpenML", "data_id": spec["data_id"], "url":
                   f"https://www.openml.org/d/{spec['data_id']}", "dropped_columns": spec.get("drop_columns", []),
                   "stratified_subset": {"rows": spec["max_rows"], "seed": seed} if spec.get("max_rows") else None},
        "class_mapping": {"label_0": str(minority), "label_1": [str(v) for v in counts.index if str(v) != str(minority)],
                          "rule": "smaller class -> label 0, larger class -> label 1"},
        "n_features": int(X.shape[1]),
        "splits": {"rule": "stratified 64/16/20 train/val/test", "seed": seed,
                   "n_train": len(train), "n_val": len(val), "n_test": len(test),
                   "train_label0": int((train[LABEL_COL] == 0).sum()),
                   "train_label1": int((train[LABEL_COL] == 1).sum())},
        "sha256": {f"{s}.csv": sha256(out / f"{s}.csv") for s in SPLITS},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("%s: %d samples, %d features, label 0 = %r (%.1f%%) -> %s", name, len(df), X.shape[1], minority,
                100 * (label == 0).mean(), out)


def verify(data_dir: Path) -> bool:
    ok = True
    for line in (data_dir / "SHA256SUMS").read_text().split("\n"):
        if not line.strip():
            continue
        digest, rel = line.split()
        path = data_dir / rel
        good = path.exists() and sha256(path) == digest
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} {rel}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--out", default=str(DATA_DIR))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.verify:
        sys.exit(0 if verify(Path(args.out)) else 1)
    for name in args.datasets.split(","):
        prepare(name, DATASETS[name], Path(args.out))


if __name__ == "__main__":
    main()
