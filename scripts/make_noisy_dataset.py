"""Write a relabeled copy of a dataset (the label noise of the paper, as a standalone dataset).

The relabeling is exactly the one scripts/run_experiment.py applies in memory (curation/noise.py, same seeds):
trusted training and validation samples are relabeled as untrusted so that a share pi of the untrusted class
truly belongs to the trusted class; test labels stay clean. The copy is written to
data/<dataset>_<noise>_pi<pi>_seed<seed>/ with the usual files plus two columns in train.csv and val.csv:
clean_label (the original label) and relabeled (1 if the label was changed).

Example:
    python scripts/make_noisy_dataset.py --dataset bank_churn --pi 0.5 --seed 42
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from curation.data import DATA_DIR, LABEL_COL, load_dataset  # noqa: E402
from curation.noise import SCHEMES, fit_propensity, make_noisy_labels, n_relabel  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pi", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trusted-label", type=int, default=1, choices=[0, 1])
    ap.add_argument("--noise", default="logistic", choices=SCHEMES)
    ap.add_argument("--propensity-features", type=int, default=1, help="0 = all features")
    ap.add_argument("--propensity-g", type=float, default=1.0)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    trusted, untrusted = args.trusted_label, 1 - args.trusted_label
    data, features = load_dataset(args.dataset, args.data_dir)
    prop = None
    if args.noise == "logistic":
        prop = fit_propensity(data["train"].X, data["train"].y, data["val"].X, trusted,
                              args.propensity_features or None)
    nz = make_noisy_labels(data["train"].y, data["val"].y, args.pi, args.seed, trusted, untrusted, args.noise,
                           prop, args.propensity_g)

    src = Path(args.data_dir) / args.dataset
    out = Path(args.out) if args.out else Path(args.data_dir) / f"{args.dataset}_{args.noise}_pi{args.pi:g}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    for split, key in (("train", "train"), ("val", "val")):
        df = pd.read_csv(src / f"{split}.csv")
        noisy = nz[f"y_{key}"]
        assert np.array_equal(df[LABEL_COL].values, data[split].y)
        df.insert(df.columns.get_loc(LABEL_COL) + 1, "clean_label", df[LABEL_COL].values)
        df["relabeled"] = (noisy != df["clean_label"].values).astype(int)
        df[LABEL_COL] = noisy
        df.to_csv(out / f"{split}.csv", index=False)
    shutil.copy(src / "test.csv", out / "test.csv")
    shutil.copy(src / "features.csv", out / "features.csv")
    info = {
        "source_dataset": args.dataset, "noise": args.noise, "pi": args.pi, "seed": args.seed,
        "trusted_label": trusted, "untrusted_label": untrusted,
        "relabeled_train": int(len(nz["relabeled_train"])), "relabeled_val": int(len(nz["relabeled_val"])),
        "expected_train": n_relabel(args.pi, int((data["train"].y == untrusted).sum())),
        "relabeling_features": [features[j] for j in prop.feature_idx] if prop is not None else None,
        "offsets": {"train": nz["offset_train"], "val": nz["offset_val"]},
        "note": "train/val label = noisy label; clean_label = original label; test labels are clean",
    }
    (out / "noise.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
