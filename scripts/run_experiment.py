"""One experiment run: one model, one dataset, one noise seed, all noise rates and context sizes.

For each noise rate pi:
  1. Relabel trusted training (and validation) samples as untrusted (curation/noise.py). Test labels stay clean.
  2. Score every untrusted training sample with K cross-fitted probe contexts (curation/curation.py).
  3. For each context size n and each of R paired draws r, evaluate three kinds of context. All three share
     the same n_T random trusted samples (seeded by draw r) and differ only in their n_U untrusted samples:
       random   n_U samples drawn at random from all untrusted samples
       oracle   n_U samples drawn at random from the untrusted samples that were not relabeled (uses the
                ground truth; an idealized reference, not a method)
       curated  n_U samples drawn at random from the samples kept by each candidate cut
     Each context is evaluated on the validation split (against clean and noisy labels) and the test split.
  4. Choose the cut per (pi, n) by the mean ROC AUC on the NOISY validation labels over the R draws. Clean
     validation labels and test labels are never used for selection.

Outputs (in --out, default results/runs/<model>_<dataset>_seed<seed>/):
  results.csv          one row per (pi, n, arm, cut, draw) with validation and test metrics
  cut_selection.csv    the cut chosen per (pi, n) and the mean test ROC AUC of the three contexts
  scores_pi<pi>.csv    per untrusted training sample: fold, mean and sd of its supports, score, relabeled flag
  relabeled_pi<pi>.csv ids of the relabeled training and validation samples
  manifest.json        command, settings, package versions, checkpoint and data sha256

Paper setting (the defaults): --trusted-label 1 --noise logistic --propensity-features 1 --pi 0.5,0.7
--sizes 100,300,500,1000 --cuts 30,50,70,90 --draws 2 --K 20 --probe-size 200 --folds 2, seeds 42/43/44.

Example:
    python scripts/run_experiment.py --dataset bank_churn --model tabicl --seed 42
"""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from curation import ROOT  # noqa: E402
from curation.curation import (context_counts, crossfit_support, draw, kept_mask, score,  # noqa: E402
                               trusted_draw)
from curation.data import DATA_DIR, SPLITS, load_dataset  # noqa: E402
from curation.metrics import compute_metrics  # noqa: E402
from curation.models import FAMILIES, FrozenTFM  # noqa: E402
from curation.noise import SCHEMES, fit_propensity, make_noisy_labels  # noqa: E402

logger = logging.getLogger("run_experiment")


def floats(s):
    return [float(x) for x in s.split(",")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate(model, X_ctx, y_ctx, data, y_val_noisy):
    """Validation (clean and noisy labels) and test metrics of one context."""
    val = model.predict_proba(X_ctx, y_ctx, data["val"].X)
    test = model.predict_proba(X_ctx, y_ctx, data["test"].X)
    m_val, m_noisy, m_test = (compute_metrics(data["val"].y, val), compute_metrics(y_val_noisy, val),
                              compute_metrics(data["test"].y, test))
    row = {f"val_{k}": v for k, v in m_val.items()}
    row.update(val_roc_auc_noisy=m_noisy["roc_auc"], val_pr_auc_noisy=m_noisy["pr_auc"])
    row.update({f"test_{k}": v for k, v in m_test.items()})
    return row


def select_cuts(res: pd.DataFrame) -> pd.DataFrame:
    """Per (pi, n): the cut with the highest mean noisy-validation ROC AUC over the draws (ties: smallest cut),
    with the mean test ROC AUC of the curated context at that cut and of the random and oracle contexts."""
    rows = []
    ref = res[res.arm != "curated"].groupby(["pi", "size", "arm"]).test_roc_auc.mean()
    cur = res[res.arm == "curated"].groupby(["pi", "size", "cut"])[["val_roc_auc_noisy", "test_roc_auc"]].mean()
    for (pi, n), g in cur.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        c = g.val_roc_auc_noisy.idxmax()
        rows.append({"pi": pi, "size": n, "cut": c, "val_roc_auc_noisy": g.val_roc_auc_noisy[c],
                     "test_roc_auc_curated": g.test_roc_auc[c], "test_roc_auc_random": ref[(pi, n, "random")],
                     "test_roc_auc_oracle": ref[(pi, n, "oracle")]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="folder name under data/")
    ap.add_argument("--model", default="tabicl", choices=FAMILIES)
    ap.add_argument("--checkpoint", default=None, help="default: checkpoints/<model's paper checkpoint>")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--seed", type=int, default=42, help="noise seed (paper: 42, 43, 44)")
    ap.add_argument("--pi", default="0.5,0.7", help="noise rates: share of the untrusted class that is truly trusted")
    ap.add_argument("--sizes", default="100,300,500,1000", help="context sizes n")
    ap.add_argument("--cuts", default="30,50,70,90", help="candidate cuts (%% of untrusted samples removed)")
    ap.add_argument("--draws", type=int, default=2, help="paired random draws R per context")
    ap.add_argument("--K", type=int, default=20, help="probe contexts per fold")
    ap.add_argument("--probe-size", type=int, default=200, help="samples per probe context (half trusted)")
    ap.add_argument("--folds", type=int, default=2, help="cross-fitting folds (>= 2)")
    ap.add_argument("--trusted-label", type=int, default=1, choices=[0, 1],
                    help="label whose samples are trusted (paper: 1, the larger class)")
    ap.add_argument("--noise", default="logistic", choices=SCHEMES)
    ap.add_argument("--propensity-features", type=int, default=1,
                    help="logistic noise: number of features the relabeling depends on (paper: 1; 0 = all)")
    ap.add_argument("--propensity-g", type=float, default=1.0)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.folds < 2:
        raise SystemExit("--folds must be >= 2")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    pis, sizes, cuts = floats(args.pi), [int(x) for x in args.sizes.split(",")], floats(args.cuts)
    trusted, untrusted = args.trusted_label, 1 - args.trusted_label
    out = Path(args.out) if args.out else ROOT / "results" / "runs" / f"{args.model}_{args.dataset}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    data, features = load_dataset(args.dataset, args.data_dir)
    tr = data["train"]
    model = FrozenTFM(args.model, args.checkpoint, args.device)
    logger.info("%s: train %d, val %d, test %d samples, %d features; %s on %s", args.dataset, len(tr.y),
                len(data["val"].y), len(data["test"].y), len(features), args.model, model.device)

    prop = None
    if args.noise == "logistic":
        prop = fit_propensity(tr.X, tr.y, data["val"].X, trusted, args.propensity_features or None)
        logger.info("relabeling depends on: %s", [features[j] for j in prop.feature_idx][:10])

    rows, offsets = [], {}
    for pi in pis:
        nz = make_noisy_labels(tr.y, data["val"].y, pi, args.seed, trusted, untrusted, args.noise, prop,
                               args.propensity_g)
        offsets[f"{pi:g}"] = {"train": nz["offset_train"], "val": nz["offset_val"]}
        y = nz["y_train"]
        pd.concat([pd.DataFrame({"sample_id": tr.ids[nz["relabeled_train"]], "split": "train"}),
                   pd.DataFrame({"sample_id": data["val"].ids[nz["relabeled_val"]], "split": "val"})]) \
            .to_csv(out / f"relabeled_pi{pi:.2f}.csv", index=False)

        t_rows, u_rows = np.where(y == trusted)[0], np.where(y == untrusted)[0]
        relabeled = np.isin(u_rows, nz["relabeled_train"])     # per untrusted sample (ground truth)
        logger.info("pi=%.2f: %d samples relabeled; untrusted class %d (%.1f%% relabeled), trusted class %d",
                    pi, len(nz["relabeled_train"]), len(u_rows), 100 * relabeled.mean(), len(t_rows))

        support, fold = crossfit_support(model, tr.X, y, u_rows, trusted, untrusted, args.K, args.probe_size,
                                         args.folds, args.seed, pi)
        sc = score(support)
        pd.DataFrame({"sample_id": tr.ids[u_rows], "fold": fold, "support_mean": support.mean(axis=1),
                      "support_sd": support.std(axis=1), "score": sc, "relabeled": relabeled}) \
            .to_csv(out / f"scores_pi{pi:.2f}.csv", index=False)

        X_t, y_t, X_u, y_u = tr.X[t_rows], y[t_rows], tr.X[u_rows], y[u_rows]
        clean_u = np.where(~relabeled)[0]
        for n in sizes:
            n_t, n_u = context_counts(n, len(t_rows), len(u_rows))
            logger.info("pi=%.2f n=%d: %d trusted + %d untrusted per context", pi, n, n_t, n_u)
            for r in range(args.draws):
                t_sel = trusted_draw(len(t_rows), n_t, args.seed, r)
                rng = np.random.default_rng(args.seed + r)          # random, then oracle (one stream)
                arms = [("random", np.nan, draw(np.arange(len(u_rows)), n_u, rng)),
                        ("oracle", np.nan, draw(clean_u, n_u, rng))]
                for c in cuts:
                    cand = np.where(kept_mask(sc, c, n_u))[0]
                    arms.append(("curated", c, draw(cand, n_u, np.random.default_rng(args.seed + r))))
                for arm, c, u_sel in arms:
                    X_ctx = np.vstack([X_t[t_sel], X_u[u_sel]])
                    y_ctx = np.concatenate([y_t[t_sel], y_u[u_sel]])
                    row = {"pi": pi, "size": n, "arm": arm, "cut": c, "draw": r + 1, "n_trusted": len(t_sel),
                           "n_untrusted": len(u_sel), "n_relabeled_in_context": int(relabeled[u_sel].sum())}
                    row.update(evaluate(model, X_ctx, y_ctx, data, nz["y_val"]))
                    rows.append(row)
                    logger.info("  %-7s cut %-4s draw %d: noisy-val ROC AUC %.4f, test ROC AUC %.4f", arm,
                                "-" if np.isnan(c) else f"{c:g}", r + 1, row["val_roc_auc_noisy"], row["test_roc_auc"])

    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    sel = select_cuts(res)
    sel.to_csv(out / "cut_selection.csv", index=False)
    for _, s in sel.iterrows():
        logger.info("pi=%.2f n=%d: cut %g -> test ROC AUC curated %.4f, random %.4f, oracle %.4f", s.pi, s["size"],
                    s.cut, s.test_roc_auc_curated, s.test_roc_auc_random, s.test_roc_auc_oracle)

    def version(p):
        try:
            return importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            return None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    folder = Path(args.data_dir) / args.dataset
    recorded = dict(vars(args))
    for k in ("data_dir", "out"):            # paths inside the repo are recorded relative to it
        if recorded[k]:
            try:
                recorded[k] = str(Path(recorded[k]).resolve().relative_to(ROOT))
            except ValueError:
                recorded[k] = "<outside repo>"
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(["python", "scripts/run_experiment.py", *sys.argv[1:]]),
        "args": recorded,
        "git_commit": commit or None,
        "python": platform.python_version(), "platform": platform.platform(), "device": model.device,
        "packages": {p: version(p) for p in ["torch", "tabicl", "tabpfn", "numpy", "pandas", "scikit-learn"]},
        "checkpoint": Path(model.checkpoint).name, "checkpoint_sha256": sha256(model.checkpoint),
        "data_sha256": {f"{s}.csv": sha256(folder / f"{s}.csv") for s in SPLITS},
        "relabeling_features": [features[j] for j in prop.feature_idx] if prop is not None else None,
        "relabeling_offsets": offsets,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
