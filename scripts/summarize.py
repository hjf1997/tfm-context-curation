"""Aggregate experiment runs into the paper's results: per-setting summary, tables, headline numbers, figure.

Input: run folders named <model>_<dataset>_seed<seed> (written by run_experiment.py), e.g. results/paper/.
Definitions (as in the paper):
  - per (model, dataset, pi, n, seed): each context's metric is the mean over the R paired draws; the
    curated context uses the cut chosen on the noisy validation split (cut_selection.csv);
  - per setting (model, dataset, pi, n): mean and sample sd over seeds; gain = mean over seeds of the paired
    difference to the random context of the same seed;
  - smallest matching context: the smallest curated n whose mean ROC AUC >= the random context's at n=1000.

Outputs (in --out, default results/summary/):
  per_seed.csv, summary.csv, headline.json, tables.md, fig_roc_vs_size_<model>.{pdf,png,csv}

Example:
    python scripts/summarize.py results/paper
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS = ["test_roc_auc", "test_pr_auc", "test_balanced_accuracy", "test_accuracy"]
ARMS = ("random", "curated", "oracle")
SIZES = [100, 300, 500, 1000]
DATASETS = {"bank_churn": "Bank Churn", "credit_default": "Credit Default", "santander": "Santander",
            "bnp_cardif": "BNP Cardif", "home_credit": "Home Credit"}
MODELS = {"tabicl": "TabICL", "tabpfn": "TabPFN"}
RUN_DIR = re.compile(r"^(tabicl|tabpfn)_(.+)_seed(\d+)$")


def per_seed(root: Path, pis) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and RUN_DIR.match(p.name)):
        model, dataset, seed = RUN_DIR.match(d.name).groups()
        res, sel = pd.read_csv(d / "results.csv"), pd.read_csv(d / "cut_selection.csv")
        parts = [res[res.arm != "curated"]]
        for _, s in sel.iterrows():
            parts.append(res[(res.arm == "curated") & (res.pi == s.pi) & (res["size"] == s["size"]) & (res.cut == s.cut)])
        g = pd.concat(parts).groupby(["pi", "size", "arm"])[METRICS].mean().reset_index()
        g.insert(0, "seed", int(seed)); g.insert(0, "dataset", dataset); g.insert(0, "model", model)
        rows.append(g)
    ps = pd.concat(rows)
    ps = ps[ps.pi.round(3).isin([round(p, 3) for p in pis])]
    n = ps.groupby(["model", "dataset", "pi", "size", "arm"]).seed.nunique()
    if n.nunique() != 1:
        print("warning: unequal number of seeds per setting:", n.value_counts().to_dict(), file=sys.stderr)
    return ps.sort_values(["model", "dataset", "pi", "size", "arm", "seed"]).reset_index(drop=True)


def summary(ps: pd.DataFrame) -> pd.DataFrame:
    wide = ps.pivot_table(index=["model", "dataset", "pi", "size", "seed"], columns="arm", values=METRICS)
    out = []
    for k, g in wide.groupby(level=["model", "dataset", "pi", "size"]):
        row = dict(zip(["model", "dataset", "pi", "size"], k))
        for met in METRICS:
            for arm in ARMS:
                row[f"{met}_{arm}_mean"] = g[(met, arm)].mean()
                row[f"{met}_{arm}_sd"] = g[(met, arm)].std(ddof=1)
            for arm in ("curated", "oracle"):
                d = g[(met, arm)] - g[(met, "random")]
                row[f"{met}_{arm}_gain"] = d.mean()
                row[f"{met}_{arm}_pos"] = int((d > 0).sum())
        row["n_seeds"] = len(g)
        out.append(row)
    return pd.DataFrame(out)


def smallest_match(s: pd.DataFrame) -> dict:
    """{(dataset, pi): smallest curated n reaching the random context's ROC AUC at n=1000, or None}."""
    out = {}
    for (ds, pi), g in s.groupby(["dataset", "pi"]):
        g = g.set_index("size")
        target = g.loc[1000, "test_roc_auc_random_mean"]
        ok = [n for n in SIZES if g.loc[n, "test_roc_auc_curated_mean"] >= target]
        out[(ds, pi)] = min(ok) if ok else None
    return out


def headline(sm: pd.DataFrame) -> dict:
    h = {}
    for model in sm.model.unique():
        s = sm[sm.model == model]
        hi = max(s.pi)
        sm_ = smallest_match(s)
        cells = s.groupby(["pi", "size"])[["test_roc_auc_curated_gain", "test_roc_auc_oracle_gain"]].mean()
        h[model] = {
            "settings": len(s),
            "settings_roc_auc_improved": int((s.test_roc_auc_curated_gain > 0).sum()),
            "settings_pr_auc_improved": int((s.test_pr_auc_curated_gain > 0).sum()),
            "mean_gain_x100_by_size": {n: round(100 * s[s["size"] == n].test_roc_auc_curated_gain.mean(), 1) for n in SIZES},
            "mean_oracle_gain_x100_by_size": {n: round(100 * s[s["size"] == n].test_roc_auc_oracle_gain.mean(), 1) for n in SIZES},
            "curated_ge_oracle_by_size": {n: int((s[s["size"] == n].test_roc_auc_curated_mean
                                                  >= s[s["size"] == n].test_roc_auc_oracle_mean).sum()) for n in SIZES},
            "mean_gain_x100_n100_by_pi": {f"{pi:g}": round(100 * s[(s["size"] == 100) & (s.pi == pi)].test_roc_auc_curated_gain.mean(), 1)
                                          for pi in sorted(s.pi.unique())},
            "gain_table_cells_oracle_ahead": int((cells.test_roc_auc_oracle_gain > cells.test_roc_auc_curated_gain).sum()),
            "gain_table_cells": len(cells),
            "match_random_1000_with_le_500": sum(v is not None and v <= 500 for v in sm_.values()),
            "match_random_1000_with_le_300": sum(v is not None and v <= 300 for v in sm_.values()),
            f"match_random_1000_with_le_500_at_pi_{hi:g}": sum(v is not None and v <= 500 for (d, p), v in sm_.items() if p == hi),
            f"match_random_1000_with_100_at_pi_{hi:g}": sum(v == 100 for (d, p), v in sm_.items() if p == hi),
            "no_match_up_to_1000": sum(v is None for v in sm_.values()),
        }
    return h


def tables_md(sm: pd.DataFrame) -> str:
    L = []
    for model in sm.model.unique():
        s = sm[sm.model == model]
        g = s.groupby(["pi", "size"])[["test_roc_auc_curated_gain", "test_roc_auc_oracle_gain"]].mean()
        L += [f"## {MODELS[model]}: ROC AUC gain x100 over the random context, mean over datasets (oracle in parentheses)", "",
              "| pi | " + " | ".join(f"n={n}" for n in SIZES) + " |", "|---" * (len(SIZES) + 1) + "|"]
        for pi in sorted(s.pi.unique()):
            L.append(f"| {pi:g} | " + " | ".join(f"{100 * g.loc[(pi, n), 'test_roc_auc_curated_gain']:+.1f} "
                                                 f"({100 * g.loc[(pi, n), 'test_roc_auc_oracle_gain']:.1f})" for n in SIZES) + " |")
        L.append("")
    models = list(sm.model.unique())
    L += ["## Smallest curated context whose ROC AUC reaches that of a random context of 1000 samples", "",
          "| Dataset | pi | " + " | ".join(MODELS[m] for m in models) + " |", "|---" * (len(models) + 2) + "|"]
    match = {m: smallest_match(sm[sm.model == m]) for m in models}
    for ds in DATASETS:
        for pi in sorted(sm.pi.unique()):
            cells = [f"{v} ({1000 / v:.0f}x)" if v else ">1000" for v in (match[m].get((ds, pi)) for m in models)]
            L.append(f"| {DATASETS[ds]} | {pi:g} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def figure(sm: pd.DataFrame, model: str, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"random": dict(color="#52514e", ls=":", marker="^", label="Random context"),
             "curated": dict(color="#2a78d6", ls="-", marker="o", label="Curated context"),
             "oracle": dict(color="#eb6834", ls="--", marker="s", label="Oracle context")}
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 7,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    s = sm[sm.model == model]
    pis = sorted(s.pi.unique())
    dss = [d for d in DATASETS if d in set(s.dataset)]
    fig, axes = plt.subplots(len(pis), len(dss), figsize=(7.0, 0.3 + 1.33 * len(pis)), sharex=True,
                             sharey="col", squeeze=False)
    plotted = []
    for i, ds in enumerate(dss):
        for j, pi in enumerate(pis):
            ax = axes[j, i]
            g = s[(s.dataset == ds) & (s.pi == pi)].sort_values("size")
            for arm in ("random", "oracle", "curated"):
                mu, sd = g[f"test_roc_auc_{arm}_mean"].values, g[f"test_roc_auc_{arm}_sd"].values
                st = style[arm]
                ax.fill_between(g["size"], mu - sd, mu + sd, color=st["color"], alpha=0.15, lw=0)
                ax.plot(g["size"], mu, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5, lw=1.4,
                        label=st["label"] if (i, j) == (0, 0) else None)
                plotted += [{"dataset": ds, "pi": pi, "size": int(n), "arm": arm, "roc_auc_mean": float(a),
                             "roc_auc_sd": float(b)} for n, a, b in zip(g["size"], mu, sd)]
            ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels([str(x) for x in SIZES])
            ax.minorticks_off(); ax.grid(axis="y", color="#e6e5e0", lw=0.5)
            if j == 0:
                ax.set_title(DATASETS[ds])
            if i == 0:
                ax.set_ylabel(f"$\\pi$ = {pi:g}\nROC AUC")
            if j == len(pis) - 1:
                ax.set_xlabel("context size $n$")
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=0.6)
    fig.savefig(out / f"fig_roc_vs_size_{model}.pdf", bbox_inches="tight")
    fig.savefig(out / f"fig_roc_vs_size_{model}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(plotted).to_csv(out / f"fig_roc_vs_size_{model}.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="?", default=str(ROOT / "results" / "paper"), help="folder of run folders")
    ap.add_argument("--pi", default="0.5,0.7", help="noise rates to include")
    ap.add_argument("--out", default=str(ROOT / "results" / "summary"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ps = per_seed(Path(args.runs), [float(p) for p in args.pi.split(",")])
    sm = summary(ps)
    ps.to_csv(out / "per_seed.csv", index=False)
    sm.to_csv(out / "summary.csv", index=False)
    h = headline(sm)
    (out / "headline.json").write_text(json.dumps(h, indent=2) + "\n")
    (out / "tables.md").write_text(tables_md(sm))
    if not args.no_figures:
        for model in sm.model.unique():
            figure(sm, model, out)
    print(json.dumps(h, indent=2))
    print(tables_md(sm))


if __name__ == "__main__":
    main()
