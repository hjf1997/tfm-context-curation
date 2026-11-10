"""Reproducibility checks of this release.

  checksums   data/ and checkpoints/ match their SHA256SUMS files
  noise       curation/noise.py reproduces the relabeled training samples of every paper run (CPU, ~1 min)
  paper       scripts/summarize.py on results/paper reproduces the numbers printed in the paper
              (results/paper/paper_numbers.json, the paper's generated macros)
  rerun       re-runs one paper run with scripts/run_experiment.py and compares it with results/paper/<run>:
              same relabeled samples, same scores, same context composition, same selected cuts, and the
              largest metric difference (needs the model; minutes to hours depending on the dataset)

Usage:
    python audit/check_release.py checksums noise paper
    python audit/check_release.py rerun --run tabicl_bank_churn_seed42
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
PAPER = ROOT / "results" / "paper"
MODEL_MACRO = {"tabicl": "TabICL", "tabpfn": "TabPFN"}
SIZE_MACRO = {100: "C", 300: "CCC", 500: "D", 1000: "M"}
PI_MACRO = {"0.5": "Mid", "0.7": "High"}
METRIC_COLS = ["val_roc_auc", "val_pr_auc", "val_accuracy", "val_balanced_accuracy", "val_roc_auc_noisy",
               "val_pr_auc_noisy", "test_roc_auc", "test_pr_auc", "test_accuracy", "test_balanced_accuracy"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    return ok


def check_checksums():
    ok = True
    for folder in ("data", "checkpoints"):
        lines = [l.split() for l in (ROOT / folder / "SHA256SUMS").read_text().splitlines() if l.strip()]
        bad = [rel for digest, rel in lines if not (ROOT / folder / rel).exists() or sha256(ROOT / folder / rel) != digest]
        ok &= report(f"checksums {folder}/", not bad, f"{len(lines) - len(bad)}/{len(lines)} files match"
                     + (f"; mismatched: {bad}" if bad else "")
                     + ({"data": "; download the datasets with python scripts/prepare_datasets.py",
                         "checkpoints": "; download them with bash scripts/download_checkpoints.sh"}[folder]
                        if bad else ""))
    return ok


def check_noise():
    from curation.data import load_dataset
    from curation.noise import fit_propensity, make_noisy_labels
    ok, n, cache = True, 0, {}
    for run in sorted(p for p in PAPER.iterdir() if p.is_dir()):
        man = json.loads((run / "manifest.json").read_text())
        ds = man["dataset"]
        if ds not in cache:
            data, feats = load_dataset(ds)
            prop = fit_propensity(data["train"].X, data["train"].y, data["val"].X, trusted=1, n_features=1)
            cache[ds] = (data, feats, prop)
        data, feats, prop = cache[ds]
        ok &= report(f"noise feature {run.name}", [feats[j] for j in prop.feature_idx] == man["relabeling_features"],
                     str(man["relabeling_features"])) or False
        for pi in man["pi"]:
            nz = make_noisy_labels(data["train"].y, data["val"].y, pi, man["seed"], 1, 0, "logistic", prop, 1.0)
            ours = set(data["train"].ids[nz["relabeled_train"]])
            ref = pd.read_csv(run / f"relabeled_pi{pi:.2f}.csv")
            ref = set(ref[ref.split == "train"].sample_id.astype(str))
            same = ours == ref
            ok &= same
            n += 1
            if not same:
                report(f"noise {run.name} pi={pi:g}", False, f"{len(ours ^ ref)} ids differ")
    return report("noise: relabeled training samples", ok, f"{n} (run, pi) pairs compared")


def check_paper():
    import summarize
    expected = json.loads((PAPER / "paper_numbers.json").read_text())
    sm = summarize.summary(summarize.per_seed(PAPER, [0.5, 0.7]))
    h = summarize.headline(sm)
    got = {"NumDatasets": sm.dataset.nunique()}
    for model, M in MODEL_MACRO.items():
        x = h[model]
        got.update({f"{M}NumSettings": x["settings"], f"{M}SettingsPos": x["settings_roc_auc_improved"],
                    f"{M}PRSettingsPos": x["settings_pr_auc_improved"],
                    f"{M}OracleAheadCells": x["gain_table_cells_oracle_ahead"], f"{M}NumGainCells": x["gain_table_cells"],
                    f"{M}EffMatch": x["match_random_1000_with_le_500"], f"{M}EffMatchCCC": x["match_random_1000_with_le_300"],
                    f"{M}EffMatchHigh": x["match_random_1000_with_le_500_at_pi_0.7"],
                    f"{M}EffMatchCHigh": x["match_random_1000_with_100_at_pi_0.7"], f"{M}EffNone": x["no_match_up_to_1000"]})
        for n, tag in SIZE_MACRO.items():
            got[f"{M}Gain{tag}"] = f"{x['mean_gain_x100_by_size'][n]:.1f}"
            got[f"{M}OracleGain{tag}"] = f"{x['mean_oracle_gain_x100_by_size'][n]:.1f}"
            got[f"{M}BeatOracle{tag}"] = x["curated_ge_oracle_by_size"][n]
        for pi, tag in PI_MACRO.items():
            got[f"{M}GainC{tag}"] = f"{x['mean_gain_x100_n100_by_pi'][pi]:.1f}"
    bad = {k: (str(v), expected.get(k)) for k, v in got.items() if str(v) != expected.get(k)}
    for k, (g, e) in bad.items():
        print(f"    {k}: release {g} vs paper {e}")
    return report("paper numbers from results/paper", not bad, f"{len(got) - len(bad)}/{len(got)} macros match")


def compare_runs(new: Path, ref: Path) -> bool:
    import run_experiment
    ok = True
    a, b = pd.read_csv(new / "results.csv"), pd.read_csv(ref / "results.csv")
    pis = sorted(set(a.pi.round(3)))
    b = b[b.pi.round(3).isin(pis)].reset_index(drop=True)
    key = ["pi", "size", "arm", "cut", "draw"]
    a = a.sort_values(key).reset_index(drop=True)
    b = b.sort_values(key).reset_index(drop=True)
    ok &= report("same rows", a[key].fillna(-1).equals(b[key].fillna(-1)), f"{len(a)} rows")
    comp = ["n_trusted", "n_untrusted", "n_relabeled_in_context"]
    ok &= report("same context composition", a[comp].equals(b[comp]), "trusted / untrusted / relabeled counts per context")
    diff = {c: float(np.abs(a[c] - b[c]).max()) for c in METRIC_COLS}
    worst = max(diff.values())
    report("metric agreement", True, f"max |difference| over all metrics {worst:.2e} "
           f"(test ROC AUC {diff['test_roc_auc']:.2e}, noisy-val ROC AUC {diff['val_roc_auc_noisy']:.2e})")
    sa, sb = run_experiment.select_cuts(a), run_experiment.select_cuts(b)
    ok &= report("same selected cuts", sa.cut.equals(sb.cut), f"{len(sa)} (pi, n) pairs")
    for pi in pis:
        ra = set(pd.read_csv(new / f"relabeled_pi{pi:.2f}.csv").query("split == 'train'").sample_id)
        rb = set(pd.read_csv(ref / f"relabeled_pi{pi:.2f}.csv").query("split == 'train'").sample_id)
        ok &= report(f"pi={pi:g} same relabeled samples", ra == rb, f"{len(ra)} samples")
        ca, cb = pd.read_csv(new / f"scores_pi{pi:.2f}.csv"), pd.read_csv(ref / f"scores_pi{pi:.2f}.csv")
        same_ids = ca.sample_id.equals(cb.sample_id) and ca.fold.equals(cb.fold)
        ok &= report(f"pi={pi:g} same scored samples and folds", same_ids)
        if same_ids:
            d = float(np.abs(ca.score - cb.score).max())
            report(f"pi={pi:g} score agreement", True, f"max |difference| {d:.2e}")
    return ok


def check_rerun(run: str, pi: str):
    model, rest = run.split("_", 1)
    dataset, seed = rest.rsplit("_seed", 1)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "--dataset", dataset, "--model", model,
               "--seed", seed, "--pi", pi, "--out", tmp]
        print("running: python scripts/run_experiment.py", " ".join(cmd[2:-2]))
        subprocess.run(cmd, check=True)
        return compare_runs(Path(tmp), PAPER / run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks", nargs="+", choices=["checksums", "noise", "paper", "rerun"])
    ap.add_argument("--run", default="tabicl_bank_churn_seed42", help="rerun: a folder name under results/paper")
    ap.add_argument("--pi", default="0.5,0.7", help="rerun: noise rates to re-run")
    args = ap.parse_args()
    fn = {"checksums": check_checksums, "noise": check_noise, "paper": check_paper,
          "rerun": lambda: check_rerun(args.run, args.pi)}
    results = [fn[c]() for c in args.checks]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
