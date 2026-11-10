# When Only One Label Can Be Trusted: Curating the Context of Tabular Foundation Models

Code, data and results for the paper. A tabular foundation model (TFM) such as TabICL or TabPFN predicts from
a *context* of labeled samples, without training. When one class is labeled reliably (the *trusted* class)
and the other class contains an unknown share of trusted samples, the method chooses which untrusted samples
enter a small context, using only the frozen model's own predictions:

1. **Score.** Each untrusted sample is predicted with K random *probe contexts* (cross-fitted, so a sample is
   never in a context that scores it). Its *support* under one context is the probability of its own label;
   its score is the mean minus the standard deviation of its K supports.
2. **Cut.** The lowest-scoring c% of untrusted samples are removed. c is chosen from {30, 50, 70, 90}% by ROC
   AUC on the noisy validation split (no clean labels needed).
3. **Context.** The curated context is a random draw of trusted samples plus a random draw of kept untrusted
   samples, at the class ratio of the training data. It is built once, offline, and then answers every query.

## Repository layout

```
curation/               the method (library)
  noise.py                simulated one-sided label noise (relabel trusted samples as untrusted)
  curation.py             probe contexts, cross-fitted support, score, cut, curated context
  models.py               frozen TabICL / TabPFN wrappers (no training)
  data.py, metrics.py     dataset loading, ROC AUC / PR AUC / accuracy
scripts/
  prepare_datasets.py     download the five OpenML datasets into data/ (deterministic, sha256-checked)
  make_noisy_dataset.py   write a relabeled copy of a dataset (the paper's noise as a standalone dataset)
  run_experiment.py       one run: model x dataset x noise seed, all noise rates and context sizes
  run_paper_grid.sh       every run of the paper (2 models x 5 datasets x 3 seeds), then the summary
  summarize.py            per-setting results, the paper's tables and figure, headline numbers
  download_checkpoints.sh fetch the two model checkpoints and check their sha256
data/SHA256SUMS         hashes of the five datasets (the data are downloaded by prepare_datasets.py)
checkpoints/SHA256SUMS  hashes of the two model checkpoints (downloaded by download_checkpoints.sh)
results/paper/          the 30 runs reported in the paper (one folder per model, dataset and seed)
results/paper_summary/  tables, figure data and headline numbers that summarize.py gives for results/paper
audit/                  reproducibility checks (check_release.py) and the audit report (AUDIT.md)
```

## Setup

```bash
conda create -n curation python=3.12 && conda activate curation
pip install -r requirements.txt
bash scripts/download_checkpoints.sh      # download the two checkpoints from Hugging Face, check sha256
python scripts/prepare_datasets.py        # download the five datasets from OpenML into data/
python scripts/prepare_datasets.py --verify  # data/ matches data/SHA256SUMS
```

The datasets and model checkpoints are not included in this repository. `prepare_datasets.py` downloads the
datasets from OpenML (internet needed once) and writes exactly the splits used in the paper, which `--verify`
checks against `data/SHA256SUMS`. `download_checkpoints.sh` downloads the checkpoints used in the paper from
Hugging Face and checks them against `checkpoints/SHA256SUMS`.

The models run on CUDA, Apple MPS or CPU (chosen automatically, or `--device`). The paper's runs used one Apple
M5 Max GPU (MPS).

## Reproducing the paper

| What | Command |
|---|---|
| Paper tables, figure and numbers from the stored runs (seconds) | `python scripts/summarize.py results/paper --out results/paper_summary` |
| One run, e.g. TabICL on Bank Churn, noise seed 42 (minutes) | `python scripts/run_experiment.py --dataset bank_churn --model tabicl --seed 42` |
| All runs of the paper (about 18 hours on one M5 Max) | `bash scripts/run_paper_grid.sh` |

The defaults of `run_experiment.py` are the paper's setting: label 1 (the larger class) is trusted; the
relabeling depends on one feature (`--noise logistic --propensity-features 1`); noise rates pi = 0.5 and 0.7;
context sizes 100/300/500/1000; candidate cuts 30/50/70/90%; R = 2 paired draws; K = 20 probe contexts of
200 samples per fold; 2 cross-fitting folds; noise seeds 42, 43, 44. Each run folder holds `results.csv` (one
row per noise rate, size, context, cut and draw), `cut_selection.csv`, per-sample scores, the relabeled ids and
a `manifest.json` with the command, package versions and checkpoint/data hashes.

## Label noise

`python scripts/make_noisy_dataset.py --dataset bank_churn --pi 0.5 --seed 42` writes the relabeled training
and validation splits (with `clean_label` and `relabeled` columns) that `run_experiment.py` uses in memory. A
share pi of the untrusted class is truly trusted: n = round(pi * n_untrusted / (1 - pi)) trusted samples are
relabeled. Which samples are relabeled follows the single-feature selected-at-random (SAR) scheme S1 of
Teisseyre et al. (2024): a logistic regression on the feature most predictive of the class gives each trusted
sample a chance of losing its label, so samples that look least like the trusted class are relabeled most
often. `--noise random` relabels uniformly (selected completely at random, SCAR). See `curation/noise.py`.

## Reproducibility

After the datasets and checkpoints are downloaded, `python audit/check_release.py checksums noise paper` runs in seconds on a
CPU and checks that the data and
checkpoints match their hashes, that the noise code reproduces the relabeled samples of all 30 paper runs, and
that the stored runs give the numbers printed in the paper. `python audit/check_release.py rerun --run
tabicl_bank_churn_seed42` re-runs one paper run and compares it with the stored one. See `audit/AUDIT.md`
for the full report.

In the audit, three of four re-run paper runs were bit-identical to the stored runs and one differed by at
most 8e-6 in a metric, with the same relabeled samples, contexts and selected cuts in all four. Such
differences come from GPU float32 arithmetic (on MPS, the last digits can depend on incidental process state)
and are far below the precision reported in the paper.

## Data and model licenses

The datasets are public OpenML datasets (ids 46911, 42477, 42395, 46856, 45567; `prepare_datasets.py` records
the source in each `data/<name>/manifest.json`). Santander, BNP Paribas Cardif and Home Credit originate from Kaggle competitions.
The data are not redistributed here: `prepare_datasets.py` downloads them from OpenML, subject to the terms
of each source. The model checkpoints are not redistributed either: `download_checkpoints.sh` fetches them from their
Hugging Face repositories (`jingang/TabICL`, `Prior-Labs/TabPFN-v2-clf`), under their own licenses.
