# Reproducibility audit

Date: 2026-11-04. Environment: Python 3.12.14, torch 2.14.0, tabicl 2.2.0, tabpfn 2.2.1, numpy 2.5.3,
pandas 2.3.3, scikit-learn 1.6.1 (the versions recorded by every paper run), one Apple M5 Max GPU (MPS).

This release re-implements the paper's experiment path of the original research code in a smaller code base
(`curation/`, `scripts/`). The audit checks that the release reproduces the paper's data, label noise,
experiment runs and reported numbers.

## Summary

| # | Check | Result |
|---|---|---|
| 1 | `data/` re-created from OpenML by `scripts/prepare_datasets.py` | 15/15 split files byte-identical (sha256), manifests identical |
| 2 | Release data = data of the paper runs | identical arrays (features, labels, ids) in all splits of all 5 datasets |
| 3 | Checkpoints = those recorded by the paper runs | sha256 match (TabICL v2 `bdc7dbd5…`, TabPFN v2 `f65a3568…`) |
| 4 | Label noise (`curation/noise.py`) | relabeled training samples identical in all 60 (run, pi) pairs; also via `make_noisy_dataset.py`; uniform (SCAR) relabeling matches the original random-flip runs |
| 5 | Cut selection on the stored results | same cut as the original runs in every (run, pi, n) |
| 6 | Paper numbers from `results/paper` (`summarize.py`) | 49/49 checked macros of the paper identical; gain and efficiency tables identical cell by cell; figure data within 1e-6 (the paper's generator rounded its intermediate CSV to 6 decimals) |
| 7 | Re-runs with the release code | 4 paper runs re-run: 3 bit-identical, 1 within 8e-6 (same samples, contexts and cuts in all 4) |

## 7. Re-runs

Each re-run executes `scripts/run_experiment.py` and compares it with the stored paper run in `results/paper/`
(`audit/check_release.py rerun`; logs in `audit/logs/`).

| Run | Noise rates | Contexts | Relabeled samples, folds, context composition, selected cuts | Largest metric difference | Largest score difference |
|---|---|---|---|---|---|
| TabICL, Bank Churn, seed 42 | 0.5, 0.7 | 96 | identical | 8.1e-6 (test ROC AUC 1.5e-6) | 2.7e-7 (pi 0.5), 0 (pi 0.7) |
| TabICL, Home Credit, seed 42 (half precision: 120 features) | 0.5 | 48 | identical | 0 | 0 |
| TabPFN, Bank Churn, seed 42 | 0.5, 0.7 | 96 | identical | 0 | 0 |
| TabPFN, Credit Default, seed 42 | 0.5 | 48 | identical | 0 | 0 |

### Why re-runs agree to ~1e-5 and not bit for bit

The original code, re-run unchanged, reproduces its stored output bit for bit (TabICL, Bank Churn, pi 0.5,
seed 42: all 40 x 1304 probe predictions and all metrics identical). The release feeds the model identical
inputs (same arrays, probe contexts, queries and query chunks; verified element by element), and single
predictions match the stored ones exactly. Over a whole run, however, TabICL's float32 output on MPS changes in
the last digits (up to ~1.5e-6 in a predicted probability) with incidental process state. In one test, merely
loading an unrelated `.npz` file before instead of after the model call switched a prediction between exact
and a 1.2e-6 difference, with identical code and inputs. The release and the original scripts reach the model
with different process histories, hence the small differences. They are far below the precision the paper
reports (0.1 ROC AUC points = 1e-3) and did not change any relabeled sample, context composition or selected
cut in the re-runs.

## How to repeat

```bash
python audit/check_release.py checksums noise paper            # checks 3, 4, 6 (CPU, seconds)
python scripts/prepare_datasets.py --out /tmp/regen && cp data/SHA256SUMS /tmp/regen/ \
  && python scripts/prepare_datasets.py --out /tmp/regen --verify   # check 1 (internet)
python audit/check_release.py rerun --run tabicl_bank_churn_seed42  # check 7 (GPU, ~4 min)
```

Checks 2 and 5 compare against the original research code and were run once when the release was exported.
