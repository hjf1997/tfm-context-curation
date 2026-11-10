#!/bin/bash
# All runs of the paper: 2 models x 5 datasets x 3 noise seeds, each with pi 0.5 and 0.7,
# context sizes 100/300/500/1000 (paper defaults of run_experiment.py), then the summary.
# Outputs: results/runs/<model>_<dataset>_seed<seed>/ and results/summary/.
# On one Apple M5 Max (MPS) the full grid took about a day; santander, bnp_cardif and home_credit are the slow ones.
#
# Usage: bash scripts/run_paper_grid.sh                      # everything
#        MODELS=tabicl DATASETS=bank_churn SEEDS=42 bash scripts/run_paper_grid.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
for model in ${MODELS:-tabicl tabpfn}; do
  for ds in ${DATASETS:-bank_churn credit_default santander bnp_cardif home_credit}; do
    for seed in ${SEEDS:-42 43 44}; do
      mkdir -p results/runs
      $PY scripts/run_experiment.py --dataset "$ds" --model "$model" --seed "$seed" \
        2>&1 | tee "results/runs/${model}_${ds}_seed${seed}.log"
    done
  done
done
$PY scripts/summarize.py results/runs --out results/summary
