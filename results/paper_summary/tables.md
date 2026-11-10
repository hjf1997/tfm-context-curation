## TabICL: ROC AUC gain x100 over the random context, mean over datasets (oracle in parentheses)

| pi | n=100 | n=300 | n=500 | n=1000 |
|---|---|---|---|---|
| 0.5 | +7.4 (5.5) | +4.2 (4.5) | +3.8 (4.6) | +2.3 (3.8) |
| 0.7 | +11.4 (10.1) | +5.3 (7.3) | +3.7 (6.5) | +3.2 (6.9) |

## TabPFN: ROC AUC gain x100 over the random context, mean over datasets (oracle in parentheses)

| pi | n=100 | n=300 | n=500 | n=1000 |
|---|---|---|---|---|
| 0.5 | +4.9 (4.6) | +2.3 (4.1) | +2.9 (4.7) | +1.6 (4.7) |
| 0.7 | +7.3 (8.0) | +2.9 (6.2) | +1.7 (6.7) | +1.6 (7.4) |

## Smallest curated context whose ROC AUC reaches that of a random context of 1000 samples

| Dataset | pi | TabICL | TabPFN |
|---|---|---|---|
| Bank Churn | 0.5 | 500 (2x) | >1000 |
| Bank Churn | 0.7 | 300 (3x) | 300 (3x) |
| Credit Default | 0.5 | >1000 | >1000 |
| Credit Default | 0.7 | 100 (10x) | 100 (10x) |
| Santander | 0.5 | 300 (3x) | 500 (2x) |
| Santander | 0.7 | 100 (10x) | 500 (2x) |
| BNP Cardif | 0.5 | 300 (3x) | 1000 (1x) |
| BNP Cardif | 0.7 | 500 (2x) | 300 (3x) |
| Home Credit | 0.5 | 300 (3x) | 300 (3x) |
| Home Credit | 0.7 | 300 (3x) | 100 (10x) |
