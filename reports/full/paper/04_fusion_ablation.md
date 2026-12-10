# Fusion ablation

| Fusion / view | AUROC (mean +/- 95% CI half-width) | AUPRC (mean +/- 95% CI half-width) |
| --- | --- | --- |
| V1 | 0.9368 +/- 0.0011 | 0.7818 +/- 0.0032 |
| V2 | 0.9238 +/- 0.0016 | 0.7684 +/- 0.0026 |
| V3 | 0.9449 +/- 0.0014 | 0.8019 +/- 0.0033 |
| V1 + V2 | 0.9420 +/- 0.0011 | 0.7953 +/- 0.0030 |
| V1 + V3 | 0.9458 +/- 0.0010 | 0.8003 +/- 0.0031 |
| V2 + V3 | 0.9458 +/- 0.0011 | 0.8049 +/- 0.0030 |
| V1 + V2 + V3 (RRF) | 0.9477 +/- 0.0010 | 0.8055 +/- 0.0030 |

*10 seeds; 90 cell-seed runs per method; macro-average over nine conditions within seed, t-based 95% CI. RRF default k=15, kappa=60.*

*Source: reports/full/method_results.csv.*
