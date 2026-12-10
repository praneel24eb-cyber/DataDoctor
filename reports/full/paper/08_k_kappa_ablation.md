# k and kappa ablation

| Sweep | Value | AUROC +/- 95% CI half-width | AUPRC +/- 95% CI half-width |
| --- | --- | --- | --- |
| k | 5 | 0.9416 +/- 0.0010 | 0.7974 +/- 0.0033 |
| k | 10 | 0.9459 +/- 0.0010 | 0.8028 +/- 0.0032 |
| k | 15 | 0.9477 +/- 0.0010 | 0.8055 +/- 0.0030 |
| k | 25 | 0.9492 +/- 0.0009 | 0.8084 +/- 0.0029 |
| k | 50 | 0.9505 +/- 0.0009 | 0.8108 +/- 0.0029 |
| kappa | 1 | 0.9476 +/- 0.0010 | 0.8046 +/- 0.0030 |
| kappa | 10 | 0.9476 +/- 0.0010 | 0.8047 +/- 0.0030 |
| kappa | 60 | 0.9477 +/- 0.0010 | 0.8055 +/- 0.0030 |
| kappa | 600 | 0.9484 +/- 0.0010 | 0.8113 +/- 0.0029 |

*Default triple RRF; 10 seeds / 90 cells per setting, average nine conditions within seed. k sweep fixes kappa=60; kappa sweep fixes k=15. t-based 95% CI across seeds.*

*Source: reports/full/method_results.csv.*
