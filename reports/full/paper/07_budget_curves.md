# Budget curves

| Ordering | Repair mode | Review budget | Clean-test accuracy +/- 95% CI half-width |
| --- | --- | --- | --- |
| DataDoctor RRF (V1+V2+V3) | oracle relabel | 1% | 0.8514 +/- 0.0009 |
| DataDoctor RRF (V1+V2+V3) | oracle relabel | 2% | 0.8510 +/- 0.0008 |
| DataDoctor RRF (V1+V2+V3) | oracle relabel | 5% | 0.8523 +/- 0.0010 |
| DataDoctor RRF (V1+V2+V3) | oracle relabel | 10% | 0.8563 +/- 0.0009 |
| DataDoctor RRF (V1+V2+V3) | oracle relabel | 20% | 0.8673 +/- 0.0007 |
| DataDoctor RRF (V1+V2+V3) | remove | 1% | 0.8509 +/- 0.0010 |
| DataDoctor RRF (V1+V2+V3) | remove | 2% | 0.8500 +/- 0.0008 |
| DataDoctor RRF (V1+V2+V3) | remove | 5% | 0.8497 +/- 0.0010 |
| DataDoctor RRF (V1+V2+V3) | remove | 10% | 0.8508 +/- 0.0010 |
| DataDoctor RRF (V1+V2+V3) | remove | 20% | 0.8563 +/- 0.0010 |
| DataDoctor RRF (V1+V2+V3) | ensemble argmax relabel | 1% | 0.8517 +/- 0.0009 |
| DataDoctor RRF (V1+V2+V3) | ensemble argmax relabel | 2% | 0.8512 +/- 0.0008 |
| DataDoctor RRF (V1+V2+V3) | ensemble argmax relabel | 5% | 0.8510 +/- 0.0009 |
| DataDoctor RRF (V1+V2+V3) | ensemble argmax relabel | 10% | 0.8527 +/- 0.0009 |
| DataDoctor RRF (V1+V2+V3) | ensemble argmax relabel | 20% | 0.8586 +/- 0.0010 |
| Cleanlab | oracle relabel | 1% | 0.8513 +/- 0.0009 |
| Cleanlab | oracle relabel | 2% | 0.8509 +/- 0.0009 |
| Cleanlab | oracle relabel | 5% | 0.8514 +/- 0.0006 |
| Cleanlab | oracle relabel | 10% | 0.8564 +/- 0.0008 |
| Cleanlab | oracle relabel | 20% | 0.8679 +/- 0.0004 |
| Cleanlab | remove | 1% | 0.8512 +/- 0.0009 |
| Cleanlab | remove | 2% | 0.8504 +/- 0.0010 |
| Cleanlab | remove | 5% | 0.8500 +/- 0.0009 |
| Cleanlab | remove | 10% | 0.8529 +/- 0.0010 |
| Cleanlab | remove | 20% | 0.8582 +/- 0.0008 |
| Cleanlab | ensemble argmax relabel | 1% | 0.8510 +/- 0.0009 |
| Cleanlab | ensemble argmax relabel | 2% | 0.8505 +/- 0.0009 |
| Cleanlab | ensemble argmax relabel | 5% | 0.8503 +/- 0.0009 |
| Cleanlab | ensemble argmax relabel | 10% | 0.8535 +/- 0.0011 |
| Cleanlab | ensemble argmax relabel | 20% | 0.8589 +/- 0.0008 |
| Random | oracle relabel | 1% | 0.8537 +/- 0.0008 |
| Random | oracle relabel | 2% | 0.8550 +/- 0.0009 |
| Random | oracle relabel | 5% | 0.8587 +/- 0.0009 |
| Random | oracle relabel | 10% | 0.8637 +/- 0.0009 |
| Random | oracle relabel | 20% | 0.8713 +/- 0.0005 |
| Random | remove | 1% | 0.8524 +/- 0.0009 |
| Random | remove | 2% | 0.8519 +/- 0.0010 |
| Random | remove | 5% | 0.8511 +/- 0.0009 |
| Random | remove | 10% | 0.8503 +/- 0.0010 |
| Random | remove | 20% | 0.8485 +/- 0.0010 |
| Random | ensemble argmax relabel | 1% | 0.8512 +/- 0.0010 |
| Random | ensemble argmax relabel | 2% | 0.8504 +/- 0.0010 |
| Random | ensemble argmax relabel | 5% | 0.8468 +/- 0.0009 |
| Random | ensemble argmax relabel | 10% | 0.8404 +/- 0.0011 |
| Random | ensemble argmax relabel | 20% | 0.8239 +/- 0.0013 |
| No repair | - | 0% | 0.8523 +/- 0.0009 |
| Clean-label reference | - | - | Missing from generated files |

*10 seeds / 90 cell-seed runs per curve; average nine conditions within seed, then t-based 95% CI across seeds. Budget 0 is no-repair accuracy. Clean-label-trained reference accuracy is absent from generated files.*

*Source: reports/full/budget_curves.csv.*
