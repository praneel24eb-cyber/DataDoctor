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
| Clean-label reference | - | - | 0.8903 (single fixed split; no CI) |

*10 seeds / 90 cell-seed runs per curve; average nine conditions within seed, then t-based 95% CI across seeds. Budget 0 is no-repair accuracy. The clean-label reference was computed once with backbone A, the same fixed train/test split, and clean training labels from cached artifacts; it is not a grid result and has no seed-level CI.*

*Source: reports/full/budget_curves.csv.*


## Cell diagnostic: asymmetric noise, 20%, seed 42 (oracle relabel)

| Ordering | Budget | Samples repaired | Repaired samples truly noisy | Clean-test accuracy |
| --- | ---: | ---: | ---: | ---: |
| RRF (V1+V2+V3) | 1% | 200 | 88 | 0.875000 |
| RRF (V1+V2+V3) | 2% | 400 | 194 | 0.874211 |
| RRF (V1+V2+V3) | 5% | 1,000 | 625 | 0.874079 |
| RRF (V1+V2+V3) | 10% | 2,000 | 1,478 | 0.876579 |
| RRF (V1+V2+V3) | 20% | 4,000 | 3,083 | 0.883289 |
| Cleanlab | 1% | 200 | 143 | 0.875395 |
| Cleanlab | 2% | 400 | 312 | 0.874342 |
| Cleanlab | 5% | 1,000 | 818 | 0.874342 |
| Cleanlab | 10% | 2,000 | 1,670 | 0.877763 |
| Cleanlab | 20% | 4,000 | 3,133 | 0.886184 |
| Random | 1% | 200 | 39 | 0.876053 |
| Random | 2% | 400 | 83 | 0.876184 |
| Random | 5% | 1,000 | 212 | 0.876579 |
| Random | 10% | 2,000 | 421 | 0.877763 |
| Random | 20% | 4,000 | 819 | 0.878947 |

*Shared 0% no-repair accuracy: 0.875526. True-noisy counts are recovered from saved R(b) and the cell's 4,000 known noisy training labels. Clean-label reference: 0.890263 on the same fixed split and cached backbone A embeddings.*
