# Routing results

| Default pairwise-router bucket | Mean samples per cell +/- 95% CI half-width | True-noise rate +/- 95% CI half-width |
| --- | --- | --- |
| Auto flag | 1270.4444 +/- 10.4657 | 0.8648 +/- 0.0037 |
| LLM judge | 133.2778 +/- 1.5707 | 0.3420 +/- 0.0239 |
| Human queue | 10740.7556 +/- 31.6462 | 0.3132 +/- 0.0015 |
| Auto clear | 7855.5222 +/- 34.3943 | 0.0118 +/- 0.0010 |

*Default pairwise_v1v2 router at 2% budget, n_train=20,000/cell. 10 seeds / 90 cell-seed runs; average nine conditions within seed, then t-based 95% CI.*

### Equal-size routing strategies

| Equal-size strategy | Precision +/- 95% CI half-width | Recall +/- 95% CI half-width |
| --- | --- | --- |
| Disagreement | 0.3291 +/- 0.0109 | 0.0114 +/- 0.0002 |
| Top-B RRF | 0.7267 +/- 0.0613 | 0.0138 +/- 0.0003 |
| Random-B | 0.2427 +/- 0.0638 | 0.0067 +/- 0.0003 |

*Default pairwise router; the three strategies use the same n_routed in each cell. 10 seeds and 90 cell-seed runs (9 conditions x 10 seeds); CIs are t-based over seed-level averages.*

### Pooled paired routing tests

| Metric | Pooled contrast | Mean difference | 95% seed-bootstrap CI | Wins/losses | Holm p |
| --- | --- | --- | --- | --- | --- |
| precision | Disagreement minus Top-B RRF | -0.3977 | [-0.4512, -0.3399] | 0/10 | 0.003906 |
| precision | Disagreement minus Random-B | +0.0864 | [+0.0333, +0.1313] | 8/2 | 0.01367 |
| recall | Disagreement minus Top-B RRF | -0.0024 | [-0.0027, -0.0021] | 0/10 | 0.003906 |
| recall | Disagreement minus Random-B | +0.0046 | [+0.0044, +0.0049] | 10/0 | 0.003906 |

*Difference is disagreement minus comparator, averaged over nine conditions within each of 10 independent seeds (90 condition-seed observations). CIs are 10,000-draw seed bootstrap; p is exact two-sided sign-flip; Holm adjustment across two contrasts per metric.*

*Source: reports/full/routing_results.csv. Pooled comparisons were recomputed from the recorded seed-level rows. The existing stats/routing_paired.csv reports 9 independent units; this table uses all 10 seeds (42-51) present in the raw routing file.*
