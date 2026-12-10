# Paper results

Sections 1 to 9 report AG News results from the post-SimiFeat-fix aggregation. They macro-average over nine configured noise conditions and ten seeds unless noted; the AG News grid has no 30% noise condition. Sections 10 to 12 report the completed CIFAR-10N grid across three label sets and ten seeds. Confidence intervals use seeds as the independent unit.

Each table has a companion booktabs LaTeX file.

## 1. Main detection

| Method | AUROC (mean +/- 95% CI half-width) | AUPRC (mean +/- 95% CI half-width) | Precision@5% (mean +/- 95% CI half-width) | Recall@5% (mean +/- 95% CI half-width) | F1@eta_hat (mean +/- 95% CI half-width) |
| --- | --- | --- | --- | --- | --- |
| DataDoctor RRF (V1+V2+V3) | 0.9477 +/- 0.0010 | 0.8055 +/- 0.0030 | 0.8197 +/- 0.0037 | 0.2409 +/- 0.0011 | 0.8028 +/- 0.0019 |
| Mean percentile | 0.9526 +/- 0.0010 | 0.8270 +/- 0.0028 | 0.8464 +/- 0.0041 | 0.2494 +/- 0.0012 | 0.8076 +/- 0.0020 |
| V1 | 0.9368 +/- 0.0011 | 0.7818 +/- 0.0032 | 0.8089 +/- 0.0036 | 0.2369 +/- 0.0010 | 0.7740 +/- 0.0027 |
| V2 | 0.9238 +/- 0.0016 | 0.7684 +/- 0.0026 | 0.8139 +/- 0.0023 | 0.2370 +/- 0.0008 | 0.7628 +/- 0.0026 |
| V2 (backbone B) | 0.9258 +/- 0.0015 | 0.7729 +/- 0.0023 | 0.8150 +/- 0.0028 | 0.2372 +/- 0.0008 | 0.7689 +/- 0.0023 |
| V3 | 0.9449 +/- 0.0014 | 0.8019 +/- 0.0033 | 0.8224 +/- 0.0047 | 0.2415 +/- 0.0014 | 0.7929 +/- 0.0021 |
| RRF V1+V2 | 0.9420 +/- 0.0011 | 0.7953 +/- 0.0030 | 0.8123 +/- 0.0038 | 0.2380 +/- 0.0011 | 0.7922 +/- 0.0022 |
| RRF V1+V3 | 0.9458 +/- 0.0010 | 0.8003 +/- 0.0031 | 0.8160 +/- 0.0042 | 0.2396 +/- 0.0012 | 0.7952 +/- 0.0021 |
| RRF V2+V3 | 0.9458 +/- 0.0011 | 0.8049 +/- 0.0030 | 0.8188 +/- 0.0031 | 0.2402 +/- 0.0009 | 0.8002 +/- 0.0018 |
| RRF V1+V2(B)+V3 | 0.9482 +/- 0.0009 | 0.8065 +/- 0.0028 | 0.8177 +/- 0.0034 | 0.2400 +/- 0.0011 | 0.8050 +/- 0.0019 |
| Cleanlab | 0.9454 +/- 0.0011 | 0.7986 +/- 0.0025 | 0.8397 +/- 0.0035 | 0.2410 +/- 0.0011 | 0.7847 +/- 0.0029 |
| Deep k-NN | 0.9231 +/- 0.0016 | 0.7551 +/- 0.0026 | 0.8071 +/- 0.0024 | 0.2347 +/- 0.0008 | 0.7612 +/- 0.0028 |
| SimiFeat-R | 0.9290 +/- 0.0016 | 0.7807 +/- 0.0026 | 0.8262 +/- 0.0026 | 0.2408 +/- 0.0008 | 0.7728 +/- 0.0024 |
| Loss self-confidence | 0.9368 +/- 0.0011 | 0.7818 +/- 0.0032 | 0.8089 +/- 0.0036 | 0.2369 +/- 0.0010 | 0.7740 +/- 0.0027 |
| Random | 0.5001 +/- 0.0018 | 0.2338 +/- 0.0009 | 0.2336 +/- 0.0030 | 0.0502 +/- 0.0009 | 0.2528 +/- 0.0012 |

*AG News; default k=15, kappa=60. Macro-average over 9 noise conditions within each of 10 seeds; t-based 95% CI across seeds; 90 cell-seed runs per method.*

*Source: reports/full/method_results.csv.*

## 2. Per-condition detection

| Noise type | Rate | Method | AUROC (mean +/- 95% CI half-width) | AUPRC (mean +/- 95% CI half-width) | Precision@5% (mean +/- 95% CI half-width) | Recall@5% (mean +/- 95% CI half-width) | F1@eta_hat (mean +/- 95% CI half-width) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| asymmetric | 10% | DataDoctor RRF (V1+V2+V3) | 0.9727 +/- 0.0009 | 0.6731 +/- 0.0044 | 0.7196 +/- 0.0043 | 0.3598 +/- 0.0021 | 0.7605 +/- 0.0038 |
| asymmetric | 10% | Mean percentile | 0.9763 +/- 0.0009 | 0.7259 +/- 0.0035 | 0.7746 +/- 0.0028 | 0.3873 +/- 0.0014 | 0.7639 +/- 0.0033 |
| asymmetric | 20% | DataDoctor RRF (V1+V2+V3) | 0.9516 +/- 0.0005 | 0.6974 +/- 0.0027 | 0.6191 +/- 0.0042 | 0.1548 +/- 0.0010 | 0.8230 +/- 0.0014 |
| asymmetric | 20% | Mean percentile | 0.9597 +/- 0.0004 | 0.7427 +/- 0.0026 | 0.7005 +/- 0.0065 | 0.1751 +/- 0.0016 | 0.8356 +/- 0.0017 |
| asymmetric | 40% | DataDoctor RRF (V1+V2+V3) | 0.8345 +/- 0.0022 | 0.6478 +/- 0.0026 | 0.5074 +/- 0.0076 | 0.0634 +/- 0.0010 | 0.7498 +/- 0.0036 |
| asymmetric | 40% | Mean percentile | 0.8584 +/- 0.0022 | 0.6859 +/- 0.0031 | 0.5452 +/- 0.0097 | 0.0682 +/- 0.0012 | 0.7747 +/- 0.0035 |
| idn | 10% | DataDoctor RRF (V1+V2+V3) | 0.9756 +/- 0.0017 | 0.8003 +/- 0.0111 | 0.8418 +/- 0.0149 | 0.4209 +/- 0.0075 | 0.7556 +/- 0.0070 |
| idn | 10% | Mean percentile | 0.9767 +/- 0.0018 | 0.8139 +/- 0.0101 | 0.8650 +/- 0.0146 | 0.4325 +/- 0.0073 | 0.7558 +/- 0.0066 |
| idn | 20% | DataDoctor RRF (V1+V2+V3) | 0.9629 +/- 0.0022 | 0.8377 +/- 0.0087 | 0.8960 +/- 0.0124 | 0.2240 +/- 0.0031 | 0.8148 +/- 0.0055 |
| idn | 20% | Mean percentile | 0.9639 +/- 0.0023 | 0.8471 +/- 0.0088 | 0.9095 +/- 0.0124 | 0.2274 +/- 0.0031 | 0.8139 +/- 0.0064 |
| idn | 40% | DataDoctor RRF (V1+V2+V3) | 0.8900 +/- 0.0058 | 0.8243 +/- 0.0093 | 0.9038 +/- 0.0135 | 0.1130 +/- 0.0017 | 0.7802 +/- 0.0082 |
| idn | 40% | Mean percentile | 0.8924 +/- 0.0061 | 0.8299 +/- 0.0088 | 0.9127 +/- 0.0139 | 0.1141 +/- 0.0017 | 0.7828 +/- 0.0089 |
| symmetric | 10% | DataDoctor RRF (V1+V2+V3) | 0.9839 +/- 0.0008 | 0.8834 +/- 0.0023 | 0.9338 +/- 0.0048 | 0.4669 +/- 0.0024 | 0.7714 +/- 0.0040 |
| symmetric | 10% | Mean percentile | 0.9846 +/- 0.0008 | 0.8971 +/- 0.0021 | 0.9459 +/- 0.0026 | 0.4729 +/- 0.0013 | 0.7719 +/- 0.0045 |
| symmetric | 20% | DataDoctor RRF (V1+V2+V3) | 0.9820 +/- 0.0004 | 0.9278 +/- 0.0012 | 0.9693 +/- 0.0031 | 0.2423 +/- 0.0008 | 0.8579 +/- 0.0020 |
| symmetric | 20% | Mean percentile | 0.9830 +/- 0.0005 | 0.9366 +/- 0.0015 | 0.9756 +/- 0.0024 | 0.2439 +/- 0.0006 | 0.8574 +/- 0.0023 |
| symmetric | 40% | DataDoctor RRF (V1+V2+V3) | 0.9757 +/- 0.0006 | 0.9573 +/- 0.0012 | 0.9863 +/- 0.0030 | 0.1233 +/- 0.0004 | 0.9120 +/- 0.0011 |
| symmetric | 40% | Mean percentile | 0.9779 +/- 0.0006 | 0.9638 +/- 0.0010 | 0.9885 +/- 0.0026 | 0.1236 +/- 0.0003 | 0.9122 +/- 0.0014 |

*Each row is one condition/method: 10 seeds and 10 cells per row; nine conditions / 90 cell-seed runs total. t-based 95% CIs.*

*Source: reports/full/method_results.csv.*

## 3. Pooled paired significance

| Metric | Comparison (difference direction) | Mean difference | 95% seed-bootstrap CI | Wins/losses by seed | Holm p | Source |
| --- | --- | --- | --- | --- | --- | --- |
| auroc | RRF minus Cleanlab | +0.0023 | [+0.0017, +0.0029] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus Deep k-NN | +0.0245 | [+0.0236, +0.0256] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus Loss self-confidence | +0.0108 | [+0.0102, +0.0114] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus Random | +0.4475 | [+0.4456, +0.4495] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus RRF V1+V2 | +0.0057 | [+0.0053, +0.0061] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus RRF V1+V2(B)+V3 | -0.0006 | [-0.0008, -0.0003] | 1/9 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus RRF V1+V3 | +0.0018 | [+0.0015, +0.0023] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus RRF V2+V3 | +0.0018 | [+0.0015, +0.0021] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus SimiFeat-R | +0.0186 | [+0.0177, +0.0195] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus V1 | +0.0108 | [+0.0102, +0.0114] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus V2 | +0.0238 | [+0.0229, +0.0248] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus V2 (backbone B) | +0.0218 | [+0.0211, +0.0227] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | RRF minus V3 | +0.0027 | [+0.0020, +0.0036] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus Cleanlab | +0.0068 | [+0.0054, +0.0080] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus Deep k-NN | +0.0503 | [+0.0487, +0.0521] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus Loss self-confidence | +0.0236 | [+0.0226, +0.0246] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus Random | +0.5717 | [+0.5690, +0.5746] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus RRF V1+V2 | +0.0102 | [+0.0096, +0.0109] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus RRF V1+V2(B)+V3 | -0.0010 | [-0.0016, -0.0005] | 1/9 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus RRF V1+V3 | +0.0051 | [+0.0047, +0.0055] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus RRF V2+V3 | +0.0006 | [-0.0000, +0.0012] | 8/2 | 0.1113 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus SimiFeat-R | +0.0248 | [+0.0233, +0.0264] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus V1 | +0.0236 | [+0.0226, +0.0246] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus V2 | +0.0370 | [+0.0356, +0.0387] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus V2 (backbone B) | +0.0326 | [+0.0305, +0.0344] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auprc | RRF minus V3 | +0.0036 | [+0.0026, +0.0047] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus Cleanlab | -0.0200 | [-0.0221, -0.0183] | 0/10 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus Deep k-NN | +0.0126 | [+0.0100, +0.0153] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus Loss self-confidence | +0.0108 | [+0.0097, +0.0121] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus Random | +0.5861 | [+0.5816, +0.5910] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus RRF V1+V2 | +0.0073 | [+0.0063, +0.0085] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus RRF V1+V2(B)+V3 | +0.0020 | [+0.0006, +0.0034] | 8/2 | 0.1016 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus RRF V1+V3 | +0.0037 | [+0.0021, +0.0053] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus RRF V2+V3 | +0.0008 | [-0.0006, +0.0022] | 6/4 | 0.3184 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus SimiFeat-R | -0.0065 | [-0.0089, -0.0042] | 0/10 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus V1 | +0.0108 | [+0.0097, +0.0121] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus V2 | +0.0058 | [+0.0035, +0.0082] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus V2 (backbone B) | +0.0047 | [+0.0014, +0.0080] | 8/2 | 0.1016 | regenerated paired_vs_datadoctor.csv |
| precision_at_5pct | RRF minus V3 | -0.0027 | [-0.0048, -0.0005] | 4/6 | 0.1133 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus Cleanlab | -0.0001 | [-0.0007, +0.0005] | 5/5 | 1 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus Deep k-NN | +0.0062 | [+0.0055, +0.0070] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus Loss self-confidence | +0.0040 | [+0.0036, +0.0045] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus Random | +0.1908 | [+0.1893, +0.1923] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus RRF V1+V2 | +0.0029 | [+0.0026, +0.0033] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus RRF V1+V2(B)+V3 | +0.0009 | [+0.0005, +0.0013] | 9/1 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus RRF V1+V3 | +0.0014 | [+0.0010, +0.0018] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus RRF V2+V3 | +0.0007 | [+0.0003, +0.0011] | 8/2 | 0.04688 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus SimiFeat-R | +0.0002 | [-0.0006, +0.0009] | 6/4 | 1 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus V1 | +0.0040 | [+0.0036, +0.0045] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus V2 | +0.0039 | [+0.0033, +0.0046] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus V2 (backbone B) | +0.0038 | [+0.0029, +0.0046] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| recall_at_5pct | RRF minus V3 | -0.0006 | [-0.0011, -0.0000] | 3/7 | 0.2695 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus Cleanlab | +0.0181 | [+0.0170, +0.0192] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus Deep k-NN | +0.0415 | [+0.0396, +0.0433] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus Loss self-confidence | +0.0288 | [+0.0279, +0.0297] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus Random | +0.5500 | [+0.5480, +0.5519] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus RRF V1+V2 | +0.0105 | [+0.0099, +0.0112] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus RRF V1+V2(B)+V3 | -0.0022 | [-0.0025, -0.0019] | 0/10 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus RRF V1+V3 | +0.0076 | [+0.0071, +0.0080] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus RRF V2+V3 | +0.0025 | [+0.0017, +0.0033] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus SimiFeat-R | +0.0300 | [+0.0286, +0.0313] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus V1 | +0.0288 | [+0.0279, +0.0297] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus V2 | +0.0399 | [+0.0384, +0.0414] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus V2 (backbone B) | +0.0339 | [+0.0327, +0.0352] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| f1_at_estimated_noise_rate | RRF minus V3 | +0.0099 | [+0.0090, +0.0107] | 10/0 | 0.02734 | regenerated paired_vs_datadoctor.csv |
| auroc | Mean percentile minus RRF (new direction) | +0.0049 | [+0.0048, +0.0050] | 10/0 | 0.02734 | new direction; same two-sided Holm family |
| auprc | Mean percentile minus RRF (new direction) | +0.0215 | [+0.0208, +0.0223] | 10/0 | 0.02734 | new direction; same two-sided Holm family |
| precision_at_5pct | Mean percentile minus RRF (new direction) | +0.0267 | [+0.0257, +0.0278] | 10/0 | 0.02734 | new direction; same two-sided Holm family |
| recall_at_5pct | Mean percentile minus RRF (new direction) | +0.0085 | [+0.0081, +0.0088] | 10/0 | 0.02734 | new direction; same two-sided Holm family |
| f1_at_estimated_noise_rate | Mean percentile minus RRF (new direction) | +0.0048 | [+0.0045, +0.0050] | 10/0 | 0.02734 | new direction; same two-sided Holm family |

*10 independent seeds and 90 condition-seed observations (9 conditions x 10 seeds); paired within condition then averaged within seed. Existing approximate seed-bootstrap CIs and Holm p-values are from regenerated paired_vs_datadoctor.csv. New mean-percentile row reverses the existing RRF minus mean-percentile paired contrast; two-sided p and Holm p are unchanged.*

*Sources: reports/full/stats/paired_vs_datadoctor.csv and reports/full/method_results.csv.*

## 4. Fusion ablation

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

## 5. View independence

| Sample subset | View pair | Mean Spearman rho +/- 95% CI half-width |
| --- | --- | --- |
| Clean | V1-V2 | 0.4854 +/- 0.0042 |
| Clean | V1-V3 | 0.7341 +/- 0.0032 |
| Clean | V2-V3 | 0.4707 +/- 0.0046 |
| Clean | Mean of 3 pairs | 0.5634 +/- 0.0037 |
| Noisy | V1-V2 | 0.3533 +/- 0.0076 |
| Noisy | V1-V3 | 0.6726 +/- 0.0064 |
| Noisy | V2-V3 | 0.3347 +/- 0.0078 |
| Noisy | Mean of 3 pairs | 0.4535 +/- 0.0066 |

*10 seeds; 90 cell-seed runs. Each pair is averaged over nine conditions within seed, then across seeds; mean row averages V1-V2, V1-V3, and V2-V3.*

*Source: reports/full/spearman.csv.*

## 6. Routing

| Default pairwise-router bucket | Mean samples per cell +/- 95% CI half-width | True-noise rate +/- 95% CI half-width |
| --- | --- | --- |
| Auto flag | 1267.8025 +/- 9.7916 | 0.8650 +/- 0.0042 |
| LLM judge | 133.4321 +/- 1.7453 | 0.3467 +/- 0.0244 |
| Human queue | 10738.6667 +/- 35.6630 | 0.3136 +/- 0.0011 |
| Auto clear | 7860.0988 +/- 37.3814 | 0.0114 +/- 0.0005 |

*Default pairwise_v1v2 router at 2% budget, n_train=20,000/cell. 9 seeds (43-51) / 81 cell-seed runs; seed 42 is the validation seed and excluded from router comparisons. Average nine conditions within each seed, then t-based 95% CI.*

### Equal-size routing strategies

| Equal-size strategy | Precision +/- 95% CI half-width | Recall +/- 95% CI half-width |
| --- | --- | --- |
| Disagreement | 0.3323 +/- 0.0092 | 0.0114 +/- 0.0002 |
| Top-B RRF | 0.7199 +/- 0.0676 | 0.0137 +/- 0.0003 |
| Random-B | 0.2506 +/- 0.0698 | 0.0068 +/- 0.0002 |

*Default pairwise router; the three strategies use the same n_routed in each cell. 9 seeds (43-51) and 81 cell-seed runs (9 conditions x 9 seeds); CIs are t-based over seed-level averages.*

### Pooled paired routing tests

| Metric | Pooled contrast | Mean difference | 95% seed-bootstrap CI | Wins/losses | Holm p |
| --- | --- | --- | --- | --- | --- |
| precision | Disagreement minus Top-B RRF | -0.3631 | [-0.3853, -0.3394] | 0/9 | 0.007812 |
| precision | Disagreement minus Random-B | +0.1500 | [+0.1383, +0.1606] | 9/0 | 0.007812 |
| recall | Disagreement minus Top-B RRF | -0.0043 | [-0.0047, -0.0039] | 0/9 | 0.007812 |
| recall | Disagreement minus Random-B | +0.0073 | [+0.0072, +0.0074] | 9/0 | 0.007812 |

*Difference is disagreement minus comparator, averaged over the nine conditions within each of 9 independent seeds (81 condition-seed observations). CIs are 10,000-draw seed bootstrap; p is exact two-sided sign-flip; Holm adjustment across two contrasts per metric. These comparisons use seeds 43-51; seed 42 is held out as the router validation seed, matching `stats/routing_paired.csv`.*

*Source: reports/full/routing_results.csv and reports/full/stats/routing_paired.csv.*

## 7. Budget curves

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

*10 seeds / 90 cell-seed runs per curve; average nine conditions within seed, then t-based 95% CI across seeds. Budget 0 is no-repair accuracy. The clean-label reference was computed once with backbone A, the same fixed train/test split, and clean training labels from the cached embedding and dataset artifacts; it is not a grid result and has no seed-level CI.*

*Source: reports/full/budget_curves.csv.*

### Cell diagnostic: asymmetric noise, 20%, seed 42 (oracle relabel)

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

*The shared 0% no-repair accuracy for this cell is 0.875526. Repaired-sample counts are floor(budget x 20,000); true-noisy counts are recovered from the saved R(b) and the cell's 4,000 known noisy training labels. The clean-label reference accuracy is 0.890263 on the same fixed split and cached backbone A embeddings.*

## 8. k/kappa ablation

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

## 9. Eta estimation

| Noise type | Rate | eta_true +/- 95% CI half-width | eta_hat +/- 95% CI half-width | |eta_hat - eta_true| +/- 95% CI half-width |
| --- | --- | --- | --- | --- |
| asymmetric | 10% | 0.1000 +/- 0.0000 | 0.1496 +/- 0.0011 | 0.0496 +/- 0.0011 |
| asymmetric | 20% | 0.2000 +/- 0.0000 | 0.2503 +/- 0.0015 | 0.0503 +/- 0.0015 |
| asymmetric | 40% | 0.4000 +/- 0.0000 | 0.4582 +/- 0.0017 | 0.0582 +/- 0.0017 |
| idn | 10% | 0.1000 +/- 0.0000 | 0.1460 +/- 0.0022 | 0.0460 +/- 0.0022 |
| idn | 20% | 0.2000 +/- 0.0000 | 0.2410 +/- 0.0039 | 0.0410 +/- 0.0039 |
| idn | 40% | 0.4000 +/- 0.0000 | 0.4217 +/- 0.0050 | 0.0217 +/- 0.0050 |
| symmetric | 10% | 0.1000 +/- 0.0000 | 0.1468 +/- 0.0013 | 0.0468 +/- 0.0013 |
| symmetric | 20% | 0.2000 +/- 0.0000 | 0.2465 +/- 0.0020 | 0.0465 +/- 0.0020 |
| symmetric | 40% | 0.4000 +/- 0.0000 | 0.4475 +/- 0.0018 | 0.0475 +/- 0.0018 |

*Default RRF row per condition; 10 seeds / 10 cells per row, 90 cells total. t-based 95% CIs across seeds; eta_hat is cell-level and shared by methods.*

*Source: reports/full/method_results.csv.*


## 10. CIFAR-10N detection metrics by label set

| Label set | Method | Seeds | AUROC (mean &plusmn; 95% CI half-width) | AUPRC (mean &plusmn; 95% CI half-width) | Precision@5% (mean &plusmn; 95% CI half-width) | Recall@5% (mean &plusmn; 95% CI half-width) | F1@eta_hat (mean &plusmn; 95% CI half-width) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Aggre label | DataDoctor RRF (V1+V2+V3) | 10 | 0.9928 &plusmn; 0.0000 | 0.9536 &plusmn; 0.0002 | 0.9912 &plusmn; 0.0003 | 0.5501 &plusmn; 0.0002 | 0.7275 &plusmn; 0.0018 |
| Aggre label | Mean percentile | 10 | 0.9930 &plusmn; 0.0000 | 0.9564 &plusmn; 0.0002 | 0.9934 &plusmn; 0.0003 | 0.5513 &plusmn; 0.0002 | 0.7291 &plusmn; 0.0015 |
| Aggre label | V1 | 10 | 0.9888 &plusmn; 0.0001 | 0.9306 &plusmn; 0.0005 | 0.9848 &plusmn; 0.0005 | 0.5465 &plusmn; 0.0003 | 0.7217 &plusmn; 0.0015 |
| Aggre label | V2 | 10 | 0.9906 &plusmn; 0.0000 | 0.9301 &plusmn; 0.0000 | 0.9700 &plusmn; 0.0000 | 0.5383 &plusmn; 0.0000 | 0.7094 &plusmn; 0.0017 |
| Aggre label | V2 (backbone B) | 10 | 0.9763 &plusmn; 0.0000 | 0.8205 &plusmn; 0.0000 | 0.8960 &plusmn; 0.0000 | 0.4972 &plusmn; 0.0000 | 0.6551 &plusmn; 0.0015 |
| Aggre label | V3 | 10 | 0.9783 &plusmn; 0.0001 | 0.8731 &plusmn; 0.0008 | 0.9448 &plusmn; 0.0018 | 0.5243 &plusmn; 0.0010 | 0.6892 &plusmn; 0.0015 |
| Aggre label | RRF V1+V2 | 10 | 0.9922 &plusmn; 0.0000 | 0.9489 &plusmn; 0.0002 | 0.9829 &plusmn; 0.0003 | 0.5455 &plusmn; 0.0002 | 0.7190 &plusmn; 0.0014 |
| Aggre label | RRF V1+V3 | 10 | 0.9900 &plusmn; 0.0001 | 0.9369 &plusmn; 0.0004 | 0.9865 &plusmn; 0.0004 | 0.5475 &plusmn; 0.0002 | 0.7235 &plusmn; 0.0017 |
| Aggre label | RRF V2+V3 | 10 | 0.9917 &plusmn; 0.0000 | 0.9458 &plusmn; 0.0003 | 0.9867 &plusmn; 0.0004 | 0.5476 &plusmn; 0.0002 | 0.7230 &plusmn; 0.0015 |
| Aggre label | RRF V1+V2(B)+V3 | 10 | 0.9888 &plusmn; 0.0000 | 0.9244 &plusmn; 0.0003 | 0.9789 &plusmn; 0.0005 | 0.5432 &plusmn; 0.0003 | 0.7147 &plusmn; 0.0012 |
| Aggre label | Cleanlab | 10 | 0.9894 &plusmn; 0.0001 | 0.9304 &plusmn; 0.0007 | 0.9775 &plusmn; 0.0009 | 0.5425 &plusmn; 0.0005 | 0.7157 &plusmn; 0.0013 |
| Aggre label | Deep k-NN | 10 | 0.9905 &plusmn; 0.0000 | 0.9220 &plusmn; 0.0000 | 0.9688 &plusmn; 0.0000 | 0.5376 &plusmn; 0.0000 | 0.7104 &plusmn; 0.0016 |
| Aggre label | SimiFeat-R | 10 | 0.9912 &plusmn; 0.0000 | 0.9345 &plusmn; 0.0000 | 0.9692 &plusmn; 0.0000 | 0.5378 &plusmn; 0.0000 | 0.7122 &plusmn; 0.0017 |
| Aggre label | Loss self-confidence | 10 | 0.9888 &plusmn; 0.0001 | 0.9306 &plusmn; 0.0005 | 0.9848 &plusmn; 0.0005 | 0.5465 &plusmn; 0.0003 | 0.7217 &plusmn; 0.0015 |
| Aggre label | Random | 10 | 0.4985 &plusmn; 0.0029 | 0.0900 &plusmn; 0.0007 | 0.0888 &plusmn; 0.0036 | 0.0493 &plusmn; 0.0020 | 0.0655 &plusmn; 0.0025 |
| Random label 1 | DataDoctor RRF (V1+V2+V3) | 10 | 0.9952 &plusmn; 0.0000 | 0.9813 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.2901 &plusmn; 0.0000 | 0.8740 &plusmn; 0.0006 |
| Random label 1 | Mean percentile | 10 | 0.9955 &plusmn; 0.0000 | 0.9829 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.2901 &plusmn; 0.0000 | 0.8776 &plusmn; 0.0005 |
| Random label 1 | V1 | 10 | 0.9919 &plusmn; 0.0001 | 0.9701 &plusmn; 0.0004 | 1.0000 &plusmn; 0.0000 | 0.2901 &plusmn; 0.0000 | 0.8644 &plusmn; 0.0004 |
| Random label 1 | V2 | 10 | 0.9926 &plusmn; 0.0000 | 0.9680 &plusmn; 0.0000 | 0.9872 &plusmn; 0.0000 | 0.2864 &plusmn; 0.0000 | 0.8611 &plusmn; 0.0007 |
| Random label 1 | V2 (backbone B) | 10 | 0.9807 &plusmn; 0.0000 | 0.9096 &plusmn; 0.0000 | 0.9540 &plusmn; 0.0000 | 0.2768 &plusmn; 0.0000 | 0.8121 &plusmn; 0.0004 |
| Random label 1 | V3 | 10 | 0.9853 &plusmn; 0.0000 | 0.9462 &plusmn; 0.0001 | 0.9996 &plusmn; 0.0001 | 0.2900 &plusmn; 0.0000 | 0.8377 &plusmn; 0.0005 |
| Random label 1 | RRF V1+V2 | 10 | 0.9945 &plusmn; 0.0000 | 0.9784 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.2901 &plusmn; 0.0000 | 0.8692 &plusmn; 0.0006 |
| Random label 1 | RRF V1+V3 | 10 | 0.9934 &plusmn; 0.0000 | 0.9746 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.2901 &plusmn; 0.0000 | 0.8688 &plusmn; 0.0005 |
| Random label 1 | RRF V2+V3 | 10 | 0.9945 &plusmn; 0.0000 | 0.9782 &plusmn; 0.0000 | 0.9998 &plusmn; 0.0001 | 0.2901 &plusmn; 0.0000 | 0.8697 &plusmn; 0.0007 |
| Random label 1 | RRF V1+V2(B)+V3 | 10 | 0.9918 &plusmn; 0.0000 | 0.9659 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.2901 &plusmn; 0.0000 | 0.8517 &plusmn; 0.0007 |
| Random label 1 | Cleanlab | 10 | 0.9933 &plusmn; 0.0001 | 0.9756 &plusmn; 0.0003 | 1.0000 &plusmn; 0.0001 | 0.2901 &plusmn; 0.0000 | 0.8702 &plusmn; 0.0007 |
| Random label 1 | Deep k-NN | 10 | 0.9925 &plusmn; 0.0000 | 0.9629 &plusmn; 0.0000 | 0.9872 &plusmn; 0.0000 | 0.2864 &plusmn; 0.0000 | 0.8607 &plusmn; 0.0007 |
| Random label 1 | SimiFeat-R | 10 | 0.9935 &plusmn; 0.0000 | 0.9717 &plusmn; 0.0000 | 0.9872 &plusmn; 0.0000 | 0.2864 &plusmn; 0.0000 | 0.8646 &plusmn; 0.0007 |
| Random label 1 | Loss self-confidence | 10 | 0.9919 &plusmn; 0.0001 | 0.9701 &plusmn; 0.0004 | 1.0000 &plusmn; 0.0000 | 0.2901 &plusmn; 0.0000 | 0.8644 &plusmn; 0.0004 |
| Random label 1 | Random | 10 | 0.5008 &plusmn; 0.0020 | 0.1727 &plusmn; 0.0011 | 0.1692 &plusmn; 0.0090 | 0.0491 &plusmn; 0.0026 | 0.1536 &plusmn; 0.0033 |
| Worse label | DataDoctor RRF (V1+V2+V3) | 10 | 0.9908 &plusmn; 0.0000 | 0.9867 &plusmn; 0.0000 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9156 &plusmn; 0.0002 |
| Worse label | Mean percentile | 10 | 0.9918 &plusmn; 0.0000 | 0.9883 &plusmn; 0.0000 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9193 &plusmn; 0.0002 |
| Worse label | V1 | 10 | 0.9844 &plusmn; 0.0001 | 0.9784 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9007 &plusmn; 0.0004 |
| Worse label | V2 | 10 | 0.9834 &plusmn; 0.0000 | 0.9765 &plusmn; 0.0000 | 0.9960 &plusmn; 0.0000 | 0.1239 &plusmn; 0.0000 | 0.9053 &plusmn; 0.0001 |
| Worse label | V2 (backbone B) | 10 | 0.9701 &plusmn; 0.0000 | 0.9528 &plusmn; 0.0000 | 0.9880 &plusmn; 0.0000 | 0.1229 &plusmn; 0.0000 | 0.8755 &plusmn; 0.0001 |
| Worse label | V3 | 10 | 0.9796 &plusmn; 0.0000 | 0.9704 &plusmn; 0.0000 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.8825 &plusmn; 0.0002 |
| Worse label | RRF V1+V2 | 10 | 0.9889 &plusmn; 0.0000 | 0.9844 &plusmn; 0.0000 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9128 &plusmn; 0.0002 |
| Worse label | RRF V1+V3 | 10 | 0.9878 &plusmn; 0.0000 | 0.9825 &plusmn; 0.0000 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9049 &plusmn; 0.0002 |
| Worse label | RRF V2+V3 | 10 | 0.9895 &plusmn; 0.0000 | 0.9850 &plusmn; 0.0000 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9124 &plusmn; 0.0003 |
| Worse label | RRF V1+V2(B)+V3 | 10 | 0.9864 &plusmn; 0.0000 | 0.9795 &plusmn; 0.0000 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9019 &plusmn; 0.0002 |
| Worse label | Cleanlab | 10 | 0.9891 &plusmn; 0.0001 | 0.9852 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9186 &plusmn; 0.0004 |
| Worse label | Deep k-NN | 10 | 0.9834 &plusmn; 0.0000 | 0.9716 &plusmn; 0.0000 | 0.9960 &plusmn; 0.0000 | 0.1239 &plusmn; 0.0000 | 0.9060 &plusmn; 0.0001 |
| Worse label | SimiFeat-R | 10 | 0.9869 &plusmn; 0.0000 | 0.9814 &plusmn; 0.0000 | 0.9960 &plusmn; 0.0000 | 0.1239 &plusmn; 0.0000 | 0.9149 &plusmn; 0.0001 |
| Worse label | Loss self-confidence | 10 | 0.9844 &plusmn; 0.0001 | 0.9784 &plusmn; 0.0001 | 1.0000 &plusmn; 0.0000 | 0.1244 &plusmn; 0.0000 | 0.9007 &plusmn; 0.0004 |
| Worse label | Random | 10 | 0.5001 &plusmn; 0.0015 | 0.4018 &plusmn; 0.0014 | 0.3986 &plusmn; 0.0075 | 0.0496 &plusmn; 0.0009 | 0.3793 &plusmn; 0.0019 |

*CIFAR-10N; default k=15, kappa=60. Each method/label-set row averages 10 seeds; 30 cells per method across the three label sets, 30 distinct cells total per method. CIs use the seed as the independent unit.* CIFAR-10N labels and embeddings are fixed; seeds vary only the out-of-fold partition, so seed-level CIs and p-values reflect fold variability, not independent data replicates. Among the 15 methods, zero-variance method counts (AUROC, AUPRC, Precision@5%, Recall@5%, F1@eta_hat) are Aggre label 1, 4, 0, 3, 0; Random label 1 2, 1, 10, 1, 0; Worse label 2, 3, 10, 3, 0.

*Source: `reports/full/method_results.csv`.*

## 11. CIFAR-10N pooled paired significance

| Metric | Comparison (RRF - comparator) | Mean difference | 95% seed-bootstrap CI | Wins/losses by seed | Exact sign-flip p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| auprc | RRF - Cleanlab | +0.0101 | [+0.0099, +0.0103] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - Deep k-NN | +0.0217 | [+0.0216, +0.0217] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - Loss self-confidence | +0.0142 | [+0.0140, +0.0143] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - Mean percentile | -0.0020 | [-0.0020, -0.0020] | 0/10 | 0.001953 | 0.02734 |
| auprc | RRF - RRF V1+V2 | +0.0033 | [+0.0032, +0.0034] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - RRF V1+V2(B)+V3 | +0.0173 | [+0.0173, +0.0173] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - RRF V1+V3 | +0.0092 | [+0.0091, +0.0093] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - RRF V2+V3 | +0.0042 | [+0.0042, +0.0043] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - Random | +0.7524 | [+0.7517, +0.7531] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - SimiFeat-R | +0.0113 | [+0.0112, +0.0114] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - V1 | +0.0142 | [+0.0140, +0.0143] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - V2 | +0.0156 | [+0.0156, +0.0157] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - V2 (backbone B) | +0.0796 | [+0.0795, +0.0796] | 10/0 | 0.001953 | 0.02734 |
| auprc | RRF - V3 | +0.0440 | [+0.0438, +0.0442] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - Cleanlab | +0.0024 | [+0.0023, +0.0024] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - Deep k-NN | +0.0041 | [+0.0041, +0.0041] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - Loss self-confidence | +0.0046 | [+0.0045, +0.0046] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - Mean percentile | -0.0005 | [-0.0005, -0.0005] | 0/10 | 0.001953 | 0.02734 |
| auroc | RRF - RRF V1+V2 | +0.0011 | [+0.0011, +0.0011] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - RRF V1+V2(B)+V3 | +0.0039 | [+0.0039, +0.0039] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - RRF V1+V3 | +0.0025 | [+0.0025, +0.0025] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - RRF V2+V3 | +0.0010 | [+0.0010, +0.0010] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - Random | +0.4932 | [+0.4917, +0.4947] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - SimiFeat-R | +0.0024 | [+0.0024, +0.0024] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - V1 | +0.0046 | [+0.0045, +0.0046] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - V2 | +0.0041 | [+0.0040, +0.0041] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - V2 (backbone B) | +0.0173 | [+0.0172, +0.0173] | 10/0 | 0.001953 | 0.02734 |
| auroc | RRF - V3 | +0.0119 | [+0.0118, +0.0119] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - Cleanlab | +0.0042 | [+0.0039, +0.0045] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - Deep k-NN | +0.0133 | [+0.0133, +0.0134] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - Loss self-confidence | +0.0101 | [+0.0098, +0.0104] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - Mean percentile | -0.0030 | [-0.0031, -0.0029] | 0/10 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - RRF V1+V2 | +0.0054 | [+0.0052, +0.0056] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - RRF V1+V2(B)+V3 | +0.0162 | [+0.0160, +0.0165] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - RRF V1+V3 | +0.0066 | [+0.0064, +0.0069] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - RRF V2+V3 | +0.0040 | [+0.0039, +0.0041] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - Random | +0.6396 | [+0.6381, +0.6414] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - SimiFeat-R | +0.0085 | [+0.0084, +0.0085] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - V1 | +0.0101 | [+0.0098, +0.0104] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - V2 | +0.0138 | [+0.0137, +0.0139] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - V2 (backbone B) | +0.0581 | [+0.0580, +0.0583] | 10/0 | 0.001953 | 0.02734 |
| f1 at estimated noise rate | RRF - V3 | +0.0359 | [+0.0356, +0.0362] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - Cleanlab | +0.0046 | [+0.0044, +0.0048] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - Deep k-NN | +0.0131 | [+0.0130, +0.0132] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - Loss self-confidence | +0.0021 | [+0.0020, +0.0023] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - Mean percentile | -0.0007 | [-0.0009, -0.0006] | 0/10 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - RRF V1+V2 | +0.0028 | [+0.0027, +0.0028] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - RRF V1+V2(B)+V3 | +0.0041 | [+0.0039, +0.0043] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - RRF V1+V3 | +0.0016 | [+0.0014, +0.0017] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - RRF V2+V3 | +0.0016 | [+0.0015, +0.0017] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - Random | +0.7782 | [+0.7732, +0.7830] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - SimiFeat-R | +0.0129 | [+0.0129, +0.0130] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - V1 | +0.0021 | [+0.0020, +0.0023] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - V2 | +0.0127 | [+0.0126, +0.0128] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - V2 (backbone B) | +0.0511 | [+0.0510, +0.0512] | 10/0 | 0.001953 | 0.02734 |
| precision at 5pct | RRF - V3 | +0.0156 | [+0.0152, +0.0161] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - Cleanlab | +0.0025 | [+0.0024, +0.0027] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - Deep k-NN | +0.0056 | [+0.0055, +0.0056] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - Loss self-confidence | +0.0012 | [+0.0011, +0.0013] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - Mean percentile | -0.0004 | [-0.0005, -0.0003] | 0/10 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - RRF V1+V2 | +0.0015 | [+0.0015, +0.0016] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - RRF V1+V2(B)+V3 | +0.0023 | [+0.0022, +0.0024] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - RRF V1+V3 | +0.0009 | [+0.0008, +0.0010] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - RRF V2+V3 | +0.0009 | [+0.0008, +0.0009] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - Random | +0.2722 | [+0.2708, +0.2736] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - SimiFeat-R | +0.0055 | [+0.0054, +0.0055] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - V1 | +0.0012 | [+0.0011, +0.0013] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - V2 | +0.0053 | [+0.0053, +0.0054] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - V2 (backbone B) | +0.0226 | [+0.0225, +0.0226] | 10/0 | 0.001953 | 0.02734 |
| recall at 5pct | RRF - V3 | +0.0086 | [+0.0084, +0.0089] | 10/0 | 0.001953 | 0.02734 |

*CIFAR-10N; paired over the three label sets within each seed (10 independent seeds, 30 cells). CIs are aggregate seed-bootstrap intervals; exact two-sided sign-flip p-values and Holm correction are from `stats/paired_vs_datadoctor.csv`.* CIFAR-10N labels and embeddings are fixed; seeds vary only the out-of-fold partition, so seed-level CIs and p-values reflect fold variability, not independent data replicates.

## 12. CIFAR-10N eta estimate by label set

| Label set | Seeds | eta_true (mean &plusmn; 95% CI half-width) | eta_hat (mean &plusmn; 95% CI half-width) | abs(eta_hat - eta_true) (mean &plusmn; 95% CI half-width) |
| --- | --- | --- | --- | --- |
| Aggre label | 10 | 0.0901 &plusmn; 0.0000 | 0.0525 &plusmn; 0.0002 | 0.0376 &plusmn; 0.0002 |
| Random label 1 | 10 | 0.1723 &plusmn; 0.0000 | 0.1376 &plusmn; 0.0002 | 0.0347 &plusmn; 0.0002 |
| Worse label | 10 | 0.4021 &plusmn; 0.0000 | 0.3588 &plusmn; 0.0002 | 0.0433 &plusmn; 0.0002 |

*CIFAR-10N default RRF (k=15, kappa=60); 10 seeds per label set, 30 cells total. t-based 95% CIs across seeds.* CIFAR-10N labels and embeddings are fixed; seeds vary only the out-of-fold partition, so seed-level CIs and p-values reflect fold variability, not independent data replicates.

*Source: `reports/full/method_results.csv`.*
