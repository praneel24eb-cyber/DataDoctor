## CIFAR-10N eta estimate by label set

| Label set | Seeds | eta_true (mean &plusmn; 95% CI half-width) | eta_hat (mean &plusmn; 95% CI half-width) | abs(eta_hat - eta_true) (mean &plusmn; 95% CI half-width) |
| --- | --- | --- | --- | --- |
| Aggre label | 10 | 0.0901 &plusmn; 0.0000 | 0.0525 &plusmn; 0.0002 | 0.0376 &plusmn; 0.0002 |
| Random label 1 | 10 | 0.1723 &plusmn; 0.0000 | 0.1376 &plusmn; 0.0002 | 0.0347 &plusmn; 0.0002 |
| Worse label | 10 | 0.4021 &plusmn; 0.0000 | 0.3588 &plusmn; 0.0002 | 0.0433 &plusmn; 0.0002 |

*CIFAR-10N default RRF (k=15, kappa=60); 10 seeds per label set, 30 cells total. t-based 95% CIs across seeds.* CIFAR-10N labels and embeddings are fixed; seeds vary only the out-of-fold partition, so seed-level CIs and p-values reflect fold variability, not independent data replicates.

*Source: `reports/full/method_results.csv`.*
