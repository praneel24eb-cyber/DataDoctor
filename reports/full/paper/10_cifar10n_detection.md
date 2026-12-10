## CIFAR-10N detection metrics by label set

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

*CIFAR-10N; default k=15, kappa=60. Each method/label-set row averages 10 seeds; 30 cells per method across the three label sets, 30 distinct cells total per method. CIs use the seed as the independent unit.* CIFAR-10N labels and embeddings are fixed; seeds vary only the out-of-fold partition, so seed-level CIs and p-values reflect fold variability, not independent data replicates. Zero-variance counts among 15 methods (AUROC, AUPRC, Precision@5%, Recall@5%, F1@eta_hat): Aggre label 1, 4, 0, 3, 0; Random label 1 2, 1, 10, 1, 0; Worse label 2, 3, 10, 3, 0.

*Source: `reports/full/method_results.csv`.*
