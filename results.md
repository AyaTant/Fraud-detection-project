| resampling            | model               |   pr_auc |   roc_auc |   tpr_at_5pct_fpr |   recall_fraud |   precision_fraud |   f2_fraud |    fpr |   fit_seconds |
|:----------------------|:--------------------|---------:|----------:|------------------:|---------------:|------------------:|-----------:|-------:|--------------:|
| None (baseline)       | Logistic Regression |   0.1259 |    0.872  |            0.5012 |         0.0123 |            0.5306 |     0.0153 | 0.0001 |           0.6 |
| Random over-sampling  | Logistic Regression |   0.1212 |    0.8718 |            0.4917 |         0.7781 |            0.0421 |     0.1731 | 0.1886 |           1   |
| Class weights         | Logistic Regression |   0.1212 |    0.8718 |            0.4917 |         0.7795 |            0.0422 |     0.1734 | 0.1886 |           0.8 |
| Random under-sampling | Logistic Regression |   0.1181 |    0.8703 |            0.4832 |         0.7819 |            0.0415 |     0.1713 | 0.1923 |           0.2 |
| None (baseline)       | Random Forest       |   0.1135 |    0.8266 |            0.453  |         0.0005 |            0.5    |     0.0006 | 0      |          17.3 |
| Random over-sampling  | Random Forest       |   0.0958 |    0.8314 |            0.4517 |         0.0057 |            0.3    |     0.0071 | 0.0001 |          26.9 |
| Random under-sampling | Random Forest       |   0.0943 |    0.8672 |            0.4636 |         0.7833 |            0.0392 |     0.1633 | 0.2046 |           1.2 |
| Class weights         | Random Forest       |   0.0921 |    0.8175 |            0.4406 |         0.0014 |            0.375  |     0.0018 | 0      |          16   |