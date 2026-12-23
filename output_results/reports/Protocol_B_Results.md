# Protocol B Results — Student-Wise Disjoint Evaluation (80% / 10% / 10%)

**Evaluation Design:** Strict user-disjoint split (`seed=42`) of `10,000` sampled students where **zero students appear in more than one partition**:
- **Train:** `925,220` interactions (`8,000` students)
- **Validation:** `104,727` interactions (`1,000` students)
- **Held-Out Test:** `114,101` interactions (`1,000` previously unseen students; `74,099` Correct `64.94%` vs `40,002` Incorrect `35.06%`)

## 1. Held-Out Test Metrics (Protocol B)

Full CSV: [`../tables/Protocol_B_Metrics.csv`](../tables/Protocol_B_Metrics.csv).

| Stage | Model | Thr | Acc | Prec | Rec | Spec | F1 | Macro F1 | Bal Acc | MCC | ROC-AUC | PR-AUC | Log Loss | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (10f) | Dummy Majority | 0.50 | 0.6494 | 0.6494 | 1.0000 | 0.0000 | 0.7874 | 0.3937 | 0.5000 | 0.0000 | 0.5000 | 0.6494 | 4.8435 | 0.3506 | 0.3506 |
| Baseline (10f) | Logistic Regression | 0.50 | 0.6253 | 0.7218 | 0.6885 | 0.5083 | 0.7048 | 0.5961 | 0.5984 | 0.1935 | 0.6329 | 0.7375 | 0.6664 | 0.2353 | 0.1355 |
| Baseline (10f) | Random Forest | 0.50 | 0.6378 | 0.7381 | 0.6854 | 0.5495 | 0.7108 | 0.6131 | 0.6175 | 0.2291 | 0.6638 | 0.7707 | 0.6401 | 0.2245 | 0.1203 |
| Baseline (10f) | XGBoost | 0.50 | 0.6299 | 0.7440 | 0.6557 | 0.5820 | 0.6970 | 0.6107 | 0.6189 | 0.2293 | 0.6661 | 0.7728 | 0.6450 | 0.2269 | 0.1303 |
| Baseline (10f) | LightGBM | 0.50 | 0.6301 | 0.7433 | 0.6575 | 0.5794 | 0.6978 | 0.6106 | 0.6184 | 0.2286 | 0.6654 | 0.7725 | 0.6448 | 0.2268 | 0.1297 |
| Tuned (24f) | Tuned LR | 0.50 | 0.6876 | 0.7790 | 0.7245 | 0.6193 | 0.7507 | 0.6662 | 0.6719 | 0.3354 | 0.7385 | 0.8275 | 0.6014 | 0.2049 | 0.1141 |
| Tuned (24f) | Tuned RF | 0.50 | 0.6963 | 0.7986 | 0.7119 | 0.6673 | 0.7528 | 0.6796 | 0.6896 | 0.3665 | 0.7599 | 0.8486 | 0.5695 | 0.1945 | 0.0916 |
| Tuned (24f) | Tuned XGBoost (Raw) | 0.50 | 0.6896 | **0.8098** | 0.6822 | **0.7032** | 0.7406 | 0.6771 | 0.6927 | 0.3695 | **0.7632** | **0.8504** | 0.5750 | 0.1970 | 0.1063 |
| Tuned (24f) | Tuned LightGBM | 0.50 | 0.6887 | 0.8090 | 0.6816 | 0.7019 | 0.7398 | 0.6762 | 0.6918 | 0.3676 | 0.7624 | 0.8498 | 0.5755 | 0.1972 | 0.1045 |
| Tuned + Platt | **Tuned XGBoost + Platt (Bal-Opt)** | **0.63** | 0.6944 | 0.8059 | 0.6974 | 0.6889 | 0.7477 | **0.6801** | **0.6931** | **0.3715** | **0.7632** | **0.8504** | **0.5439** | **0.1834** | **0.0076** |
| Tuned + Platt | Tuned XGBoost + Platt (F1-Opt) | 0.39 | **0.7105** | 0.7097 | **0.9378** | 0.2893 | **0.8080** | 0.6099 | 0.6136 | 0.3107 | **0.7632** | **0.8504** | **0.5439** | **0.1834** | **0.0076** |

## 2. Student-Cluster 95% Bootstrap Confidence Intervals (`1,000` Test Students)

To avoid overstating precision from within-student interaction correlation, bootstrap intervals resampled entire `user_id` clusters (`200` replicates):
- **Tuned XGBoost + Platt (`t=0.63`):** ROC-AUC `[0.7542, 0.7706]`, Balanced Accuracy `[0.6861, 0.6984]`, Accuracy `[0.6789, 0.7076]`, F1 `[0.7144, 0.7702]`.
- **Tuned XGBoost Raw (`t=0.50`):** ROC-AUC `[0.7542, 0.7706]`, Balanced Accuracy `[0.6850, 0.6989]`.
- **Tuned LightGBM Raw (`t=0.50`):** ROC-AUC `[0.7537, 0.7696]`, Balanced Accuracy `[0.6843, 0.6974]`.
- **Tuned Random Forest Raw (`t=0.50`):** ROC-AUC `[0.7511, 0.7680]`, Balanced Accuracy `[0.6828, 0.6953]`.
- **Tuned Logistic Regression (`t=0.50`):** ROC-AUC `[0.7268, 0.7503]`, Balanced Accuracy `[0.6630, 0.6813]`.

## 3. Paired Statistical Comparisons (Protocol B `.pkl` Artifacts)

- **Tuned XGBoost + Platt (`t=0.63`) vs Baseline XGBoost (`t=0.50`):** $\Delta\text{ROC-AUC} = +0.09711$ (`95% CI [0.09421, 0.10001]`, DeLong $z = 65.59$, $p < 10^{-300}$); Accuracy $+0.06453$ (McNemar $\chi^2 = 1830.86$, $p < 10^{-300}$).
- **Tuned XGBoost + Platt (`t=0.63`) vs Tuned XGBoost Raw (`t=0.50`):** McNemar $\chi^2 = 177.50$ ($p = 1.70 \times 10^{-40}$, $+0.00482$ accuracy gain) while holding ROC-AUC identical (`0.7632`).

## 4. Protocol B Confusion Matrices

All 11 Protocol B confusion matrix PNGs are stored under [`../confusion_matrices/protocol_B/`](../confusion_matrices/protocol_B/).

![Baseline XGBoost Protocol B](../confusion_matrices/protocol_B/cm_protocol_b_baseline_xgboost.png)
![Tuned XGBoost + Platt Bal-Opt Protocol B](../confusion_matrices/protocol_B/cm_protocol_b_tuned_xgboost_platt_t063.png)
![Tuned XGBoost + Platt F1-Opt Protocol B](../confusion_matrices/protocol_B/cm_protocol_b_tuned_xgboost_platt_t039.png)
