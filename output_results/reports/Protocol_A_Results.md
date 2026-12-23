# Protocol A Results — Chronological Evaluation (80% / 10% / 10%)

**Evaluation Design:** Global chronological split of all `1,144,048` clean interactions sorted monotonically by `(timestamp, user_id, solving_id)`:
- **Train:** `915,238` interactions (`8,630` students; `1492485431599` – `1564990809996` ms)
- **Validation:** `114,405` interactions (`1,014` students; `1564990836302` – `1569391843581` ms)
- **Held-Out Test:** `114,405` interactions (`946` students; `1569391843606` – `1575304280437` ms; `72,600` Correct `63.46%` vs `41,805` Incorrect `36.54%`)

*Protocol Caveat:* Protocol A strictly prevents temporal future leakage across the cohort timeline, though `946` test-period students can appear earlier in training/validation if active across multiple months. Student-wise unseen generalization is isolated separately in [`Protocol_B_Results.md`](Protocol_B_Results.md).

## 1. Held-Out Test Metrics (Protocol A)

Full CSV: [`../tables/Protocol_A_Metrics.csv`](../tables/Protocol_A_Metrics.csv).

| Stage | Model | Thr | Acc | Prec | Rec | Spec | F1 | Macro F1 | Bal Acc | MCC | ROC-AUC | PR-AUC | Log Loss | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (10f) | Dummy Majority | 0.50 | 0.6346 | 0.6346 | 1.0000 | 0.0000 | 0.7764 | 0.3882 | 0.5000 | 0.0000 | 0.5000 | 0.6346 | 5.0484 | 0.3654 | 0.3654 |
| Baseline (10f) | Logistic Regression | 0.50 | 0.6177 | 0.7024 | 0.6901 | 0.4922 | 0.6962 | 0.5905 | 0.5911 | 0.1811 | 0.6268 | 0.7256 | 0.6619 | 0.2341 | 0.1122 |
| Baseline (10f) | Random Forest | 0.50 | 0.6121 | 0.7225 | 0.6310 | 0.5792 | 0.6737 | 0.5977 | 0.6051 | 0.2037 | 0.6475 | 0.7509 | 0.6514 | 0.2300 | 0.1103 |
| Baseline (10f) | **XGBoost** | 0.50 | 0.6053 | 0.7314 | 0.5975 | 0.6190 | 0.6577 | 0.5959 | 0.6082 | 0.2086 | 0.6515 | 0.7559 | 0.6556 | 0.2321 | 0.1218 |
| Baseline (10f) | LightGBM | 0.50 | 0.6028 | 0.7323 | 0.5897 | 0.6256 | 0.6533 | 0.5942 | 0.6077 | 0.2074 | 0.6502 | 0.7556 | 0.6568 | 0.2327 | 0.1233 |
| Tuned (24f) | Tuned LR | 0.50 | 0.6790 | 0.7580 | 0.7260 | 0.5975 | 0.7417 | 0.6590 | 0.6617 | 0.3190 | 0.7185 | 0.7981 | 0.6091 | 0.2097 | 0.0973 |
| Tuned (24f) | Tuned RF | 0.50 | 0.6609 | 0.7839 | 0.6427 | 0.6924 | 0.7064 | 0.6525 | 0.6676 | 0.3230 | 0.7286 | 0.8181 | 0.6097 | 0.2115 | 0.1146 |
| Tuned (24f) | **Tuned XGBoost (Raw)** | 0.50 | 0.6646 | 0.7893 | 0.6430 | 0.7019 | 0.7087 | 0.6567 | 0.6725 | 0.3324 | **0.7349** | **0.8233** | 0.6065 | 0.2102 | 0.1145 |
| Tuned (24f) | Tuned LightGBM | 0.50 | 0.6635 | 0.7907 | 0.6388 | 0.7064 | 0.7067 | 0.6560 | 0.6726 | 0.3325 | 0.7338 | 0.8228 | 0.6072 | 0.2106 | 0.1137 |
| Tuned + Platt | **Tuned XGBoost + Platt** | 0.64 | 0.6787 | 0.7720 | 0.7005 | 0.6407 | 0.7345 | **0.6638** | 0.6706 | **0.3325** | **0.7349** | **0.8233** | **0.5754** | **0.1966** | **0.0286** |

## 2. Statistical Comparisons (Protocol A `.pkl` Baselines)

From [`../tables/Statistical_Comparison_Results.csv`](../tables/Statistical_Comparison_Results.csv):
- **Baseline XGBoost vs Logistic Regression:** $\Delta\text{ROC-AUC} = +0.02465$ (95% CI `[0.02226, 0.02704]`, DeLong $z = 20.23$, $p = 5.13 \times 10^{-91}$).
- **Baseline XGBoost vs Random Forest:** $\Delta\text{ROC-AUC} = +0.00401$ (95% CI `[0.00314, 0.00489]`, DeLong $z = 8.96$, $p = 3.17 \times 10^{-19}$).
- **Baseline XGBoost vs LightGBM:** $\Delta\text{ROC-AUC} = +0.00124$ (95% CI `[0.00073, 0.00175]`, DeLong $z = 4.77$, $p = 1.88 \times 10^{-6}$).

## 3. Protocol A Confusion Matrices

All 10 Protocol A confusion matrix PNGs are under [`../confusion_matrices/protocol_A/`](../confusion_matrices/protocol_A/).

![Baseline XGBoost Protocol A](../confusion_matrices/protocol_A/cm_protocol_a_baseline_xgboost.png)
![Tuned XGBoost + Platt Protocol A](../confusion_matrices/protocol_A/cm_protocol_a_tuned_xgboost_platt_t064.png)
