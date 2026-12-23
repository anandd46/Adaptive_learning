# Complete Machine Learning Training and Evaluation Report — EdNet-KT1 (AdaptLearn)

**Project Title:** AdaptLearn — Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models  
**Developer:** Anand D  
**Evaluation Domain:** EdNet-KT1 Next-Question Correctness Prediction (`is_correct` ∈ {0, 1}; TOEIC English domain, strictly isolated from AdaptLearn's Python programming curriculum)  
**Report Date:** 2026-12-16  
**Random Seed:** `42`  

---

## 1. Abstract of the ML Evaluation

This report consolidates the complete, reproducible machine learning training and held-out test evaluation conducted on the real **EdNet-KT1** learner interaction dataset within the **AdaptLearn** project. Across **21 supervised experimental evaluations** spanning **5 model families** (Dummy Majority Classifier, Logistic Regression, Random Forest, XGBoost, and LightGBM) and **2 leakage-free evaluation protocols** (**Protocol A: Global Chronological 80/10/10**, $N_{\text{test}}=114,405$; **Protocol B: Student-Wise Disjoint 80/10/10**, $N_{\text{test}}=114,101$ across `1,000` unseen students), models were first benchmarked on a 10-feature causal baseline (`Exp_A_Baseline_10`) and subsequently optimized through causal feature ablation (`Exp_A`–`Exp_F`), validation-only randomized hyperparameter optimization (HPO) with early stopping, class-imbalance analysis, post-hoc Platt scaling calibration, and validation threshold selection.

On the primary unseen-student generalization benchmark (**Protocol B**), combining causal student history, normalized response-time ratios, and train-only Laplace-smoothed item/bundle/part difficulty (`Exp_F_Combined_All`, 24 features) with HPO-tuned **XGBoost + Platt Sigmoid calibration** ($t = 0.63$) improved held-out **ROC-AUC from `0.6661` to `0.7632`** ($\Delta = +0.0971$, DeLong $z = 65.59$, $p < 10^{-300}$, student-cluster 95% CI `[0.7542, 0.7706]`), **PR-AUC from `0.7728` to `0.8504`** ($+0.0776$), **Balanced Accuracy from `0.6189` to `0.6931`** ($+0.0742$), **Matthews Correlation Coefficient (MCC) from `0.2293` to `0.3715`**, and reduced **Expected Calibration Error (ECE) by 94.2% from `0.1303` to `0.0076`** (Log Loss `0.6450` → `0.5439`, Brier Score `0.2269` → `0.1834`).

---

## 2. Dataset Description (EdNet-KT1)

- **Raw Corpus (`E:/ANTIGRAVITY/Adaptive_Learning_LLMs/KT1`):** `784,309` student CSV files (`2.8614 GB`), `95,293,926` total interactions, `12,284` unique questions, spanning `2017-04-18T02:58:45.665Z` to `2019-12-02T17:01:36.437Z`, with `0` negative elapsed times, `0` malformed rows, and `27,646` missing `user_answer` records (`0.029%`).
- **Official Answer Key (`contents/questions.csv`):** Verified official EdNet Contents metadata containing `13,169` questions (`100.0%` match across all KT1 questions), supplying `correct_answer`, `bundle_id`, `part` (TOEIC Parts 1–7), and `tags`.
- **Supervised Cohort (`seed=42` Deterministic Uniform Sample):** `10,000` real students (`1,144,377` raw interactions; `285` invalid/missing and `44` exact duplicates removed; `0` dropped for missing metadata → **`1,144,048` clean interactions**).
- **Prediction Target (`is_correct`):** Binary correctness (`1` = Correct, positive class; `0` = Incorrect, negative class). Cohort class balance: **`746,653` Correct (`65.26%`)** vs. **`397,395` Incorrect (`34.74%`)**.

See [`../tables/Dataset_Statistics.csv`](../tables/Dataset_Statistics.csv) for exact corpus and cohort counts.

---

## 3. Data Preprocessing Summary

1. **Type Validation & Filtering:** Enforced `timestamp > 0`, non-empty `question_id`, `0 <= elapsed_time <= 3,600,000` ms (`max 1 hour`), and `user_answer in {a, b, c, d}`.
2. **Exact Deduplication & Ordering:** Removed exact `(timestamp, solving_id, question_id, user_answer, elapsed_time)` duplicates within each student (`44` rows dropped) while preserving legitimate repeated question attempts; sorted each student's records strictly by `(timestamp ASC, solving_id ASC, row_order ASC)`.
3. **Train-Only Imputation/Scaling/Encoding:** `StandardScaler` (inside Logistic Regression `Pipeline`) and `TrainStatsEncoder` (Laplace-smoothed `train_question_pass_rate` $m=20$, `train_bundle_pass_rate` $m=20$, `train_part_pass_rate` $m=50$, and `train_question_avg_rt` $m=5$) were fitted **exclusively on the training partition** of each protocol and applied via `.transform()` to validation and test splits.

---

## 4. Feature Engineering Summary

Every feature uses **strictly pre-submission historical state** (`snapshot_features_before` prior to `update_after_answer`) or training-only smoothed item priors:

- **Baseline 10 Causal Features (`Exp_A_Baseline_10`):** `elapsed_time`, `total_attempts`, `previous_accuracy`, `recent_accuracy` (last 10 interactions), `average_response_time`, `consecutive_wrong`, `question_attempt_number`, `rolling_recent_response_time`, `inter_attempt_gap_seconds`, `session_question_index`.
- **Additional 14 Causal & Train-Only Metadata Features (`Exp_F_Combined_All`, 24 total):**
  - *Causal Student History:* `accuracy_trend`, `same_part_prior_accuracy`, `same_part_prior_attempts`.
  - *Normalized Response Time:* `log_elapsed_time`, `rt_ratio`, `rt_diff_from_recent`, `rt_vs_item_avg`.
  - *Pre-Submission Static & Train-Only Item Metadata:* `toeic_part`, `bundle_size`, `tag_count`, `train_question_pass_rate`, `train_bundle_pass_rate`, `train_part_pass_rate`, `train_question_avg_rt`.
- **Explicitly Excluded Leaky/Identity Columns:** `user_answer`, `correct_answer`, `is_correct`, `user_id`, `solving_id`, `question_id`, `timestamp`, `timestamp_utc`, `question_tag`, `bundle_id` (enforced by automated `assert_no_leakage_columns`).

---

## 5. Experimental Protocols

| Protocol | Split Strategy | Train Rows (Students) | Val Rows (Students) | Test Rows (Students) | Temporal Boundary / Disjointness |
|---|---|---:|---:|---:|---|
| **Protocol A (`chrono`)** | Global chronological 80/10/10 | `915,238` (`8,630`) | `114,405` (`1,014`) | `114,405` (`946`) | Strict epoch order: `train_max_ts (1564990809996) < val_min_ts < val_max_ts < test_min_ts (1569391843606)` |
| **Protocol B (`student`)** | Student-wise disjoint 80/10/10 (`seed=42`) | `925,220` (`8,000`) | `104,727` (`1,000`) | `114,101` (`1,000`) | **Zero student overlap** across train, validation, and held-out test partitions |

*Note on Test Prevalence:* Protocol A Test has `72,600` Correct (`63.46%`) and `41,805` Incorrect (`36.54%`); Protocol B Test has `74,099` Correct (`64.94%`) and `40,002` Incorrect (`35.06%`). Note also that training-split diagnostics in `evaluation_metrics.json` and `test_metrics.json` were computed on a deterministic `100,000`-row sample for runtime tractability, whereas **all validation and held-out test metrics were computed on 100% of validation and test rows**.

---

## 6. Models Trained and Tested

1. **Dummy Majority Classifier (`strategy="most_frequent"`):** Naive majority-class reference floor (Baseline Protocols A & B, saved `.pkl`).
2. **Logistic Regression (`Pipeline(StandardScaler, LogisticRegression)`):** Regularized linear classifier (Baseline Protocols A & B `.pkl`, plus Tuned `saga`/`l2`/`C=10.0` Protocols A & B).
3. **Random Forest Classifier:** Bagged / subsampled decision tree ensemble (Baseline Protocols A & B `.pkl`, plus Tuned `n_estimators=150, max_depth=16` Protocols A & B).
4. **XGBoost Classifier (`tree_method="hist"`):** Histogram gradient-boosted decision trees (Baseline Protocols A & B `.pkl`, Tuned Protocols A & B, plus Platt-calibrated & threshold-optimized Protocol A `$t=0.64$` and Protocol B `$t=0.63$` / `$t=0.39$`; Protocol B winner persisted as `best_tuned_ednet_model.pkl`).
5. **LightGBM Classifier:** Leaf-wise gradient-boosted decision trees (Baseline Protocols A & B `.pkl`, Tuned Protocols A & B, and fixed backbone for Feature Ablation `Exp_A`–`Exp_F`).
6. **Additional Unsupervised EdNet-KT1 Behavioral Models (Isolated from Supervised Classification):** K-Means student clustering ($k=5$, $N=8,767$ students, Silhouette `0.5091`) and IsolationForest response-time anomaly detection ($N=50,000$, contamination `0.05`).

---

## 7. Training and Testing Configuration

- **Baseline Training:** Grid selection over candidate configurations strictly on validation splits (`roc_auc + 0.25 * f1_macro`).
- **Tuned HPO Training:** `ParameterSampler` randomized search (`12` trials each for XGBoost & LightGBM with `early_stopping_rounds=40`; `8` trials each for RF & LR on `200,000`-row subset with winning params refitted on full training set) optimizing `val_roc_auc + 0.10 * val_balanced_accuracy`. **Test sets were never accessed during HPO, calibration fitting, or threshold selection.**
- **Calibration & Threshold Selection:** Evaluated Uncalibrated vs. Platt Sigmoid vs. Isotonic Regression using a 50/50 split of `val` (`val_cal` / `val_eval`), selecting Platt Sigmoid (`val ECE = 0.00336`) and default balanced threshold `t = 0.63` (Protocol B) / `t = 0.64` (Protocol A), alongside reporting F1-optimal `t = 0.39` (Protocol B).

---

## 8. Complete Performance Comparison

Full table: [`../tables/All_Model_Metrics.csv`](../tables/All_Model_Metrics.csv). Key held-out test metrics across all 21 evaluations:

| Protocol | Stage | Model | Threshold | Accuracy | Precision | Recall / Sens | Specificity | F1 | Bal Acc | MCC | ROC-AUC | PR-AUC | Log Loss | Brier | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | Baseline (10f) | Dummy Majority | 0.50 | 0.6346 | 0.6346 | 1.0000 | 0.0000 | 0.7764 | 0.5000 | 0.0000 | 0.5000 | 0.6346 | 5.0484 | 0.3654 | 0.3654 |
| **A** | Baseline (10f) | Logistic Regression | 0.50 | 0.6177 | 0.7024 | 0.6901 | 0.4922 | 0.6962 | 0.5911 | 0.1811 | 0.6268 | 0.7256 | 0.6619 | 0.2341 | 0.1122 |
| **A** | Baseline (10f) | Random Forest | 0.50 | 0.6121 | 0.7225 | 0.6310 | 0.5792 | 0.6737 | 0.6051 | 0.2037 | 0.6475 | 0.7509 | 0.6514 | 0.2300 | 0.1103 |
| **A** | Baseline (10f) | XGBoost | 0.50 | 0.6053 | 0.7314 | 0.5975 | 0.6190 | 0.6577 | 0.6082 | 0.2086 | 0.6515 | 0.7559 | 0.6556 | 0.2321 | 0.1218 |
| **A** | Baseline (10f) | LightGBM | 0.50 | 0.6028 | 0.7323 | 0.5897 | 0.6256 | 0.6533 | 0.6077 | 0.2074 | 0.6502 | 0.7556 | 0.6568 | 0.2327 | 0.1233 |
| **A** | Tuned (24f) | Tuned Logistic Regression | 0.50 | 0.6790 | 0.7580 | 0.7260 | 0.5975 | 0.7417 | 0.6617 | 0.3190 | 0.7185 | 0.7981 | 0.6091 | 0.2097 | 0.0973 |
| **A** | Tuned (24f) | Tuned Random Forest | 0.50 | 0.6609 | 0.7839 | 0.6427 | 0.6924 | 0.7064 | 0.6676 | 0.3230 | 0.7286 | 0.8181 | 0.6097 | 0.2115 | 0.1146 |
| **A** | Tuned (24f) | **Tuned XGBoost (Raw)** | 0.50 | 0.6646 | 0.7893 | 0.6430 | 0.7019 | 0.7087 | 0.6725 | 0.3324 | **0.7349** | **0.8233** | 0.6065 | 0.2102 | 0.1145 |
| **A** | Tuned (24f) | Tuned LightGBM | 0.50 | 0.6635 | 0.7907 | 0.6388 | 0.7064 | 0.7067 | 0.6726 | 0.3325 | 0.7338 | 0.8228 | 0.6072 | 0.2106 | 0.1137 |
| **A** | Tuned + Platt | **Tuned XGBoost + Platt** | 0.64 | 0.6787 | 0.7720 | 0.7005 | 0.6407 | 0.7345 | 0.6706 | **0.3325** | **0.7349** | **0.8233** | **0.5754** | **0.1966** | **0.0286** |
| **B** | Baseline (10f) | Dummy Majority | 0.50 | 0.6494 | 0.6494 | 1.0000 | 0.0000 | 0.7874 | 0.5000 | 0.0000 | 0.5000 | 0.6494 | 4.8435 | 0.3506 | 0.3506 |
| **B** | Baseline (10f) | Logistic Regression | 0.50 | 0.6253 | 0.7218 | 0.6885 | 0.5083 | 0.7048 | 0.5984 | 0.1935 | 0.6329 | 0.7375 | 0.6664 | 0.2353 | 0.1355 |
| **B** | Baseline (10f) | Random Forest | 0.50 | 0.6378 | 0.7381 | 0.6854 | 0.5495 | 0.7108 | 0.6175 | 0.2291 | 0.6638 | 0.7707 | 0.6401 | 0.2245 | 0.1203 |
| **B** | Baseline (10f) | XGBoost | 0.50 | 0.6299 | 0.7440 | 0.6557 | 0.5820 | 0.6970 | 0.6189 | 0.2293 | 0.6661 | 0.7728 | 0.6450 | 0.2269 | 0.1303 |
| **B** | Baseline (10f) | LightGBM | 0.50 | 0.6301 | 0.7433 | 0.6575 | 0.5794 | 0.6978 | 0.6184 | 0.2286 | 0.6654 | 0.7725 | 0.6448 | 0.2268 | 0.1297 |
| **B** | Tuned (24f) | Tuned Logistic Regression | 0.50 | 0.6876 | 0.7790 | 0.7245 | 0.6193 | 0.7507 | 0.6719 | 0.3354 | 0.7385 | 0.8275 | 0.6014 | 0.2049 | 0.1141 |
| **B** | Tuned (24f) | Tuned Random Forest | 0.50 | 0.6963 | 0.7986 | 0.7119 | 0.6673 | 0.7528 | 0.6896 | 0.3665 | 0.7599 | 0.8486 | 0.5695 | 0.1945 | 0.0916 |
| **B** | Tuned (24f) | Tuned XGBoost (Raw) | 0.50 | 0.6896 | **0.8098** | 0.6822 | **0.7032** | 0.7406 | 0.6927 | 0.3695 | **0.7632** | **0.8504** | 0.5750 | 0.1970 | 0.1063 |
| **B** | Tuned (24f) | Tuned LightGBM | 0.50 | 0.6887 | 0.8090 | 0.6816 | 0.7019 | 0.7398 | 0.6918 | 0.3676 | 0.7624 | 0.8498 | 0.5755 | 0.1972 | 0.1045 |
| **B** | Tuned + Platt | **Tuned XGBoost + Platt (Selected)** | 0.63 | 0.6944 | 0.8059 | 0.6974 | 0.6889 | 0.7477 | **0.6931** | **0.3715** | **0.7632** | **0.8504** | **0.5439** | **0.1834** | **0.0076** |
| **B** | Tuned + Platt | Tuned XGBoost + Platt (F1-Opt) | 0.39 | **0.7105** | 0.7097 | **0.9378** | 0.2893 | **0.8080** | 0.6136 | 0.3107 | **0.7632** | **0.8504** | **0.5439** | **0.1834** | **0.0076** |

![Model Accuracy Comparison](../graphs/model_accuracy_comparison.png)
![Precision Recall F1 Comparison](../graphs/precision_recall_f1_comparison.png)
![ROC-AUC Comparison](../graphs/roc_auc_comparison.png)
![Protocol A vs Protocol B Comparison](../graphs/protocol_comparison.png)
![Evaluation Metrics Heatmap](../graphs/evaluation_metrics_heatmap.png)
![Training vs Testing Performance](../graphs/training_vs_testing_performance.png)
![Learning Curve](../graphs/learning_curve.png)

---

## 9. Model-Wise Evaluation Summary

Detailed per-model analyses are provided in [`Model_Wise_Results.md`](Model_Wise_Results.md) and inside [`../model_wise/`](../model_wise/). Briefly:
- **Dummy Majority Classifier:** Achieves `0.6346` (Protocol A) and `0.6494` (Protocol B) accuracy solely by predicting all instances Correct (`Specificity = 0.0000`, `MCC = 0.0000`, `ROC-AUC = 0.5000`), confirming why Accuracy alone is invalid on imbalanced educational logs.
- **Logistic Regression:** Fastest training among learned baselines (`1.88s`–`2.11s`, `2.48 KB`) and smallest generalization gap (`+0.0093` Protocol A / `-0.0015` Protocol B baseline accuracy gap), reaching `0.7385` ROC-AUC after tuning on 24 features.
- **Random Forest:** Strong nonlinear baseline (`0.6638` Protocol B ROC-AUC), improved to `0.7599` after tuning, though with larger model footprint (`156–162 MB` baseline) and higher train-test AUC gap (`0.0862` tuned Protocol B).
- **LightGBM:** Nearly ties XGBoost across both protocols (`0.6502`/`0.7338` Protocol A; `0.6654`/`0.7624` Protocol B) with fast tuned training (`9.18s`–`9.50s`).
- **XGBoost:** Consistently achieves the highest ROC-AUC and PR-AUC in both Baseline (`0.6515` Protocol A, `0.6661` Protocol B) and Tuned configurations (`0.7349` Protocol A, `0.7632` Protocol B), and best MCC (`0.3715`) & Balanced Accuracy (`0.6931`) once Platt-calibrated at `t = 0.63`.

---

## 10. Confusion Matrix Analysis

All 21 individual high-resolution (300 DPI) confusion matrices are saved in [`../confusion_matrices/protocol_A/`](../confusion_matrices/protocol_A/) and [`../confusion_matrices/protocol_B/`](../confusion_matrices/protocol_B/), and exact counts are verified in [`../tables/Confusion_Matrix_Values.csv`](../tables/Confusion_Matrix_Values.csv) (every row sums exactly to `114,405` for Protocol A and `114,101` for Protocol B).

| Key Configuration | Protocol | Threshold | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|
| Baseline Dummy Majority | A | 0.50 | 0 | 41,805 | 0 | 72,600 |
| Baseline XGBoost | A | 0.50 | 25,877 | 15,928 | 29,222 | 43,378 |
| Tuned XGBoost + Platt | A | 0.64 | 26,786 | 15,019 | 21,744 | 50,856 |
| Baseline Dummy Majority | B | 0.50 | 0 | 40,002 | 0 | 74,099 |
| Baseline XGBoost | B | 0.50 | 23,283 | 16,719 | 25,514 | 48,585 |
| Tuned XGBoost Raw | B | 0.50 | 28,130 | 11,872 | 23,548 | 50,551 |
| **Tuned XGBoost + Platt (Selected)** | **B** | **0.63** | **27,556** | **12,446** | **22,424** | **51,675** |
| Tuned XGBoost + Platt (F1-Opt) | B | 0.39 | 11,571 | 28,431 | 4,606 | 69,493 |

![Selected Tuned XGBoost + Platt CM (Protocol B)](../confusion_matrices/protocol_B/cm_protocol_b_tuned_xgboost_platt_t063.png)

---

## 11. ROC and Precision-Recall Analysis

![ROC Curves](../graphs/roc_curves.png)
![Precision-Recall Curves](../graphs/precision_recall_curves.png)

In both protocols, tree ensembles dominate Logistic Regression across the full operating spectrum, and adding the 14 causal + train-only item statistics raises the Protocol B XGBoost ROC curve substantially (`0.6661` → `0.7632`). Because Platt scaling is a strictly monotonic transformation of logits, it leaves ranking metrics (`ROC-AUC = 0.7632`, `PR-AUC = 0.8504`) unchanged while calibrating predicted probabilities to empirical response accuracy.

---

## 12. Feature Ablation Analysis

Using a fixed LightGBM architecture on Protocol B splits ([`Feature_Ablation_Report.md`](Feature_Ablation_Report.md), [`../tables/Feature_Ablation_Results.csv`](../tables/Feature_Ablation_Results.csv)):

| Experiment | Features ($d$) | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy | Test F1 | Test Bal Acc | $\Delta$ Test ROC-AUC vs Exp A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Exp_A_Baseline_10` | 10 | 0.6798 | 0.6661 | 0.7731 | 0.6764 | 0.7836 | 0.5804 | `0.0000` |
| `Exp_B_Historical_Perf` | 8 | 0.6549 | 0.6529 | 0.7631 | 0.6726 | 0.7845 | 0.5682 | `-0.0132` |
| `Exp_C_Response_Time` | 7 | 0.6311 | 0.6051 | 0.7211 | 0.6578 | 0.7827 | 0.5338 | `-0.0610` |
| `Exp_D_Session_Behavior` | 5 | 0.5944 | 0.5975 | 0.7153 | 0.6627 | 0.7859 | 0.5391 | `-0.0686` |
| `Exp_E_Question_Metadata` | 7 | 0.7031 | 0.7132 | 0.8093 | 0.6984 | 0.7951 | 0.6122 | `+0.0471` |
| **`Exp_F_Combined_All`** | **24** | **0.7684** | **0.7625** | **0.8501** | **0.7209** | **0.7991** | **0.6639** | **`+0.0964`** |

![Feature Ablation Comparison](../graphs/feature_ablation_comparison.png)

---

## 13. Hyperparameter Tuning & Calibration Results

![Hyperparameter Tuning](../graphs/hyperparameter_tuning.png)
![Calibration Curves](../graphs/calibration_curves.png)
![Threshold Optimization](../graphs/threshold_optimization.png)

- **Top Hyperparameter Drivers (`|Spearman|` vs. `val_roc_auc`):** For Protocol A XGBoost, `max_depth` (`0.7129`), `n_estimators` (`0.2984`), `reg_alpha` (`0.2941`); for Protocol B Random Forest, `min_samples_leaf` (`0.8248`), `max_depth` (`0.7835`), `bootstrap` (`0.7559`).
- **Calibration Impact:** On out-of-sample Protocol B validation, Platt sigmoid scaling lowered Brier Score from `0.19419` to `0.18073` and ECE from `0.10847` to `0.00336` (beating Isotonic ECE `0.00745`). On held-out `student_test`, Platt calibration reduced ECE to **`0.0076`** and Log Loss to **`0.5439`**.
- **Threshold Selection Rationale:** Choosing `t = 0.63` balances sensitivity (`0.6974`) and specificity (`0.6889`), whereas maximizing F1 alone (`t = 0.39`) pushes recall to `0.9378` at the expense of minority specificity (`0.2893` — failing to detect >71% of incorrect attempts).

---

## 14. SHAP Explainability Analysis

![SHAP Summary Beeswarm](../graphs/shap_summary.png)
![SHAP Global Importance](../graphs/shap_global_importance.png)
![SHAP Dependence Plots](../graphs/shap_dependence_plots.png)
![SHAP Local Explanations](../graphs/shap_local_explanations.png)
![Feature Importance Comparison](../graphs/feature_importance.png)

Using `shap.TreeExplainer` on `1,000` held-out Protocol B test instances (`seed=42`), the top global drivers are: `train_question_pass_rate` (`0.66418`), `previous_accuracy` (`0.21535`), `same_part_prior_accuracy` (`0.17208`), `rt_vs_item_avg` (`0.14868`), and `train_bundle_pass_rate` (`0.13620`). See [`SHAP_Explainability_Report.md`](SHAP_Explainability_Report.md) for local case breakdowns and feature attribution directions (noting SHAP reflects model attribution, not causal proof).

---

## 15. Best Model Identification and Justification

**Selected Deployment Model:** **`Tuned XGBoost + Platt Sigmoid Calibration (Threshold t = 0.63)`** ([`ml_pipeline/experiments/hyperparameter_tuning/models/best_tuned_ednet_model.pkl`](../../ml_pipeline/experiments/hyperparameter_tuning/models/best_tuned_ednet_model.pkl), `tuned_v20261210_154536`).

**Justification (beyond Accuracy alone):**
1. **Highest Ranking Performance:** Highest ROC-AUC (`0.7632`, DeLong-verified over LR `0.7385`, RF `0.7599`, and baseline XGB `0.6661` with $p < 10^{-300}$) and highest PR-AUC (`0.8504`).
2. **Best Class-Balanced Discrimination:** Highest MCC (`0.3715`) and Balanced Accuracy (`0.6931`) across unseen students without collapsing minority-class specificity (`0.6889`).
3. **Superior Probability Calibration:** Lowest ECE (`0.0076`), Brier Score (`0.1834`), and Log Loss (`0.5439`), enabling trustworthy mastery risk probabilities rather than uncalibrated tree margins.
4. **Low Generalization Gap & Fast Inference:** Compact artifact (`4.21 MB`) with `0.0204` raw accuracy gap and `179.49 ms` batch inference across `114,101` test rows.

---

## 16. Research Observations & Statistical Comparisons

Paired **McNemar's** and **DeLong's** tests on held-out `.pkl` predictions ([`../tables/Statistical_Comparison_Results.csv`](../tables/Statistical_Comparison_Results.csv)) confirm:
- In Protocol B, Tuned XGBoost + Platt (`t=0.63`) outperforms Baseline XGBoost by **`+0.0971` ROC-AUC** (DeLong 95% CI `[0.0942, 0.1000]`, $z = 65.59$, $p < 10^{-300}$) and **`+0.0645` Accuracy** (McNemar $\chi^2 = 1830.86$, $p < 10^{-300}$).
- Calibration thresholding at `t=0.63` vs raw `t=0.50` achieves significant paired accuracy improvement (`+0.0048`, McNemar $\chi^2 = 177.50$, $p = 1.70 \times 10^{-40}$) at identical ROC-AUC.
- **Repeated-Seed Stability (Baseline XGBoost):** Across seeds `{42, 123, 2024}`, Protocol B ROC-AUC averaged `0.6688 ± 0.0038` (`0.6643`, `0.6735`, `0.6685`).

---

## 17. Limitations

1. **10,000-Student Cohort vs. Full Corpus:** Supervised training uses a deterministic `10,000`-student sample (`1.144M` interactions) out of `784,309` corpus students (`95.3M` interactions) due to workstation RAM/CPU limits.
2. **Domain Isolation:** EdNet-KT1 captures TOEIC English test interactions and does **not** validate mastery transfer to AdaptLearn's Python programming curriculum.
3. **Artifact Coverage & No Deep KT:** Standalone `.pkl` files were persisted for all 10 baseline models + the winning Protocol B Tuned XGBoost model; non-winning HPO configs (`LR`/`RF`/`LGBM` tuned, Protocol A tuned) have exact saved test metrics and integer confusion matrices in `test_metrics.json` without standalone `.pkl` files. Optuna and PyTorch (`DKT`/`SAKT`/`SAINT`) were not installed.

See [`Research_Observations_and_Limitations.md`](Research_Observations_and_Limitations.md) for full details.

---

## 18. Conclusion

Across `21` supervised evaluations and `1,144,048` verified EdNet-KT1 interactions, pairing strictly causal student history with train-only smoothed item difficulty priors, validation-only HPO, Platt sigmoid calibration, and specificity-aware threshold selection yields a well-calibrated, interpretable (`SHAP`), and statistically validated student-performance predictor (`ROC-AUC = 0.7632`, `PR-AUC = 0.8504`, `Balanced Accuracy = 0.6931`, `MCC = 0.3715`, `ECE = 0.0076`) ready for isolated educational research benchmarking in AdaptLearn.
