# EdNet-KT1 Advanced Hyperparameter Tuning and Model Optimization Report

**Project:** AdaptLearn – Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models  
**Developer:** Anand D  
**Optimization Execution Date:** 2026-12-10  
**Experiment Isolation Directory:** [`ml_pipeline/experiments/hyperparameter_tuning/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/experiments/hyperparameter_tuning/)

---

## 1. Project Objective

Improve out-of-sample generalization performance, minority-class discrimination, and probability calibration of the **EdNet-KT1** next-question correctness prediction models through systematic causal feature engineering, ablation testing, randomized hyperparameter optimization (with early stopping), class-imbalance analysis, post-hoc calibration, and validation threshold selection—without modifying AdaptLearn's baseline artifacts or Python curriculum models.

---

## 2. Dataset Details

- **Source & Provenance:** EdNet-KT1 interactions (`E:/ANTIGRAVITY/Adaptive_Learning_LLMs/KT1`) paired with verified official EdNet Contents metadata ([`contents/questions.csv`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/contents/questions.csv), `13,169` questions, `100.0%` match across all `12,284` unique KT1 questions).
- **Representative Supervised Cohort (`seed=42` uniform sample):** `10,000` of `784,309` real students; `1,144,377` raw interactions → **`1,144,048` kept interactions**.
- **Target Balance (`is_correct`):** `746,653` Correct (`65.26%`) vs. `397,395` Incorrect (`34.74%`).

---

## 3. Dataset Preprocessing & Protocol Integrity

- **Protocol A (Chronological 80/10/10):** Train `915,238` (`8,630` students) / Val `114,405` (`1,014` students) / Test `114,405` (`946` students); strict monotonic epoch boundary (`train_max_ts < val_min_ts <= val_max_ts < test_min_ts`).
- **Protocol B (Student-Wise Disjoint 80/10/10):** Train `925,220` (`8,000` students) / Val `104,727` (`1,000` students) / Test `114,101` (`1,000` students); zero student overlap across partitions.
- **Leakage-Free Fitting:** `StandardScaler` (inside Logistic Regression `Pipeline`) and `TrainStatsEncoder` (Laplace-smoothed `train_question_pass_rate` $m=20$, `train_bundle_pass_rate` $m=20$, `train_part_pass_rate` $m=50$, and `train_question_avg_rt` $m=5$) are fitted **exclusively on each protocol's training partition**. Validation and held-out test sets only invoke `.transform()`.

---

## 4. Existing Baseline Results (`ml_pipeline/artifacts/ednet_kt1/`)

| Protocol | Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | PR-AUC | Gen Gap (Acc) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `chrono` | `dummy_baseline` | 0.6346 | 0.6346 | 1.0000 | 0.0000 | 0.7764 | 0.5000 | 0.6346 | +0.0210 |
| `chrono` | `logistic_regression` | 0.6177 | 0.7024 | 0.6901 | 0.4922 | 0.6962 | 0.6268 | 0.7256 | +0.0093 |
| `chrono` | `random_forest` | 0.6121 | 0.7225 | 0.6310 | 0.5792 | 0.6737 | 0.6475 | 0.7509 | +0.0771 |
| `chrono` | **`xgboost` (Baseline Best)** | 0.6053 | 0.7314 | 0.5975 | 0.6190 | 0.6577 | **0.6515** | **0.7559** | +0.0312 |
| `chrono` | `lightgbm` | 0.6028 | 0.7323 | 0.5897 | 0.6256 | 0.6533 | 0.6502 | 0.7556 | +0.0324 |
| `student` | `dummy_baseline` | 0.6494 | 0.6494 | 1.0000 | 0.0000 | 0.7874 | 0.5000 | 0.6494 | +0.0027 |
| `student` | `logistic_regression` | 0.6253 | 0.7218 | 0.6885 | 0.5083 | 0.7048 | 0.6329 | 0.7375 | -0.0015 |
| `student` | `random_forest` | 0.6378 | 0.7381 | 0.6854 | 0.5495 | 0.7108 | 0.6638 | 0.7707 | +0.0530 |
| `student` | **`xgboost` (Baseline Best)** | **0.6299** | **0.7440** | **0.6557** | **0.5820** | **0.6970** | **0.6661** | **0.7728** | **+0.0051** |
| `student` | `lightgbm` | 0.6301 | 0.7433 | 0.6575 | 0.5794 | 0.6978 | 0.6654 | 0.7725 | +0.0056 |

---

## 5. Optimization Methodology

1. **Feature Selection via Ablation (Exp A–F):** Evaluated 6 causal feature groupings on `student_val` before tuning.
2. **Validation-Only Randomized HPO:** Because `optuna` was not installed (`NOT_INSTALLED`), used `sklearn.model_selection.ParameterSampler` (fixed `seed=42`) evaluating candidates strictly on `val` (objective `val_roc_auc + 0.10 * val_balanced_accuracy`) with `early_stopping_rounds=40` for XGBoost and LightGBM. Held-out test splits were never accessed during tuning.
3. **Out-of-Sample Calibration & Threshold Optimization:** Compared Uncalibrated vs. Platt Scaling vs. Isotonic Regression using a 50/50 split of `val` (`val_cal` / `val_eval`), then swept thresholds `0.25`–`0.75` on `val` probabilities.

---

## 6. Hyperparameter Search Spaces & Tuned Configurations

| Model Family | Tuned Parameters Covered | Selected Winner (`student` Protocol B) | Top Hyperparameter Driver (`|Spearman|` w/ Val AUC) |
|---|---|---|---|
| **XGBoost** | `n_estimators`, `max_depth`, `learning_rate`, `min_child_weight`, `subsample`, `colsample_bytree`, `gamma`, `reg_alpha`, `reg_lambda`, `max_delta_step`, `scale_pos_weight` | `n_estimators=500` (`best_iteration=239`), `max_depth=8`, `learning_rate=0.05`, `min_child_weight=10`, `subsample=0.9`, `colsample_bytree=0.6`, `gamma=0.1`, `reg_alpha=5.0`, `reg_lambda=1.0`, `max_delta_step=1`, `scale_pos_weight=0.5306` | `max_depth` (`0.7780`), `best_iteration` (`0.6597`), `n_estimators` (`0.3702`) |
| **LightGBM** | `n_estimators`, `num_leaves`, `max_depth`, `learning_rate`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `min_split_gain`, `class_weight` | `n_estimators=300` (`best_iteration=297`), `num_leaves=95`, `max_depth=-1`, `learning_rate=0.08`, `min_child_samples=50`, `subsample=0.9`, `colsample_bytree=0.8`, `reg_alpha=0.0`, `reg_lambda=5.0`, `min_split_gain=0.1`, `class_weight="balanced"` | `colsample_bytree` (`0.7096`), `min_split_gain` (`0.6124`), `learning_rate` (`0.6008`) |
| **Random Forest** | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`, `bootstrap` | `n_estimators=150`, `max_depth=16`, `min_samples_split=50`, `min_samples_leaf=5`, `max_features=0.8`, `class_weight="balanced"`, `bootstrap=True` | `min_samples_leaf` (`0.8248`), `max_depth` (`0.7835`), `bootstrap` (`0.7559`) |
| **Logistic Regression** | `C`, `penalty`, `solver`, `class_weight`, `max_iter` | `C=10.0`, `penalty="l2"`, `solver="saga"`, `class_weight="balanced"`, `max_iter=300` | `C` (`0.1098`), `max_iter` (`0.0951`) |

---

## 7. Search Budget & Computational Resources

- **Hardware / Environment:** Windows host, 12 logical CPUs (`n_jobs=6` per fit to prevent nested OpenMP contention), Python `3.12.10`, `scikit-learn 1.5.1`, `xgboost 3.4.0`, `lightgbm 4.7.0`, `shap 0.52.0`.
- **Budget:** `12` randomized trials each for XGBoost and LightGBM (with early stopping), `8` trials each for Random Forest and Logistic Regression (searched on a `200,000`-row sample and winner refitted on full train split) across both protocols.
- **Total Pipeline Runtime:** **`4,061.14` seconds (~67.7 minutes)** end-to-end including feature enrichment, ablation, HPO, calibration, bootstrap CIs, SHAP, and all 15 figures.

---

## 8. Protocol A Results (Chronological Held-Out Test, $N = 114,405$)

| Model (Raw Tuned @ t=0.50) | Train Acc | Test Acc | Precision | Recall / Sens | Specificity | F1-Score | Balanced Acc | ROC-AUC | PR-AUC | Log Loss | Brier | Gen Gap (Acc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned `logistic_regression` | 0.6991 | 0.6790 | 0.7580 | 0.7260 | 0.5975 | 0.7417 | 0.6617 | 0.7185 | 0.7981 | 0.6091 | 0.2097 | +0.0201 |
| Tuned `random_forest` | 0.7165 | 0.6609 | 0.7839 | 0.6427 | 0.6924 | 0.7064 | 0.6676 | 0.7286 | 0.8181 | 0.6097 | 0.2115 | +0.0556 |
| **Tuned `xgboost` (Best A)** | **0.7107** | **0.6646** | **0.7893** | **0.6430** | **0.7019** | **0.7087** | **0.6725** | **0.7349** | **0.8233** | **0.6065** | **0.2102** | **+0.0461** |
| Tuned `lightgbm` | 0.7088 | 0.6635 | 0.7907 | 0.6388 | 0.7064 | 0.7067 | 0.6726 | 0.7338 | 0.8228 | 0.6072 | 0.2106 | +0.0453 |
| **Platt-Calibrated `xgboost` @ t=0.64** | — | **0.6787** | **0.7720** | **0.7005** | **0.6407** | **0.7345** | **0.6706** | **0.7349** | **0.8233** | **0.5754** | **0.1966** | — |

---

## 9. Protocol B Results (Student-Wise Disjoint Held-Out Test, $N = 114,101$, 1,000 Unseen Students)

| Model (Raw Tuned @ t=0.50) | Train Acc | Test Acc | Precision | Recall / Sens | Specificity | F1-Score | Balanced Acc | ROC-AUC | PR-AUC | Log Loss | Brier | Gen Gap (Acc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned `logistic_regression` | 0.6992 | 0.6876 | 0.7790 | 0.7245 | 0.6193 | 0.7507 | 0.6719 | 0.7385 | 0.8275 | 0.6014 | 0.2049 | +0.0116 |
| Tuned `random_forest` | 0.7605 | 0.6963 | 0.7986 | 0.7119 | 0.6673 | 0.7528 | 0.6896 | 0.7599 | 0.8486 | 0.5695 | 0.1945 | +0.0642 |
| **Tuned `xgboost` (Best B)** | **0.7100** | **0.6896** | **0.8098** | **0.6822** | **0.7032** | **0.7406** | **0.6927** | **0.7632** | **0.8504** | **0.5750** | **0.1970** | **+0.0204** |
| Tuned `lightgbm` | 0.7135 | 0.6887 | 0.8090 | 0.6816 | 0.7019 | 0.7398 | 0.6918 | 0.7624 | 0.8498 | 0.5755 | 0.1972 | +0.0248 |
| **Platt-Calibrated `xgboost` @ t=0.63 (Balanced Opt)** | — | **0.6944** | **0.8059** | **0.6974** | **0.6889** | **0.7477** | **0.6931** | **0.7632** | **0.8504** | **0.5439** | **0.1834** | — |
| **Platt-Calibrated `xgboost` @ t=0.39 (F1 Opt)** | — | **0.7105** | **0.7097** | **0.9378** | **0.2893** | **0.8080** | **0.6136** | **0.7632** | **0.8504** | **0.5439** | **0.1834** | — |

- **Confusion Matrix (Platt-Calibrated `xgboost` @ $t=0.63$, `student_test`):** `TN = 27,556`, `FP = 12,446`, `FN = 22,424`, `TP = 51,675` (`Macro-F1 = 0.6801`, `ECE = 0.0076`).

---

## 10. Feature Engineering Ablation Experiments (Protocol B)

| Experiment | Features ($d$) | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Acc | Test F1 | Test Bal Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Exp_A_Baseline_10` | 10 | 0.6798 | 0.6661 | 0.7731 | 0.6764 | 0.7836 | — |
| `Exp_B_Historical_Perf` | 8 | 0.6549 | 0.6529 | 0.7631 | 0.6726 | 0.7845 | — |
| `Exp_C_Response_Time` | 7 | 0.6311 | 0.6051 | 0.7211 | 0.6578 | 0.7827 | — |
| `Exp_D_Session_Behavior` | 5 | 0.5944 | 0.5975 | 0.7153 | 0.6627 | 0.7859 | — |
| `Exp_E_Question_Metadata` | 7 | 0.7031 | 0.7132 | 0.8093 | 0.6984 | 0.7951 | — |
| **`Exp_F_Combined_All` (Selected)** | **24** | **0.7684** | **0.7625** | **0.8501** | **0.7209** | **0.7991** | — |

*(Combining causal student history + response-time normalization + train-only smoothed item/bundle/part difficulty lifted held-out ROC-AUC by **`+0.0964`** over baseline 10 features using identical tree architecture.)*

---

## 11. Threshold Optimization (Platt-Calibrated `xgboost` on `student_val`)

| Threshold | Val Accuracy | Precision | Recall / Sens | Specificity | F1-Score | Macro F1 | Balanced Acc | Youden's J |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.6917 | 0.6846 | 0.9746 | 0.1664 | 0.8043 | 0.5393 | 0.5705 | 0.1410 |
| 0.35 | 0.7040 | 0.6986 | 0.9576 | 0.2330 | 0.8079 | 0.5816 | 0.5953 | 0.1906 |
| **0.39 (F1-Opt)** | 0.7123 | 0.7113 | 0.9380 | 0.2932 | **0.8091** | 0.6127 | 0.6156 | 0.2312 |
| 0.40 | 0.7140 | 0.7145 | 0.9326 | 0.3080 | 0.8091 | 0.6195 | 0.6203 | 0.2406 |
| 0.45 | 0.7212 | 0.7323 | 0.9000 | 0.3892 | 0.8075 | 0.6509 | 0.6446 | 0.2892 |
| 0.50 (Acc-Opt) | **0.7247** | 0.7524 | 0.8592 | 0.4750 | 0.8022 | 0.6747 | 0.6671 | 0.3342 |
| 0.55 | 0.7214 | 0.7740 | 0.8070 | 0.5625 | 0.7902 | 0.6879 | 0.6848 | 0.3695 |
| 0.60 | 0.7110 | 0.7966 | 0.7458 | 0.6465 | 0.7704 | **0.6904** | 0.6961 | 0.3923 |
| **0.63 (Selected)** | **0.7007** | **0.8103** | **0.7045** | **0.6937** | **0.7537** | **0.6862** | **0.6991** | **0.3983** |
| 0.65 | 0.6911 | 0.8187 | 0.6740 | 0.7229 | 0.7393 | 0.6802 | 0.6984 | 0.3969 |
| 0.70 | 0.6632 | 0.8416 | 0.5934 | 0.7926 | 0.6961 | 0.6592 | 0.6930 | 0.3861 |

`0.63` was selected as the default balanced decision threshold because `0.39` collapses minority specificity to `0.2932` (`<30%` incorrect items detected), whereas `0.63` achieves near-symmetric sensitivity (`0.7045`) and specificity (`0.6937`).

---

## 12. Class Imbalance Experiments (Protocol B Validation)

| Strategy | Train Rows | Train Pos Rate | Val Acc | Val Bal Acc | Val Specificity | Val Recall | Val F1 | Val ROC-AUC | Val PR-AUC | Val Brier | Val ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Original_Unweighted` | 925,220 | 0.6533 | 0.7225 | 0.6630 | 0.4644 | 0.8615 | 0.8014 | 0.7672 | 0.8539 | **0.1820** | **0.0096** |
| `Balanced_Class_Weight` | 925,220 | 0.6533 | 0.6933 | **0.6973** | **0.7105** | 0.6840 | 0.7435 | 0.7671 | 0.8539 | 0.1958 | 0.1095 |
| `Train_Random_Undersampling` | 641,466 | 0.5000 | 0.6932 | 0.6971 | 0.7100 | 0.6841 | 0.7435 | **0.7674** | **0.8540** | 0.1959 | 0.1103 |
| `Train_Random_Oversampling` | 1,208,974 | 0.5000 | 0.6938 | **0.6974** | 0.7092 | 0.6856 | 0.7443 | 0.7669 | 0.8538 | 0.1958 | 0.1093 |

*Finding:* Class weighting + Platt post-calibration gives both strong minority balanced accuracy AND ultra-low ECE (`0.0034` val / `0.0076` test).

---

## 13. Calibration Results (Out-of-Sample Validation Holdout)

| Calibration Method | Val Brier Score | Val Log Loss | Val ECE | Mean Pred Prob | Empirical Base Rate |
|---|---:|---:|---:|---:|---:|
| `uncalibrated` (`scale_pos_weight=0.5306`) | 0.19419 | 0.56846 | 0.10847 | 0.5429 | 0.6513 |
| **`platt_sigmoid` (Selected)** | **0.18073** | **0.53673** | **0.00336** | **0.6495** | **0.6513** |
| `isotonic` | 0.18091 | 0.53717 | 0.00745 | 0.6495 | 0.6513 |

On held-out `student_test`, Platt calibration reduced ECE from **`0.1303`** (baseline) and **`~0.11`** (raw weighted tuned) down to **`0.0076`**!

---

## 14. Baseline vs. Tuned Comparison Summary (Protocol B `student_test`)

| Metric | Baseline XGBoost | Tuned + Platt XGBoost (`t=0.63`) | Tuned Delta |
|---|---:|---:|---:|
| **ROC-AUC** | 0.6661 | **0.7632** | **`+0.0971`** |
| **PR-AUC** | 0.7728 | **0.8504** | **`+0.0776`** |
| **Accuracy** | 0.6299 | **0.6944** (`0.7105` @ t=0.39) | **`+0.0645`** |
| **Precision** | 0.7440 | **0.8059** | **`+0.0619`** |
| **Recall / Sensitivity** | 0.6557 | **0.6974** | **`+0.0417`** |
| **Specificity** | 0.5820 | **0.6889** | **`+0.1069`** |
| **F1-Score** | 0.6970 | **0.7477** (`0.8080` @ t=0.39) | **`+0.0507`** |
| **Brier Score** | 0.2269 | **0.1834** | **`-0.0435`** |
| **Calibration ECE** | 0.1303 | **0.0076** | **`-0.1227`** |

All **15 visualizations** are saved under [`ml_pipeline/experiments/hyperparameter_tuning/figures/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/experiments/hyperparameter_tuning/figures) (`01_baseline_vs_tuned_comparison.png` through `15_generalization_gap_comparison.png`).

---

## 15. SHAP Explainability ([`shap/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/experiments/hyperparameter_tuning/shap/shap_comparison.json))

- **Top 10 Global Tuned Features (`mean |SHAP|`):** `train_question_pass_rate` (`0.66418`), `previous_accuracy` (`0.21535`), `same_part_prior_accuracy` (`0.17208`), `rt_vs_item_avg` (`0.14868`), `train_bundle_pass_rate` (`0.13620`), `question_attempt_number` (`0.10345`), `rt_diff_from_recent` (`0.08134`), `total_attempts` (`0.05706`), `recent_accuracy` (`0.05591`), `rt_ratio` (`0.04330`).
- **Pedagogical Validity:** Unlike the baseline model where raw `elapsed_time` ranked #1 (`0.2682`), the tuned model integrates **item difficulty** (`train_question_pass_rate`), **global student mastery** (`previous_accuracy`), **domain/part-specific mastery** (`same_part_prior_accuracy`), and **relative pacing vs. question difficulty** (`rt_vs_item_avg`), confirming meaningful educational behavior signals in both correct (`P=0.9834`, `train_question_pass_rate=0.8661`, `previous_accuracy=0.7948`) and at-risk (`P=0.0596`, `train_question_pass_rate=0.1554`, `consecutive_wrong=12`) local explanations.

---

## 16. 95% Bootstrap Confidence Intervals

- **Protocol B (`student_cluster_bootstrap_1000_students`, resampling by `user_id` cluster):**
  - ROC-AUC: **`[0.7542, 0.7706]`**
  - Accuracy (`t=0.63`): **`[0.6789, 0.7076]`**
  - F1-Score (`t=0.63`): **`[0.7144, 0.7702]`**
  - Balanced Accuracy (`t=0.63`): **`[0.6861, 0.6984]`**
- **Protocol A (`interaction_bootstrap_25000_rows`):**
  - ROC-AUC: **`[0.7307, 0.7439]`**, Accuracy (`t=0.64`): **`[0.6727, 0.6830]`**, F1-Score: **`[0.7275, 0.7383]`**, Balanced Accuracy: **`[0.6657, 0.6765]`**.

---

## 17. Final Selected Model & Domain-Isolated Integration

- **Selected Artifact:** [`best_tuned_ednet_model.pkl`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/experiments/hyperparameter_tuning/models/best_tuned_ednet_model.pkl) (`xgboost` + `platt_sigmoid` calibration + `selected_threshold=0.63`, `tuned_v20261210_154536`).
- **Backend Integration ([`ednet_prediction.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/ednet_prediction.py), [`ml.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/api/v1/ml.py)):**
  - `GET /api/v1/ml/ednet/status` reports both `"baseline"` and `"tuned"` variants.
  - `POST /api/v1/ml/ednet/predict` supports `"model_variant": "baseline" | "tuned"`, validates inputs via strict Pydantic `extra="forbid"`, preserves `"baseline"` as automatic fallback if the tuned file is absent, and never modifies AdaptLearn's Python curriculum predictions or `backend/models/`.

---

## 18. Limitations

1. Tuned on the `10,000`-student representative sample (`1,144,048` rows) rather than all `784,309` corpus students (`95.3M` rows).
2. Optuna was not installed, so Randomized Search (`ParameterSampler`) with early stopping was used.
3. No deep sequential KT (DKT/SAKT/SAINT) comparison due to missing PyTorch (`torch`).
4. TOEIC English patterns do not transfer to AdaptLearn's Python programming curriculum.

---

## 19. Test Execution Results

- `pytest ml_pipeline/tests -v`: **`13 passed, 0 failed`** (`83.51s` — `9` baseline pipeline tests + `4` HPO, calibration, threshold, leakage & SHAP tests).
- `cd backend; pytest -v --tb=short`: **`698 passed, 1 skipped, 0 failed`** (`117.27s` — includes `test_ednet_api.py` baseline + tuned + fallback + leakage-rejection tests).
- `cd frontend` checks:
  - `npx tsc --noEmit`: **0 errors**
  - `npm run lint`: **0 errors, 0 warnings**
  - `npm test -- --run`: **21 passed, 0 failed** (`DashboardPage.test.tsx` 2 + `AdaptLearn.test.tsx` 19)
  - `npm run build`: **Succeeded** (`1781` modules compiled in `32.42s`)

---

## 20. Reproducibility Instructions

```powershell
# Re-run the full isolated tuning, ablation, calibration & SHAP experiment (~68 min)
python ml_pipeline/experiments/hyperparameter_tuning/run_tuning_pipeline.py

# Run all EdNet pipeline + HPO unit tests
pytest ml_pipeline/tests -v

# Run backend API regression tests (includes /api/v1/ml/ednet/* baseline + tuned tests)
cd backend
pytest -v --tb=short
```
