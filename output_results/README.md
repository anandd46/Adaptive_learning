# AdaptLearn — EdNet-KT1 Machine Learning Evaluation Results

Complete, reproducible held-out evaluation package generated from verified **EdNet-KT1** trained models (`.pkl` artifacts), held-out test parquet splits, and experiment logs under **`output_results/`**. All visualizations use **black-and-white academic styling at 300 DPI** with **Protocol A (Chronological)** and **Protocol B (Student-Wise)** results kept strictly separate.

---

## 1. Quick Summary

- **Dataset:** Real EdNet-KT1 (`10,000` sampled students / `1,144,048` clean interactions matched `100%` against official `contents/questions.csv`; full raw corpus = `784,309` student files / `95,293,926` rows).
- **Prediction Target:** `is_correct` (`1` = Correct `65.26%`, `0` = Incorrect `34.74%`).
- **Protocol A (Chronological 80/10/10):** `114,405` held-out test interactions (`946` students; `72,600` Correct `63.46%` vs `41,805` Incorrect `36.54%`). Best ROC-AUC = **`0.7349`** (**Tuned XGBoost**, Raw `t=0.50` & Platt `t=0.64`).
- **Protocol B (Student-Wise Disjoint 80/10/10):** `114,101` held-out test interactions (`1,000` unseen test students; `74,099` Correct `64.94%` vs `40,002` Incorrect `35.06%`). Best Overall Model = **`Tuned XGBoost + Platt Sigmoid Calibration (t = 0.63)`** with **`ROC-AUC = 0.7632`** (`95%` student-cluster CI `[0.7542, 0.7706]`), **`PR-AUC = 0.8504`**, **`Balanced Accuracy = 0.6931`**, **`MCC = 0.3715`**, **`Accuracy = 0.6944`**, **`Precision = 0.8059`**, **`Recall = 0.6974`**, **`Specificity = 0.6889`**, **`F1 = 0.7477`**, **`Log Loss = 0.5439`**, **`Brier Score = 0.1834`**, and **`ECE = 0.0076`**.

---

## 2. Protocol A vs. Protocol B Held-Out Summary Results

### Protocol A — Chronological Held-Out Test (`N = 114,405`)

| Stage | Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Bal Acc | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (10f) | Dummy Majority Baseline | 0.50 | 0.6346 | 0.6346 | 1.0000 | 0.7764 | 0.5000 | 0.6346 | 0.5000 | 0.0000 |
| Baseline (10f) | Logistic Regression | 0.50 | 0.6177 | 0.7024 | 0.6901 | 0.6962 | 0.6268 | 0.7256 | 0.5911 | 0.1811 |
| Baseline (10f) | Random Forest | 0.50 | 0.6121 | 0.7225 | 0.6310 | 0.6737 | 0.6475 | 0.7509 | 0.6051 | 0.2037 |
| Baseline (10f) | XGBoost | 0.50 | 0.6053 | 0.7314 | 0.5975 | 0.6577 | 0.6515 | 0.7559 | 0.6082 | 0.2086 |
| Baseline (10f) | LightGBM | 0.50 | 0.6028 | 0.7323 | 0.5897 | 0.6533 | 0.6502 | 0.7556 | 0.6077 | 0.2074 |
| Tuned (24f) | Tuned Logistic Regression | 0.50 | **0.6790** | 0.7580 | **0.7260** | **0.7417** | 0.7185 | 0.7981 | 0.6617 | 0.3190 |
| Tuned (24f) | Tuned Random Forest | 0.50 | 0.6609 | 0.7839 | 0.6427 | 0.7064 | 0.7286 | 0.8181 | 0.6676 | 0.3230 |
| Tuned (24f) | **Tuned XGBoost (Raw)** | 0.50 | 0.6646 | 0.7893 | 0.6430 | 0.7087 | **0.7349** | **0.8233** | 0.6725 | 0.3324 |
| Tuned (24f) | Tuned LightGBM | 0.50 | 0.6635 | **0.7907** | 0.6388 | 0.7067 | 0.7338 | 0.8228 | **0.6726** | **0.3325** |
| Tuned + Platt | **Tuned XGBoost + Platt** | 0.64 | 0.6787 | 0.7720 | 0.7005 | 0.7345 | **0.7349** | **0.8233** | 0.6706 | **0.3325** |

### Protocol B — Student-Wise Unseen Held-Out Test (`N = 114,101`, `1,000` Students)

| Stage | Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Bal Acc | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (10f) | Dummy Majority Baseline | 0.50 | 0.6494 | 0.6494 | 1.0000 | 0.7874 | 0.5000 | 0.6494 | 0.5000 | 0.0000 |
| Baseline (10f) | Logistic Regression | 0.50 | 0.6253 | 0.7218 | 0.6885 | 0.7048 | 0.6329 | 0.7375 | 0.5984 | 0.1935 |
| Baseline (10f) | Random Forest | 0.50 | 0.6378 | 0.7381 | 0.6854 | 0.7108 | 0.6638 | 0.7707 | 0.6175 | 0.2291 |
| Baseline (10f) | XGBoost | 0.50 | 0.6299 | 0.7440 | 0.6557 | 0.6970 | 0.6661 | 0.7728 | 0.6189 | 0.2293 |
| Baseline (10f) | LightGBM | 0.50 | 0.6301 | 0.7433 | 0.6575 | 0.6978 | 0.6654 | 0.7725 | 0.6184 | 0.2286 |
| Tuned (24f) | Tuned Logistic Regression | 0.50 | 0.6876 | 0.7790 | 0.7245 | 0.7507 | 0.7385 | 0.8275 | 0.6719 | 0.3354 |
| Tuned (24f) | Tuned Random Forest | 0.50 | 0.6963 | 0.7986 | 0.7119 | 0.7528 | 0.7599 | 0.8486 | 0.6896 | 0.3665 |
| Tuned (24f) | Tuned XGBoost (Raw) | 0.50 | 0.6896 | **0.8098** | 0.6822 | 0.7406 | **0.7632** | **0.8504** | 0.6927 | 0.3695 |
| Tuned (24f) | Tuned LightGBM | 0.50 | 0.6887 | 0.8090 | 0.6816 | 0.7398 | 0.7624 | 0.8498 | 0.6918 | 0.3676 |
| Tuned + Platt | **Tuned XGBoost + Platt (Bal-Opt)** | **0.63** | 0.6944 | 0.8059 | 0.6974 | 0.7477 | **0.7632** | **0.8504** | **0.6931** | **0.3715** |
| Tuned + Platt | Tuned XGBoost + Platt (F1-Opt) | 0.39 | **0.7105** | 0.7097 | **0.9378** | **0.8080** | **0.7632** | **0.8504** | 0.6136 | 0.3107 |

---

## 3. Complete Catalog of Generated Images (`output_results/graphs/`, `35` PNGs @ 300 DPI)

### Performance Comparison Graphs (Separate Protocol A & Protocol B)

| Image File | Description | Corresponding Model Results |
|---|---|---|
| [`graphs/performance_protocol_A.png`](graphs/performance_protocol_A.png) | Protocol A grouped B&W bar chart (Accuracy, Precision, Recall, F1, ROC-AUC across all 10 evaluations) | Best ROC-AUC: Tuned XGBoost (`0.7349`); Best Accuracy/F1: Tuned LR (`0.6790`/`0.7417`) |
| [`graphs/performance_protocol_B.png`](graphs/performance_protocol_B.png) | Protocol B grouped B&W bar chart (Accuracy, Precision, Recall, F1, ROC-AUC across all 11 evaluations) | Best Overall: Tuned XGBoost+Platt `t=0.63` (`AUC=0.7632`, `BalAcc=0.6931`, `MCC=0.3715`) |
| [`graphs/model_accuracy_comparison.png`](graphs/model_accuracy_comparison.png) | Separate Protocol A & B held-out Accuracy panels (Baseline 10f vs Tuned 24f) | Protocol A Tuned LR `0.6790`; Protocol B Tuned RF `0.6963` (`0.7105` Platt XGB @ `t=0.39`) |
| [`graphs/precision_recall_f1_comparison.png`](graphs/precision_recall_f1_comparison.png) | Separate Protocol A & B Precision, Recall, and F1-score comparison | Tuned XGBoost+Platt `t=0.63`: `Prec=0.8059`, `Rec=0.6974`, `F1=0.7477` |
| [`graphs/roc_auc_comparison.png`](graphs/roc_auc_comparison.png) | Separate Protocol A & B ROC-AUC bar comparison (Baseline 10f vs Tuned 24f vs 0.50 random floor) | Protocol A Tuned XGB `0.7349` (+0.0834 vs Base); Protocol B Tuned XGB `0.7632` (+0.0971 vs Base) |
| [`graphs/protocol_comparison.png`](graphs/protocol_comparison.png) | Side-by-side Protocol A vs Protocol B ROC-AUC & Balanced Accuracy across LR, RF, XGBoost, LightGBM | Protocol B outperforms Protocol A across all 4 families (`+0.0283` AUC on Tuned XGBoost) |
| [`graphs/evaluation_metrics_heatmap.png`](graphs/evaluation_metrics_heatmap.png) | Grayscale heatmap of 9 metrics across all 21 evaluations | Highlights Tuned XGBoost+Platt (`t=0.63`) leading MCC (`0.3715`) & BalAcc (`0.6931`) |
| [`graphs/training_vs_testing_performance.png`](graphs/training_vs_testing_performance.png) | Train vs Held-Out Test ROC-AUC and generalization gap comparison | Tuned RF has highest gap (`+0.0862` B); Tuned XGBoost gap only `+0.0309` (B) |

### ROC & Precision-Recall Curves (Protocol-Separated + Individual Models)

| Image File | Description | Corresponding Model Results |
|---|---|---|
| [`graphs/roc_curves_protocol_a.png`](graphs/roc_curves_protocol_a.png) | Protocol A ROC curves for all saved `.pkl` models | Base XGBoost `0.6515`, LGBM `0.6502`, RF `0.6475`, LR `0.6268`, Dummy `0.5000` |
| [`graphs/roc_curves_protocol_b.png`](graphs/roc_curves_protocol_b.png) | Protocol B ROC curves for all saved `.pkl` models | Tuned XGB `0.7632`, Base XGB `0.6661`, LGBM `0.6654`, RF `0.6638`, LR `0.6329`, Dummy `0.5000` |
| [`graphs/roc_curves.png`](graphs/roc_curves.png) | Side-by-side Protocol A & Protocol B ROC panels | Same exact `.pkl` held-out ROC curves per protocol |
| [`graphs/precision_recall_curves_protocol_a.png`](graphs/precision_recall_curves_protocol_a.png) | Protocol A Precision-Recall curves vs prevalence floor (`0.6346`) | Base XGBoost `AP=0.7559`, LGBM `0.7556`, RF `0.7509`, LR `0.7256` |
| [`graphs/precision_recall_curves_protocol_b.png`](graphs/precision_recall_curves_protocol_b.png) | Protocol B Precision-Recall curves vs prevalence floor (`0.6494`) | Tuned XGBoost `AP=0.8504`, Base XGB `0.7728`, LGBM `0.7725`, RF `0.7707`, LR `0.7375` |
| [`graphs/precision_recall_curves.png`](graphs/precision_recall_curves.png) | Side-by-side Protocol A & Protocol B PR panels | Same exact `.pkl` held-out PR curves per protocol |
| [`graphs/roc_individual_protocol_a_dummy_baseline.png`](graphs/roc_individual_protocol_a_dummy_baseline.png) | Individual ROC curve — Protocol A Dummy Baseline | `AUC = 0.5000` |
| [`graphs/roc_individual_protocol_a_logistic_regression.png`](graphs/roc_individual_protocol_a_logistic_regression.png) | Individual ROC curve — Protocol A Baseline Logistic Regression | `AUC = 0.6268` |
| [`graphs/roc_individual_protocol_a_random_forest.png`](graphs/roc_individual_protocol_a_random_forest.png) | Individual ROC curve — Protocol A Baseline Random Forest | `AUC = 0.6475` |
| [`graphs/roc_individual_protocol_a_xgboost.png`](graphs/roc_individual_protocol_a_xgboost.png) | Individual ROC curve — Protocol A Baseline XGBoost | `AUC = 0.6515` |
| [`graphs/roc_individual_protocol_a_lightgbm.png`](graphs/roc_individual_protocol_a_lightgbm.png) | Individual ROC curve — Protocol A Baseline LightGBM | `AUC = 0.6502` |
| [`graphs/roc_individual_protocol_b_dummy_baseline.png`](graphs/roc_individual_protocol_b_dummy_baseline.png) | Individual ROC curve — Protocol B Dummy Baseline | `AUC = 0.5000` |
| [`graphs/roc_individual_protocol_b_logistic_regression.png`](graphs/roc_individual_protocol_b_logistic_regression.png) | Individual ROC curve — Protocol B Baseline Logistic Regression | `AUC = 0.6329` |
| [`graphs/roc_individual_protocol_b_random_forest.png`](graphs/roc_individual_protocol_b_random_forest.png) | Individual ROC curve — Protocol B Baseline Random Forest | `AUC = 0.6638` |
| [`graphs/roc_individual_protocol_b_xgboost.png`](graphs/roc_individual_protocol_b_xgboost.png) | Individual ROC curve — Protocol B Baseline XGBoost | `AUC = 0.6661` |
| [`graphs/roc_individual_protocol_b_lightgbm.png`](graphs/roc_individual_protocol_b_lightgbm.png) | Individual ROC curve — Protocol B Baseline LightGBM | `AUC = 0.6654` |
| [`graphs/roc_individual_protocol_b_tuned_xgboost_raw.png`](graphs/roc_individual_protocol_b_tuned_xgboost_raw.png) | Individual ROC curve — Protocol B Tuned XGBoost (24-Feat) | `AUC = 0.7632` (Platt monotonic scaling shares identical `0.7632`) |

### Feature Ablation, HPO, Calibration, Learning Curve & SHAP Graphs

| Image File | Description | Corresponding Results |
|---|---|---|
| [`graphs/feature_ablation_comparison.png`](graphs/feature_ablation_comparison.png) | Experiments A–F ROC-AUC, PR-AUC, and delta vs Exp A (fixed LightGBM) | `Exp_A=0.6661`, `B=0.6529`, `C=0.6051`, `D=0.5975`, `E=0.7132`, **`F=0.7625` (+0.0964)** |
| [`graphs/hyperparameter_tuning.png`](graphs/hyperparameter_tuning.png) | Protocol B randomized HPO trial trajectories & XGBoost Spearman param drivers | Top drivers: `max_depth`, `best_iteration`, `n_estimators` |
| [`graphs/calibration_curves.png`](graphs/calibration_curves.png) | Validation calibration selection + Held-out Protocol B reliability curves | Platt Sigmoid reduces test ECE from `0.1303` (base) / `0.1063` (raw tuned) to **`0.0076`** |
| [`graphs/threshold_optimization.png`](graphs/threshold_optimization.png) | Validation threshold sweep (`0.30`–`0.70`) for Accuracy, F1, Balanced Acc, Specificity, Sensitivity | Selected `t=0.63` (`BalAcc=0.6991` val / `0.6931` test) vs `t=0.39` (`F1=0.8091` val / `0.8080` test) |
| [`graphs/learning_curve.png`](graphs/learning_curve.png) | Train & validation ROC-AUC across 10%–100% training fractions (Baseline XGBoost) | Val ROC-AUC converges smoothly `0.6698` → `0.6772` |
| [`graphs/feature_importance.png`](graphs/feature_importance.png) | Multi-model baseline 10f importance + Tuned XGBoost 24f split-gain top 15 | Baseline top: `recent_accuracy`/`previous_accuracy`; Tuned top: `train_question_pass_rate` |
| [`graphs/shap_summary.png`](graphs/shap_summary.png) | Grayscale SHAP beeswarm summary (`TreeExplainer`, Protocol B test `N=1,000`) | Shows positive/negative log-odds distribution across top 15 features |
| [`graphs/shap_global_importance.png`](graphs/shap_global_importance.png) | Mean `|SHAP|` global top 15 bar chart | `#1 train_question_pass_rate (0.6642)`, `#2 previous_accuracy (0.2154)`, `#3 same_part_prior_accuracy (0.1721)` |
| [`graphs/shap_dependence_plots.png`](graphs/shap_dependence_plots.png) | SHAP dependence scatter plots for top 3 global features | Non-linear response curves for item pass rate, prior accuracy, and part accuracy |
| [`graphs/shap_local_explanations.png`](graphs/shap_local_explanations.png) | Local SHAP explanations (high-prob correct `0.9834` vs risk `0.0596`) | Demonstrates exact additive feature breakdown per student attempt |

---

## 4. Confusion Matrices (`output_results/confusion_matrices/`, `21` PNGs @ 300 DPI)

Every image shows raw counts (`TN`, `FP`, `FN`, `TP`) and row-normalized percentages in black-and-white academic grayscale (`cmap="Greys"`), matching [`tables/Confusion_Matrix_Values.csv`](tables/Confusion_Matrix_Values.csv).

### Protocol A (`confusion_matrices/protocol_A/`, `N = 114,405`)

- [`cm_protocol_a_baseline_dummy_baseline.png`](confusion_matrices/protocol_A/cm_protocol_a_baseline_dummy_baseline.png) — `TN=0, FP=41,805, FN=0, TP=72,600` (`Acc=0.6346, BalAcc=0.5000, MCC=0.0000`)
- [`cm_protocol_a_baseline_logistic_regression.png`](confusion_matrices/protocol_A/cm_protocol_a_baseline_logistic_regression.png) — `TN=20,575, FP=21,230, FN=22,502, TP=50,098` (`Acc=0.6177, BalAcc=0.5911, MCC=0.1811`)
- [`cm_protocol_a_baseline_random_forest.png`](confusion_matrices/protocol_A/cm_protocol_a_baseline_random_forest.png) — `TN=24,212, FP=17,593, FN=26,786, TP=45,814` (`Acc=0.6121, BalAcc=0.6051, MCC=0.2037`)
- [`cm_protocol_a_baseline_xgboost.png`](confusion_matrices/protocol_A/cm_protocol_a_baseline_xgboost.png) — `TN=25,877, FP=15,928, FN=29,222, TP=43,378` (`Acc=0.6053, BalAcc=0.6082, MCC=0.2086`)
- [`cm_protocol_a_baseline_lightgbm.png`](confusion_matrices/protocol_A/cm_protocol_a_baseline_lightgbm.png) — `TN=26,153, FP=15,652, FN=29,787, TP=42,813` (`Acc=0.6028, BalAcc=0.6077, MCC=0.2074`)
- [`cm_protocol_a_tuned_logistic_regression.png`](confusion_matrices/protocol_A/cm_protocol_a_tuned_logistic_regression.png) — `TN=24,977, FP=16,828, FN=19,891, TP=52,709` (`Acc=0.6790, BalAcc=0.6617, MCC=0.3190`)
- [`cm_protocol_a_tuned_random_forest.png`](confusion_matrices/protocol_A/cm_protocol_a_tuned_random_forest.png) — `TN=28,945, FP=12,860, FN=25,937, TP=46,663` (`Acc=0.6609, BalAcc=0.6676, MCC=0.3230`)
- [`cm_protocol_a_tuned_xgboost.png`](confusion_matrices/protocol_A/cm_protocol_a_tuned_xgboost.png) — `TN=29,345, FP=12,460, FN=25,917, TP=46,683` (`Acc=0.6646, BalAcc=0.6725, MCC=0.3324`)
- [`cm_protocol_a_tuned_lightgbm.png`](confusion_matrices/protocol_A/cm_protocol_a_tuned_lightgbm.png) — `TN=29,529, FP=12,276, FN=26,221, TP=46,379` (`Acc=0.6635, BalAcc=0.6726, MCC=0.3325`)
- [`cm_protocol_a_tuned_xgboost_platt_t064.png`](confusion_matrices/protocol_A/cm_protocol_a_tuned_xgboost_platt_t064.png) — `TN=26,786, FP=15,019, FN=21,744, TP=50,856` (`Acc=0.6787, BalAcc=0.6706, MCC=0.3325`)

### Protocol B (`confusion_matrices/protocol_B/`, `N = 114,101`)

- [`cm_protocol_b_baseline_dummy_baseline.png`](confusion_matrices/protocol_B/cm_protocol_b_baseline_dummy_baseline.png) — `TN=0, FP=40,002, FN=0, TP=74,099` (`Acc=0.6494, BalAcc=0.5000, MCC=0.0000`)
- [`cm_protocol_b_baseline_logistic_regression.png`](confusion_matrices/protocol_B/cm_protocol_b_baseline_logistic_regression.png) — `TN=20,334, FP=19,668, FN=23,080, TP=51,019` (`Acc=0.6253, BalAcc=0.5984, MCC=0.1935`)
- [`cm_protocol_b_baseline_random_forest.png`](confusion_matrices/protocol_B/cm_protocol_b_baseline_random_forest.png) — `TN=21,983, FP=18,019, FN=23,312, TP=50,787` (`Acc=0.6378, BalAcc=0.6175, MCC=0.2291`)
- [`cm_protocol_b_baseline_xgboost.png`](confusion_matrices/protocol_B/cm_protocol_b_baseline_xgboost.png) — `TN=23,283, FP=16,719, FN=25,514, TP=48,585` (`Acc=0.6299, BalAcc=0.6189, MCC=0.2293`)
- [`cm_protocol_b_baseline_lightgbm.png`](confusion_matrices/protocol_B/cm_protocol_b_baseline_lightgbm.png) — `TN=23,177, FP=16,825, FN=25,381, TP=48,718` (`Acc=0.6301, BalAcc=0.6184, MCC=0.2286`)
- [`cm_protocol_b_tuned_logistic_regression.png`](confusion_matrices/protocol_B/cm_protocol_b_tuned_logistic_regression.png) — `TN=24,773, FP=15,229, FN=20,417, TP=53,682` (`Acc=0.6876, BalAcc=0.6719, MCC=0.3354`)
- [`cm_protocol_b_tuned_random_forest.png`](confusion_matrices/protocol_B/cm_protocol_b_tuned_random_forest.png) — `TN=26,695, FP=13,307, FN=21,346, TP=52,753` (`Acc=0.6963, BalAcc=0.6896, MCC=0.3665`)
- [`cm_protocol_b_tuned_xgboost.png`](confusion_matrices/protocol_B/cm_protocol_b_tuned_xgboost.png) — `TN=28,130, FP=11,872, FN=23,548, TP=50,551` (`Acc=0.6896, BalAcc=0.6927, MCC=0.3695`)
- [`cm_protocol_b_tuned_lightgbm.png`](confusion_matrices/protocol_B/cm_protocol_b_tuned_lightgbm.png) — `TN=28,078, FP=11,924, FN=23,594, TP=50,505` (`Acc=0.6887, BalAcc=0.6918, MCC=0.3676`)
- [`cm_protocol_b_tuned_xgboost_platt_t063.png`](confusion_matrices/protocol_B/cm_protocol_b_tuned_xgboost_platt_t063.png) — `TN=27,556, FP=12,446, FN=22,424, TP=51,675` (`Acc=0.6944, BalAcc=0.6931, MCC=0.3715`) — **Selected Deployment Configuration**
- [`cm_protocol_b_tuned_xgboost_platt_t039.png`](confusion_matrices/protocol_B/cm_protocol_b_tuned_xgboost_platt_t039.png) — `TN=11,571, FP=28,431, FN=4,606, TP=69,493` (`Acc=0.7105, BalAcc=0.6136, MCC=0.3107`)

---

## 5. Companion Reports & CSV Tables

- **Reports ([`reports/`](reports/)):** [`Complete_ML_Evaluation_Report.md`](reports/Complete_ML_Evaluation_Report.md), [`Protocol_A_Results.md`](reports/Protocol_A_Results.md), [`Protocol_B_Results.md`](reports/Protocol_B_Results.md), [`Model_Wise_Results.md`](reports/Model_Wise_Results.md), [`Feature_Ablation_Report.md`](reports/Feature_Ablation_Report.md), [`SHAP_Explainability_Report.md`](reports/SHAP_Explainability_Report.md), [`Research_Observations_and_Limitations.md`](reports/Research_Observations_and_Limitations.md).
- **Tables ([`tables/`](tables/)):** [`All_Model_Metrics.csv`](tables/All_Model_Metrics.csv), [`Protocol_A_Metrics.csv`](tables/Protocol_A_Metrics.csv), [`Protocol_B_Metrics.csv`](tables/Protocol_B_Metrics.csv), [`Confusion_Matrix_Values.csv`](tables/Confusion_Matrix_Values.csv), [`Feature_Ablation_Results.csv`](tables/Feature_Ablation_Results.csv), [`Hyperparameter_Results.csv`](tables/Hyperparameter_Results.csv), [`Dataset_Statistics.csv`](tables/Dataset_Statistics.csv), [`Statistical_Comparison_Results.csv`](tables/Statistical_Comparison_Results.csv), [`Calibration_Results.csv`](tables/Calibration_Results.csv), [`Threshold_Optimization.csv`](tables/Threshold_Optimization.csv), [`Class_Imbalance_Results.csv`](tables/Class_Imbalance_Results.csv), [`Learning_Curve_Data.csv`](tables/Learning_Curve_Data.csv), [`Feature_Importance_Comparison.csv`](tables/Feature_Importance_Comparison.csv), [`SHAP_Global_Importance.csv`](tables/SHAP_Global_Importance.csv), [`ROC_Curve_Data.csv`](tables/ROC_Curve_Data.csv), [`PR_Curve_Data.csv`](tables/PR_Curve_Data.csv).
- **Reproduce:** `python output_results/metadata/run_evaluation_export.py`
