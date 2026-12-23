# EdNet-KT1 Continuation Execution Report

**Project:** AdaptLearn – Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models  
**Developer:** Anand D  
**Execution Date:** 2026-12-10  
**Report Path:** [`docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md)

---

### A. Existing Implementation Verified

Inspected and verified prior work in [`ml_pipeline/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/README.md), [`backend/app/ml/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/feature_engineering.py), [`backend/app/api/v1/ml.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/api/v1/ml.py), [`backend/app/explainability/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/explainability/explainers/shap_explainer.py), [`backend/models/model_registry.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/models/model_registry.json), [`docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md), and [`README.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/README.md):
- Confirmed prior audit JSONs (`dataset_audit_summary.json`, `behavioral_analysis_report.json`, `feature_schema.json`, `metadata_validation.json`, `manifest.json`) accurately reflected the earlier state (`784,309` files, `95,293,926` rows, `10,000`-student K-Means `k=5` Silhouette `0.5091`), while `questions.csv` was missing at session start.
- Preserved all 18 synthetic Python curriculum model artifacts in `backend/models/` untouched.

### B. Metadata Investigation & Acquisition

- Recursive repository search and local machine folder scan (`C:\Users\anand\Downloads`, `C:\Users\anand\Desktop`, `E:\`) confirmed only raw `KT1/` logs were initially present.
- Located official Riiid EdNet distribution (`https://github.com/riiid/ednet` -> `http://bit.ly/ednet-content` -> Google Drive file ID `117aYJAWG3GU48suS66NPaB82HwFj6xWS`) and downloaded `ednet_contents.zip` (`173,976` bytes) into [`contents/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/contents/questions.csv) outside `KT1/`.
- Extracted `questions.csv`, `lectures.csv`, `payments.csv`, `coupons.csv`.
- **Schema & Provenance Validation (`metadata_validation.json`):** `13,169` rows, 7 columns (`question_id, bundle_id, explanation_id, correct_answer, part, tags, deployed_at`), `0` missing/invalid `correct_answer` values (`b: 3,624`, `a: 3,499`, `c: 3,415`, `d: 2,631`), and **`12,284 / 12,284` (`100.0%`) exact match** against every unique `question_id` across all `784,309` `KT1/` CSVs.

### C. Dataset Information

- **Full Corpus (`KT1/`):** `784,309` student CSV files (`u1.csv`–`u840473.csv`), `95,293,926` interactions, `12,284` unique questions, `2.8614 GB`, UTC span `2017-04-18` to `2019-12-02`.
- **Supervised Cohort Preprocessed (`--max-students 10000`, `seed=42`, `deterministic_uniform_sample_seed_42`):**
  - Raw rows sampled: `1,144,377` -> dropped `285` invalid & `44` exact duplicates -> **`1,144,048` kept interactions** across `10,000` unique students (`0` dropped for missing metadata).
  - Target `is_correct` balance: **`746,653` Correct (`1`, `65.26%`)** vs. **`397,395` Incorrect (`0`, `34.74%`)**.
  - **Protocol A (`chrono` 80/10/10):** Train `915,238` (`8,630` students), Val `114,405` (`1,014` students), Test `114,405` (`946` students).
  - **Protocol B (`student` 80/10/10):** Train `925,220` (`8,000` students), Val `104,727` (`1,000` students), Test `114,101` (`1,000` students; zero user overlap).

### D. Feature Engineering

All 10 predictors in `MODEL_FEATURE_COLUMNS` are strictly causal pre-submission/historical features snapshotted via `StudentHistoryState.snapshot_features_before()` **prior to** `update_after_answer()`:
1. `elapsed_time`: Current item/bundle response duration (ms, validated `[0, 3,600,000]`).
2. `total_attempts`: Count of valid prior interactions by the student (`0` initially).
3. `previous_accuracy`: Cumulative prior accuracy `total_correct / total_attempts` (`0.0` at attempt 0).
4. `recent_accuracy`: Mean `is_correct` over the student's prior `min(10, total_attempts)` attempts.
5. `average_response_time`: Cumulative mean prior `elapsed_time` (ms).
6. `consecutive_wrong`: Streak of consecutive prior incorrect answers immediately before current item.
7. `question_attempt_number`: `1 +` count of prior attempts by the student on the same `question_id`.
8. `rolling_recent_response_time`: Mean `elapsed_time` over the prior 10 interactions (label-free).
9. `inter_attempt_gap_seconds`: Elapsed wall-clock seconds since the previous interaction, capped at `86,400s` (label-free).
10. `session_question_index`: 1-based item index within the current `solving_id` bundle/session (label-free).
*Excluded:* `user_answer`, `correct_answer`, `is_correct`, `user_id`, `solving_id`, `question_id`, `timestamp` (enforced by runtime leakage assertions in `train.py` and `predict.py`).

### E. Training & Evaluation Results

| Protocol | Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | PR-AUC | Brier | ECE | Gen Gap (Acc) | Train (s) | Infer (ms) | Size (bytes) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chrono` | `dummy_baseline` | 0.6346 | 0.6346 | 1.0000 | 0.0000 | 0.7764 | 0.5000 | 0.6346 | 0.3654 | 0.3654 | +0.0210 | 0.03 | 1.67 | 1,425 |
| `chrono` | `logistic_regression` | 0.6177 | 0.7024 | 0.6901 | 0.4922 | 0.6962 | 0.6268 | 0.7256 | 0.2341 | 0.1122 | +0.0093 | 1.88 | 146.88 | 2,477 |
| `chrono` | `random_forest` | 0.6121 | 0.7225 | 0.6310 | 0.5792 | 0.6737 | 0.6475 | 0.7509 | 0.2300 | 0.1103 | +0.0771 | 67.90 | 1,420.14 | 156,145,298 |
| `chrono` | **`xgboost`** | 0.6053 | 0.7314 | 0.5975 | 0.6190 | 0.6577 | **0.6515** | **0.7559** | 0.2321 | 0.1218 | +0.0312 | 11.61 | 700.73 | 960,977 |
| `chrono` | `lightgbm` | 0.6028 | 0.7323 | 0.5897 | 0.6256 | 0.6533 | 0.6502 | 0.7556 | 0.2327 | 0.1233 | +0.0324 | 5.43 | 1,354.99 | 710,984 |
| `student` | `dummy_baseline` | 0.6494 | 0.6494 | 1.0000 | 0.0000 | 0.7874 | 0.5000 | 0.6494 | 0.3506 | 0.3506 | +0.0027 | 0.08 | 2.03 | 1,425 |
| `student` | `logistic_regression` | 0.6253 | 0.7218 | 0.6885 | 0.5083 | 0.7048 | 0.6329 | 0.7375 | 0.2353 | 0.1355 | -0.0015 | 2.11 | 98.66 | 2,477 |
| `student` | `random_forest` | 0.6378 | 0.7381 | 0.6854 | 0.5495 | 0.7108 | 0.6638 | 0.7707 | 0.2245 | 0.1203 | +0.0530 | 59.81 | 1,232.84 | 162,195,858 |
| `student` | **`xgboost`** | 0.6299 | 0.7440 | 0.6557 | 0.5820 | 0.6970 | **0.6661** | **0.7728** | 0.2269 | 0.1303 | +0.0051 | 11.21 | 637.91 | 973,566 |
| `student` | `lightgbm` | 0.6301 | 0.7433 | 0.6575 | 0.5794 | 0.6978 | 0.6654 | 0.7725 | 0.2268 | 0.1297 | +0.0056 | 4.62 | 955.08 | 701,000 |

- **95% Bootstrap CIs (`xgboost` on `student_test`):** Accuracy `[0.6196, 0.6310]`, F1 `[0.6895, 0.7001]`, ROC-AUC `[0.6538, 0.6674]`.
- **Repeated-Seed Disjoint Student Stability (`seeds 42, 123, 2024`, LightGBM):** ROC-AUC **`0.6688 ± 0.0038`**, F1 **`0.7841 ± 0.0015`**, Accuracy **`0.6756 ± 0.0006`**.
- **Feature Ablation (`student_test`):** Label-Free Raw 7 (`0.6271` ROC-AUC) -> Core 7 Historical (`0.6578`) -> Full 10 Causal (`0.6643`) -> Full 10 + `toeic_part` (`0.6759` ROC-AUC, `0.7844` PR-AUC).

### F. Best Model

Selected **`xgboost`** (`best_ednet_kt1_model.pkl`, version `20261210_140734`, `n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `scale_pos_weight=0.5306`, `tree_method="hist"`) based on highest validation ROC-AUC (`0.6792`) across both protocols:
- Outperforms Logistic Regression (`+0.0332` ROC-AUC, `+0.0353` PR-AUC on `student_test`) and `dummy_baseline` (`0.5000` ROC-AUC, `0.0000` specificity).
- Exhibits near-zero overfitting (`+0.0051` accuracy generalization gap on `student` vs. `+0.0530` for Random Forest) while staying compact (`973 KB` vs. `162 MB` for Random Forest) and faster to infer (`638 ms` for `114,101` rows).

### G. Explainability (SHAP on Held-Out `student_test`, $N = 1,000$)

- **Global Mean `$|\text{SHAP}|$` Ranking (`shap_summary_global.png`, `shap_bar_importance.png`):**
  1. `elapsed_time` (`0.268173`)
  2. `previous_accuracy` (`0.258157`)
  3. `recent_accuracy` (`0.164313`)
  4. `total_attempts` (`0.076033`)
  5. `session_question_index` (`0.069820`)
  6. `rolling_recent_response_time` (`0.068864`)
  7. `consecutive_wrong` (`0.065195`)
  8. `inter_attempt_gap_seconds` (`0.055201`)
  9. `average_response_time` (`0.052678`)
  10. `question_attempt_number` (`0.048692`)
- **Local SHAP Explanations (`shap_local_explanations.png`):**
  - *High-Confidence Correct (`P(correct)=0.903`, True `1`):* `elapsed_time=8000` (`+0.75762`), `session_question_index=2` (`+0.6554`), `question_attempt_number=2` (`+0.30242`), `inter_attempt_gap_seconds=188.93` (`+0.27839`), `recent_accuracy=0.8` (`+0.13063`).
  - *High-Confidence Incorrect Risk (`P(correct)=0.1106`, True `0`):* `previous_accuracy=0.1509` (`-0.75187`), `recent_accuracy=0.0` (`-0.57704`), `inter_attempt_gap_seconds=8.252` (`-0.23359`), `consecutive_wrong=12` (`-0.23056`), `elapsed_time=1000` (`-0.16578`).

### H. Behavioral Analysis

- **K-Means Engagement Clustering (`N = 8,767` eligible sampled students with $\ge 5$ interactions, `k=5`):** Silhouette **`0.5091`**, Calinski-Harabasz **`5035.43`**, Davies-Bouldin **`0.6745`**, distinguishing casual single-session samplers (`54.74%`), persistent learners (`21.81%`, median `185` interactions), burst bundle takers (`16.62%`), high-repeat reviewers (`6.60%`), and zero-ms outliers (`0.23%`).
- **Response-Time Anomalies:** `2,707` zero-ms interactions (`0.237%`) and `16` idle `> 1h` rows (`0.001%`) across `1,144,377` interactions; `IsolationForest` (`N = 50,000`, `contamination = 0.05`) flagged `2,500` interactions (`median 14,000 ms` vs. `20,750 ms` normal).

### I. Testing Summary

- `pytest ml_pipeline/tests -v`: **`9 passed, 0 failed` (`169.78s`)**
- `cd backend; pytest -v --tb=short`: **`697 passed, 1 skipped, 0 failed` (`321.42s`)** (includes 3 new tests in `backend/tests/api/test_ednet_api.py`)
- `cd frontend` checks: `tsc --noEmit` (`0` errors), `npm run lint` (`0` warnings), `npm test -- --run` (**21 passed across 2 test files**), `npm run build` (succeeded).

### J. Files Created or Modified

- Acquired metadata: `contents/questions.csv`, `contents/lectures.csv`, `contents/payments.csv`, `contents/coupons.csv`
- ML Pipeline updates: [`ml_pipeline/config/config.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/config/config.json), [`ml_pipeline/src/feature_engineering.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/feature_engineering.py), [`ml_pipeline/src/preprocess.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/preprocess.py), [`ml_pipeline/src/train.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/train.py), [`ml_pipeline/src/evaluate.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/evaluate.py), [`ml_pipeline/src/research_validation.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/research_validation.py), [`ml_pipeline/src/predict.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/predict.py), [`ml_pipeline/src/run_all.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/run_all.py), [`ml_pipeline/tests/test_ednet_pipeline.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/tests/test_ednet_pipeline.py)
- Domain-Isolated FastAPI Interface: [`backend/app/ml/ednet_prediction.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/ednet_prediction.py), [`backend/app/schemas/ml.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/schemas/ml.py), [`backend/app/api/v1/ml.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/api/v1/ml.py), [`backend/tests/api/test_ednet_api.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/tests/api/test_ednet_api.py)
- Documentation: [`README.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/README.md), [`ml_pipeline/README.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/README.md), [`docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md), [`docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md)

### K. Remaining Limitations

1. **Subset vs. Full Corpus Scale:** Supervised training executed cleanly on `10,000` deterministically sampled real students (`1,144,048` interactions), not all `784,309` files (`95.3M` rows).
2. **Probability Calibration Shift:** Validation-tuned `scale_pos_weight=0.5306` maximized balanced F1 & ROC-AUC but yielded `ECE=0.1303` (`mean_predicted_prob=0.5191` vs. `0.6494` empirical base rate); Platt/isotonic post-calibration is recommended before probability thresholding.
3. **Domain & Platform Scope:** EdNet-KT1 represents TOEIC English learners; AdaptLearn's native curriculum is Python programming. No human pilot data has been collected on AdaptLearn.
4. **Environment Limits:** PyTorch is not installed (no DKT/SAINT sequence model), and Docker is not available on this Windows host.

### L. Final Status

**SUPERVISED TRAINING AND EVALUATION COMPLETED.**
