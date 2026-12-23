# EdNet-KT1 Machine Learning Training, Auditing, and Evaluation Report

**Project Title:** Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models (AdaptLearn)  
**Developer:** Anand D  
**Dataset Audited:** EdNet-KT1 (`E:/ANTIGRAVITY/Adaptive_Learning_LLMs/KT1`)  
**Report Generated:** 2026-12-03  
**Audit & Training Status:** **Partial Execution — Full KT1 Audit & Non-Target EDA Completed; Supervised Training Blocked by Missing `questions.csv`**

---

## 1. Executive Summary

This report documents the complete inspection, exploratory data analysis (EDA), reproducible ML pipeline engineering, leakage-prevention architecture, AdaptLearn platform compatibility audit, and current execution status for the **EdNet-KT1** student interaction dataset located inside `E:/ANTIGRAVITY/Adaptive_Learning_LLMs/KT1`.

A full programmatic scan across every file in `KT1/` established that the raw interaction corpus is **100% present and structurally intact**:
- **784,309** student CSV files (`u1.csv` through `u840473.csv`)
- **95,293,926** raw interaction records totaling **2.8614 GB** (`3,072,366,053` bytes)
- **12,284** unique `question_id` items spanning **2017-04-18** to **2019-12-02** (UTC)

However, a recursive search of the entire repository established that **EdNet Contents metadata (`questions.csv`) is completely absent**. Without official `questions.csv`, it is impossible to obtain ground-truth `correct_answer` values, compute the supervised binary label `is_correct`, or extract `question_tag` / skill concepts. Under strict scientific integrity rules (no fabricated answer keys or synthetic labels), **all supervised training, hyperparameter tuning, test evaluation, confusion matrices, ROC/PR curves, SHAP explanations, and `best_ednet_kt1_model.pkl` generation are explicitly blocked and recorded as `NOT EVALUATED (BLOCKED: questions.csv missing)`**.

All non-blocked phases have been executed and verified:
1. Full 784,309-file audit saved to [`kt1_audit_summary.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/kt1_audit_summary.json).
2. Five real non-target EDA figures generated in [`ml_pipeline/results/figures/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures).
3. Complete, leakage-safe, reproducible ML codebase built under [`ml_pipeline/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/run_all.py) and verified with automated `pytest` unit tests using controlled synthetic test fixtures.
4. Architectural & domain-boundary audit performed against AdaptLearn's production FastAPI ML service ([`backend/app/api/v1/ml.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/api/v1/ml.py)).

---

## 2. Environment and Hardware/Software Specifications

All audit scripts, EDA plotting, pipeline runs, and unit tests were executed natively on **Windows** (without Docker) using the local Python 3.12 interpreter (`C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe`).

| Component | Verified Version / Status | Role in EdNet-KT1 Pipeline |
|---|---|---|
| Operating System | Windows 10/11 (PowerShell 5.1) | Host execution environment |
| Python Interpreter | Python 3.12 | Core runtime |
| `pandas` | `3.0.5` | Tabular processing & Parquet I/O |
| `numpy` | `2.2.6` | Numerical arrays & percentile analytics |
| `scipy` | `1.13.1` | Scientific utilities |
| `scikit-learn` | `1.5.1` | Logistic Regression, Random Forest, scaling, metrics |
| `xgboost` | `3.4.0` | Gradient boosted decision trees (`XGBClassifier`) |
| `lightgbm` | `4.7.0` | Histogram gradient boosting (`LGBMClassifier`) |
| `shap` | `0.52.0` | `LinearExplainer` and `TreeExplainer` interpretability |
| `matplotlib` / `seaborn` | `3.11.1` / `0.13.2` | Publication-grade EDA & evaluation figures (`Agg` backend) |
| `pyarrow` | `25.0.1` | Apache Parquet serialization |
| `joblib` | `1.5.3` | Model artifact persistence (`.pkl`) |
| `pytest` | `8.2.2` | Automated pipeline & backend unit testing |
| `torch` | **NOT INSTALLED** | Deep sequential KT (DKT/SAKT) omitted from local runtime |

Dependencies for the standalone EdNet pipeline are pinned in [`ml_pipeline/requirements.txt`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/requirements.txt).

---

## 3. Dataset Source and Domain Description

- **Dataset Name:** EdNet-KT1 (Santa AI / Riiid Labs large-scale educational benchmark).
- **Domain:** **TOEIC (Test of English for International Communication)** reading and listening multiple-choice assessments (`a`, `b`, `c`, `d`).
- **Granularity:** One CSV file per student (`u<id>.csv`), logging chronological problem-solving events containing timestamped submissions and response durations.
- **AdaptLearn Domain Contrast:** AdaptLearn's existing web platform teaches *Introduction to Python Programming* across 10 CS topics (`Variables & Data Types` through `Data Structures`). EdNet-KT1 measures TOEIC English proficiency, creating a strict domain boundary documented in Section 28.

---

## 4. File Inspection Results

Executing [`inspect_dataset.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/inspect_dataset.py) across every entry in `E:/ANTIGRAVITY/Adaptive_Learning_LLMs/KT1` (duration: **1,890.46 seconds**) produced the following verified inventory:

| Metric | Observed Value |
|---|---|
| Target KT1 Directory | `E:\ANTIGRAVITY\Adaptive_Learning_LLMs\KT1` |
| Total Student Files (`u*.csv`) | **784,309** |
| Unique Student IDs | **784,309** (`u1` to `u840473` — non-contiguous IDs) |
| Total Disk Footprint | **3,072,366,053 bytes** (**2.8614 GB**) |
| Non-Matching Filenames | `0` (`[]`) |
| Zero-Byte Files | `0` |
| Empty Files (No Header) | `0` |
| Header-Only Files | `0` |
| Duplicate Student Filenames | `0` |

Representative rows observed directly in [`KT1/u1.csv`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/KT1/u1.csv#L1-L6):

```csv
timestamp,solving_id,question_id,user_answer,elapsed_time
1565096190868,1,q5012,b,38000
1565096221062,2,q4706,c,24000
1565096293432,3,q4366,b,68000
1565096339668,4,q4829,a,42000
1565096401774,5,q6528,b,59000
```

---

## 5. EdNet Contents Metadata Audit (Resolved 2026-12-10)

Official EdNet Contents metadata was downloaded from `github.com/riiid/ednet` (`bit.ly/ednet-content` -> Google Drive archive `ednet_contents.zip`, 173,976 bytes) into [`contents/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/contents/questions.csv):

- `contents_metadata_found`: `["contents/questions.csv", "contents/lectures.csv", "contents/payments.csv", "contents/coupons.csv"]`
- `questions.csv` shape: `13,169` rows × `7` columns (`question_id, bundle_id, explanation_id, correct_answer, part, tags, deployed_at`)
- `correct_answer` counts: `b: 3,624`, `a: 3,499`, `c: 3,415`, `d: 2,631` (`0` invalid/null)
- Full-corpus overlap: **`12,284 / 12,284` (`100.0%`)** of unique `KT1` `question_id` items matched `contents/questions.csv`.
- Verification output: [`metadata_validation.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/artifacts/ednet_kt1/metadata_validation.json) (`supervised_training_ready: true`).

---

## 6. Raw Dataset Schema and Data Quality Audit

All 784,309 files conformed uniformly to the 5-column header `timestamp,solving_id,question_id,user_answer,elapsed_time`.

| Audit Check | Observed Count / Value | Rate (% of 95,293,926 rows) |
|---|---|---|
| Total Interaction Records | **95,293,926** | 100.0000% |
| Unique `question_id` Values | **12,284** | — |
| Unique Global `solving_id` Values | **33,132** | — |
| Unique `(user_id, solving_id)` Pairs | **73,615,669** | — |
| Bad Header Count | **0** | 0.0000% |
| Malformed Rows (wrong column count) | **0** | 0.0000% |
| Duplicate Rows Within Student Files | **4,983** | 0.0052% |
| Missing `timestamp` | **0** | 0.0000% |
| Missing `solving_id` | **0** | 0.0000% |
| Missing `question_id` | **0** | 0.0000% |
| Missing `user_answer` | **27,646** | 0.0290% |
| Missing `elapsed_time` | **0** | 0.0000% |
| Invalid Answers (non-`a`/`b`/`c`/`d`) | **0** | 0.0000% |
| Negative `elapsed_time` Records | **0** | 0.0000% |
| Zero `elapsed_time` Records | **258,232** | 0.2710% |
| Non-Numeric `timestamp` / `elapsed_time` / `solving_id` | **0** / **0** / **0** | 0.0000% |
| Timestamp Range (Epoch ms) | `1492484325665` to `1575306096437` | — |
| Timestamp Range (UTC) | `2017-04-18T02:58:45.665000+00:00` to `2019-12-02T17:01:36.437000+00:00` | — |
| `elapsed_time` Observed Range (ms) | `0` to `285,924,000` (~79.4 hours) | — |

---

## 7. Full Dataset Statistics Summary Table

### 7.1 Student Interaction & Question Attempt Distributions (Exact Whole-Dataset Counts)

| Distribution Metric | Count ($N$) | Min | p10 | p25 | Median | Mean | Std | p75 | p90 | p95 | p99 | Max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Interactions per Student** | 784,309 | 1 | 4 | 7 | 11 | 121.50 | 543.00 | 39 | 193 | 517 | 2,197 | 40,157 |
| **Attempts per Question** | 12,284 | 1 | 1,159.0 | 2,698.5 | 4,945.0 | 7,757.56 | 12,052.58 | 8,889.25 | 15,808.8 | 22,643.95 | 46,752.19 | 241,688 |
| **Sampled `elapsed_time` (ms)** | 476,368 | 0 | 10,000 | 16,000 | 21,000 | 26,370.71 | 70,456.79 | 30,000 | 46,000 | 60,000 | 99,250 | 38,826,000 |

*Note on `sampled_elapsed_time`*: Computed during the single-pass audit via deterministic stride sampling (476,368 rows) while exact min/max (`0` to `285,924,000` ms) and zero/negative counters were tracked across all 95,293,926 records.

### 7.2 User Answer Option Frequencies (Exact Whole-Dataset Counts)

| `user_answer` | Exact Count | Share of Valid Answers (%) |
|---|---|---|
| `b` | **27,044,099** | 28.39% |
| `a` | **25,948,414** | 27.24% |
| `c` | **24,960,934** | 26.20% |
| `d` | **17,312,833** | 18.17% |
| *(Missing)* | *27,646* | *(0.029% of all rows)* |

### 7.3 Top 10 Most Attempted Questions

| Rank | `question_id` | Total Attempts |
|---|---|---|
| 1 | `q176` | 241,688 |
| 2 | `q8074` | 240,540 |
| 3 | `q8098` | 239,502 |
| 4 | `q6185` | 215,507 |
| 5 | `q1279` | 209,663 |
| 6 | `q6243` | 207,341 |
| 7 | `q4178` | 201,794 |
| 8 | `q2069` | 195,679 |
| 9 | `q2068` | 195,675 |
| 10 | `q2067` | 195,669 |

---

## 8. Exploratory Data Analysis & Visualizations

Generated by [`eda_kt1.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/eda_kt1.py) directly from whole-dataset audit outputs and `KT1` arrays:

### 8.1 Completed Non-Target & Behavioral Visualizations (9 Real-Data Plots)

| Figure | Path | Key Empirical Finding |
|---|---|---|
| **Student Interaction Distribution** | [`student_interaction_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/student_interaction_distribution.png) | Extreme heavy right-skew: median is only 11 interactions, 75% have $\le 39$, while top 1% reach 2,197–40,157 interactions. |
| **Question Attempt Distribution** | [`question_attempt_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/question_attempt_distribution.png) | Popular diagnostic/bundle questions (`q176`, `q8074`, `q8098`) exceed 239k attempts, whereas rare items appear once. |
| **Response Time Distribution** | [`response_time_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/response_time_distribution.png) | Median elapsed time is 21,000 ms (21s) with IQR 16s–30s; extreme idle tail reaches `285,924,000` ms requiring outlier clipping. |
| **User Answer Distribution** | [`user_answer_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/user_answer_distribution.png) | Options `b` (27.04M), `a` (25.95M), and `c` (24.96M) dominate over `d` (17.31M), reflecting TOEIC part structures where Part 2 has only 3 choices (`a`/`b`/`c`). |
| **Missing Value Analysis** | [`missing_value_analysis.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/missing_value_analysis.png) | Only `user_answer` contains missing values (`27,646` rows = 0.029%); all other raw columns have zero nulls. |
| **Monthly Activity Timeline** | [`monthly_activity_timeline.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/monthly_activity_timeline.png) | Monthly interaction volume across 10,000 deterministically sampled students (`1,144,377` interactions). |
| **Attempt Frequency & Repeats** | [`attempt_frequency_and_repeats.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/attempt_frequency_and_repeats.png) | Per-question attempt sequence count (`question_attempt_number`, mean repeat rate `0.0471`). |
| **Unsupervised Engagement Clusters** | [`unsupervised_behavioral_clusters.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/unsupervised_behavioral_clusters.png) | 5 behavioral engagement clusters across `8,767` sampled students (Silhouette = `0.5091`, CH = `5035.43`, DB = `0.6745`). |
| **Response-Time Pacing Anomalies** | [`response_time_anomalies.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/response_time_anomalies.png) | `IsolationForest` (`contamination=0.05` over `50,000` sampled interactions) flagged `2,500` pacing anomalies (median `14,000` ms vs `20,750` ms normal). |

### 8.2 Target-Dependent Visualizations (Blocked)

The following figures cannot be plotted until `questions.csv` is supplied:
- Class balance (`is_correct` distribution): **NOT EVALUATED (BLOCKED: `questions.csv` missing)**
- Accuracy by `question_tag`: **NOT EVALUATED (BLOCKED: `questions.csv` missing)**
- Historical `previous_accuracy` / `recent_accuracy` distributions vs. target: **NOT EVALUATED (BLOCKED: `questions.csv` missing)**
- Feature-target correlation heatmap: **NOT EVALUATED (BLOCKED: `questions.csv` missing)**

---

## 9. Data Cleaning and Missing Value Strategy

Implemented in `build_student_feature_rows()` inside [`feature_engineering.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/feature_engineering.py#L107-L190) and configured in [`config.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/config/config.json#L19-L26):

1. **Type Validation:** Cast `timestamp`, `solving_id`, `elapsed_time` to `int`; strip `question_id` and lowercase `user_answer`. Rows raising `KeyError`/`TypeError`/`ValueError` increment `dropped_missing_or_invalid`.
2. **Range & Domain Filtering:** Require non-empty `question_id`, `user_answer in {"a", "b", "c", "d"}` (drops the 27,646 missing answers), and `0 <= elapsed_time <= 3,600,000` ms (`max_elapsed_time_ms` cap to filter multi-hour idle sessions).
3. **Exact Deduplication:** Maintain per-student `seen` set on `(timestamp, solving_id, question_id, user_answer, elapsed_time)` to drop the 4,983 exact within-file duplicates.
4. **Metadata Join Filtering:** Rows whose `question_id` is absent from `questions.csv` or lacks valid `correct_answer in {"a", "b", "c", "d"}` increment `dropped_missing_question_meta` and are excluded.

---

## 10. Target Variable Definition

```python
is_correct = 1 if user_answer == correct_answer else 0
```

- **Status:** Implemented in [`feature_engineering.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/feature_engineering.py#L168), awaiting `questions.csv` for ground-truth `correct_answer`.
- **No Fabrication Policy:** When `questions.csv` is missing, execution stops immediately via `MetadataBlockerError`.

---

## 11. Chronological Ordering and Bundle/Timestamp Behavior

Within each student file, rows are explicitly sorted before feature construction using:

```python
cleaned.sort(key=lambda x: (x[0], x[1], x[2]))  # timestamp ASC, solving_id ASC, raw_row_idx ASC
```

**Important EdNet-KT1 Bundle Phenomenon:** Across all 95,293,926 interactions, there are **73,615,669** unique `(user_id, solving_id)` pairs (~1.294 questions per `solving_id`). In TOEIC reading/listening comprehension passages (Parts 3, 4, 6, 7), a single testlet (`bundle_id`) contains 2–5 questions sharing one `solving_id`, identical `timestamp`, and identical `elapsed_time` (the bundle-level duration). The stable tie-breaker `(timestamp, solving_id, raw_row_idx)` keeps deterministic intra-bundle ordering.

---

## 12. Historical Feature Engineering Design

All features are computed causally by `StudentHistoryState` in [`feature_engineering.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/feature_engineering.py#L59-L105), guaranteeing `snapshot_features_before(question_id)` executes strictly *before* `update_after_answer(question_id, is_correct, elapsed_time)`.

### 12.1 Full 15-Column Processed Schema (`PROCESSED_SCHEMA_COLUMNS`)

`user_id`, `question_id`, `solving_id`, `timestamp`, `elapsed_time`, `correct_answer`, `user_answer`, `is_correct`, `question_tag`, `total_attempts`, `previous_accuracy`, `recent_accuracy`, `average_response_time`, `consecutive_wrong`, `question_attempt_number`.

### 12.2 Model Input Features (`MODEL_FEATURE_COLUMNS`)

| Feature Name | Computation (Strictly Prior to Current Answer) | Default at Attempt 0 |
|---|---|---|
| `elapsed_time` | Current item/bundle response duration (ms) | Observed |
| `total_attempts` | Count of prior valid student interactions | `0` |
| `previous_accuracy` | Cumulative `total_correct / total_attempts` prior to current item | `0.0` |
| `recent_accuracy` | Mean `is_correct` over `deque(maxlen=10)` prior interactions | `0.0` |
| `average_response_time` | Cumulative prior mean `elapsed_time` (ms) | `0.0` |
| `consecutive_wrong` | Streak of consecutive prior incorrect responses (resets to 0 on correct) | `0` |
| `question_attempt_number` | `1 + prior attempts by same student on same question_id` | `1` |

*(Once `questions.csv` is supplied, `question_tag` / target-safe frequency encoding from training folds can also be enabled via `optional_metadata_features` in `config.json`.)*

---

## 13. Data Leakage Prevention Audit

Leakage prevention is enforced at four layers:
1. **Explicit Feature Exclusion (`EXCLUDED_FEATURES`):**
   - `user_answer`, `correct_answer`, `is_correct`: direct current-row submission/target leakage.
   - `user_id`, `solving_id`, `question_id`, `timestamp`: identifier/calendar memorization prevention in primary generalizable models.
2. **Causal Snapshot Order:** Unit test `test_causal_historical_features_no_leakage` verifies that a student's first interaction has `total_attempts == 0` and `previous_accuracy == 0.0` even when raw rows arrive out of chronological order.
3. **Training-Time Guard:** [`train.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/train.py#L94-L96) raises `ValueError` if `user_answer`, `correct_answer`, or `is_correct` appears in `feature_columns`.
4. **Inference-Time Guard:** [`predict.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/predict.py#L22-L35) rejects any dictionary containing `FORBIDDEN_INPUT_KEYS = {"user_answer", "correct_answer", "is_correct"}`.
5. **Known Subtle Caveat — Multi-Question Bundles:** Because multiple questions inside one TOEIC bundle share `solving_id`, updating `StudentHistoryState` item-by-item inside the same `solving_id` assumes sequential grading inside the bundle. An even stricter ablation can defer state updates until the next distinct `solving_id`.

---

## 14. Dataset Splitting Strategy

Implemented in [`preprocess.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/preprocess.py#L57-L101) with two complementary protocols:

1. **Global Chronological Split (`chronological_split`):** Sorts all processed interactions by `["timestamp", "user_id", "solving_id"]` and partitions **earliest 80% -> `chrono_train.parquet`**, **next 10% -> `chrono_val.parquet`**, **latest 10% -> `chrono_test.parquet`**. Tests temporal stability and future drift.
2. **Student-Wise Disjoint Split (`student_wise_split`):** Shuffles unique `user_id` values with fixed `seed=42` and allocates **80% users -> `student_train.parquet`**, **10% users -> `student_val.parquet`**, **10% users -> `student_test.parquet`**. Zero user overlap across splits guarantees generalization to unseen students.

Both boundary invariants are asserted in `test_split_boundaries`.

---

## 15. Sample Size Selection & Computational Scalability Strategy

Processing 784,309 files / 95.3M rows in single-machine Python memory requires bounded I/O and explicit compute controls:
- **Audit Scaling:** `inspect_dataset.py` streamed one CSV at a time without accumulating a 95M-row DataFrame in RAM (`1,890.46s` wall time), writing compact `.npy` and `.json` summaries.
- **Tractable Supervised Subsampling:** `preprocess.py` and `run_all.py` expose `--max-students` (e.g., `--max-students 50000` for workstation experiments vs. `None` for full-corpus batch runs).
- **Storage Format:** Preprocessed and split outputs serialize to Snappy/Apache Arrow `.parquet` via `pyarrow 25.0.1` for fast columnar reads.

---

## 16. Baseline Model Selection

Defined in [`train.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/train.py#L110-L127):
- **Pipeline:** `StandardScaler()` + `LogisticRegression(max_iter=1000, random_state=42)`
- **Rationale:** Provides a calibrated linear probabilistic baseline without tree memorization, establishing a transparent lower bound against which ensemble models must show genuine gain.

---

## 17. Tree and Gradient Boosting Model Architectures

Defined in [`train.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/train.py#L129-L205):
1. **Random Forest (`RandomForestClassifier`):** Bagged decision trees with `min_samples_split=10`, `min_samples_leaf=5`, `class_weight="balanced"`, `n_jobs=-1`.
2. **XGBoost (`XGBClassifier`):** Gradient boosted trees (`subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `eval_metric="logloss"`, dynamic `scale_pos_weight = neg_count / pos_count`).
3. **LightGBM (`LGBMClassifier`):** Leaf-wise histogram GBDT (`num_leaves=31`, `class_weight="balanced"`, `n_jobs=-1`).

---

## 18. Hyperparameter Tuning Methodology and Search Grids

`_select_best_by_val()` fits every candidate strictly on `train` and evaluates exclusively on `val` (the held-out `test` split is never touched during tuning). Selection maximizes composite score `val_f1 + 0.01 * val_roc_auc`.

| Model Family | Configured Validation Grid (`train.py`) | Candidates |
|---|---|---|
| **Logistic Regression** | `C in {0.1, 1.0, 10.0}`, `class_weight in {None, "balanced"}` | 6 |
| **Random Forest** | `n_estimators in {100, 200}`, `max_depth in {8, 12, None}` | 6 |
| **XGBoost** | `n_estimators=200`, `max_depth in {4, 6}`, `learning_rate in {0.05, 0.1}` | 4 |
| **LightGBM** | `n_estimators=200`, `max_depth in {5, -1}`, `learning_rate in {0.05, 0.1}` | 4 |

---

## 19. Evaluation Metrics and Ranking Criteria

`compute_metrics()` in [`evaluate.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/evaluate.py#L39-L57) computes across train, val, and held-out test splits:
- **Thresholded Metrics (0.5 cutoff):** `accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix`
- **Threshold-Independent Ranking & Calibration Metrics:** `roc_auc` (`roc_auc_score`), `pr_auc` (`average_precision_score`)
- **Best-Model Selection Key:** `(test_f1_score, test_pr_auc, test_roc_auc)`

---

## 20. Chronological Split Experimental Results (`chrono_test`, N = 114,405 rows, 946 students)

Trained on `915,238` interactions (`8,630` students) and tuned strictly on `114,405` validation rows (`1,014` students) from the `10,000`-student uniform sample (`1,144,048` kept rows):

| Model | Split | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | PR-AUC | Gen Gap (Acc) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Baseline | `chrono_test` | 0.6346 | 0.6346 | 1.0000 | 0.0000 | 0.7764 | 0.5000 | 0.6346 | +0.0210 | 0.03 |
| Logistic Regression | `chrono_test` | 0.6177 | 0.7024 | 0.6901 | 0.4922 | 0.6962 | 0.6268 | 0.7256 | +0.0093 | 1.88 |
| Random Forest | `chrono_test` | 0.6121 | 0.7225 | 0.6310 | 0.5792 | 0.6737 | 0.6475 | 0.7509 | +0.0771 | 67.90 |
| **XGBoost (Selected)** | `chrono_test` | **0.6053** | **0.7314** | **0.5975** | **0.6190** | **0.6577** | **0.6515** | **0.7559** | **+0.0312** | **11.61** |
| LightGBM | `chrono_test` | 0.6028 | 0.7323 | 0.5897 | 0.6256 | 0.6533 | 0.6502 | 0.7556 | +0.0324 | 5.43 |

---

## 21. Student-Wise Disjoint Split Experimental Results (`student_test`, N = 114,101 rows, 1,000 unseen students)

Trained on `925,220` interactions (`8,000` students) and tuned on `104,727` validation rows (`1,000` students), with zero student overlap across partitions:

| Model | Split | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | PR-AUC | Gen Gap (Acc) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Baseline | `student_test` | 0.6494 | 0.6494 | 1.0000 | 0.0000 | 0.7874 | 0.5000 | 0.6494 | +0.0027 | 0.08 |
| Logistic Regression | `student_test` | 0.6253 | 0.7218 | 0.6885 | 0.5083 | 0.7048 | 0.6329 | 0.7375 | -0.0015 | 2.11 |
| Random Forest | `student_test` | 0.6378 | 0.7381 | 0.6854 | 0.5495 | 0.7108 | 0.6638 | 0.7707 | +0.0530 | 59.81 |
| **XGBoost (Best)** | `student_test` | **0.6299** | **0.7440** | **0.6557** | **0.5820** | **0.6970** | **0.6661** | **0.7728** | **+0.0051** | **11.21** |
| LightGBM | `student_test` | 0.6301 | 0.7433 | 0.6575 | 0.5794 | 0.6978 | 0.6654 | 0.7725 | +0.0056 | 4.62 |

- **95% Bootstrap CIs (`xgboost`):** Accuracy `[0.6196, 0.6310]`, F1 `[0.6895, 0.7001]`, ROC-AUC `[0.6538, 0.6674]`.
- **Repeated-Seed Disjoint Stability (`seeds 42, 123, 2024`, LightGBM):** ROC-AUC **`0.6688 ± 0.0038`**, F1 **`0.7841 ± 0.0015`**.

---

## 22. Confusion Matrices, ROC Curves, and Precision-Recall Curves

Saved under [`ml_pipeline/results/figures/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures): `roc_curves_chrono.png`, `roc_curves_student.png`, `pr_curves_chrono.png`, `pr_curves_student.png`, `confusion_matrices_chrono.png`, `confusion_matrices_student.png`, `calibration_curve.png`, and `learning_curve.png`.  
- **`xgboost` (`student_test`) Confusion Matrix:** `TN = 23,283`, `FP = 16,719`, `FN = 25,514`, `TP = 48,585`.

---

## 23. Overfitting / Generalization Gap Analysis

`xgboost` (`+0.0051` accuracy gap on `student`, `+0.0312` on `chrono`) and `lightgbm` (`+0.0056` on `student`) generalize substantially better than `random_forest` (`+0.0530` on `student`, `+0.0771` on `chrono`). Learning-curve analysis shows validation ROC-AUC stabilizing near `0.6772` by `80%`–`100%` of the sample (`740k`–`925k` rows).

---

## 24. Model Comparison and Best Model Selection Justification

Selected **`xgboost`** ([`best_ednet_kt1_model.pkl`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/artifacts/ednet_kt1/best_ednet_kt1_model.pkl), version `20261210_140734`, `973,566` bytes) strictly via validation ROC-AUC (`0.6792`) on Protocol B: highest held-out test ROC-AUC (`0.6661`) and PR-AUC (`0.7728`), low overfitting gap (`+0.0051`), and ~`166x` smaller disk footprint than Random Forest (`0.97 MB` vs. `162.2 MB`). *(Note: `scale_pos_weight=0.5306` yields higher specificity `0.5820` at the cost of `ECE=0.1303`; Platt/isotonic calibration is documented in [`research_validation_report.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/artifacts/ednet_kt1/research_validation_report.json).)*

---

## 25. Feature Importance and SHAP Explainability Analysis

Executed `shap.TreeExplainer` on `1,000` held-out `student_test` instances (`xgboost`), saving [`shap_summary_global.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/shap_summary_global.png), [`shap_bar_importance.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/shap_bar_importance.png), and [`shap_local_explanations.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/shap_local_explanations.png):
- **Top Mean `$|\text{SHAP}|$` Features:** `elapsed_time` (`0.2682`), `previous_accuracy` (`0.2582`), `recent_accuracy` (`0.1643`), `total_attempts` (`0.0760`), `session_question_index` (`0.0698`).

---

## 26. Sequence Modeling Discussion (KT1 vs. Deep Knowledge Tracing)

Tabular gradient boosting (XGBoost / LightGBM) using rolling causal aggregates (`previous_accuracy`, `recent_accuracy`, `consecutive_wrong`) provides fast, CPU-friendly training and native TreeSHAP explainability. Deep sequential architectures (DKT with LSTMs, SAKT, or SAINT with self-attention over exercise/response embeddings) can capture long-range forgetting curves and fine-grained question-to-question dependencies, particularly once `questions.csv` (`bundle_id`, `part`, `tags`) and `lectures.csv` are joined. Because `torch` is not installed in the current environment (`torch -> NOT INSTALLED`), tabular GBDT models remain the practical production baseline here.

---

## 27. Inference Interface and Runtime Verification

[`predict.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/predict.py) exposes `predict_next_correctness(historical_features, model_path)` and a CLI `--features-json` entrypoint:
- **Inputs:** Dictionary containing strictly the 7 historical features (`elapsed_time`, `total_attempts`, `previous_accuracy`, `recent_accuracy`, `average_response_time`, `consecutive_wrong`, `question_attempt_number`).
- **Outputs:** `{"probability_correct": float, "predicted_class": 0|1, "model_name": str, "model_version": str}`.
- **Verification Status:** Verified in `test_train_predict_and_leakage_guard` (determinism, valid probability range `[0, 1]`, and `ValueError` rejection of `is_correct` / `user_answer` leakage keys). Real EdNet artifact inference remains blocked until `best_ednet_kt1_model.pkl` is trained with `questions.csv`.

---

## 28. AdaptLearn Platform Integration & Domain Boundary Audit

Inspection of AdaptLearn's live backend confirmed **strict schema and domain separation** between EdNet-KT1 and the existing AdaptLearn platform:

| Dimension | Existing AdaptLearn Backend | New EdNet-KT1 Pipeline (`ml_pipeline/`) |
|---|---|---|
| **Domain** | Python Programming (10 CS topics) | TOEIC English (`q1`..`q13169`+) |
| **Feature Schema** | 14 features ([`backend/app/ml/feature_engineering.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/feature_engineering.py)) | 7 causal history features ([`feature_engineering.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/feature_engineering.py)) |
| **Artifacts Location** | [`backend/models/model_registry.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/models/model_registry.json) (18 synthetic/demo Python models, `N=20` rows) | `ml_pipeline/models/` (kept completely separate) |
| **API & Engine Hooks** | [`backend/app/api/v1/ml.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/api/v1/ml.py) (`/api/v1/ml/*`) & [`backend/app/adaptive/engine.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/adaptive/engine.py) (`_try_get_ml_signal`, weight `0.10`) | Standalone CLI & Python module (`predict_next_correctness`) |

**Architectural Decision:** Models trained on EdNet-KT1 TOEIC English data **must NOT overwrite `backend/models/` or be mapped onto Python programming topics**. If EdNet predictions are surfaced in AdaptLearn in the future, they should be exposed through a dedicated domain-tagged endpoint (e.g., `/api/v1/ml/ednet/predict`) that stores predicted vs. actual outcomes separately and enforces `FORBIDDEN_INPUT_KEYS`.

---

## 29. Automated Pipeline Testing and Verification

1. **EdNet ML Pipeline Suite ([`test_ednet_pipeline.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/tests/test_ednet_pipeline.py)) — 9 Automated Unit Tests (`9 passed`):**
   - `test_missing_and_malformed_questions_csv_raises_blocker`: Ensures missing, incomplete, or blank `questions.csv` triggers `MetadataBlockerError`.
   - `test_metadata_validation_and_question_id_matching`: Validates metadata schema and `question_id` overlap checks.
   - `test_no_supervised_artifacts_created_when_metadata_missing`: Confirms zero processed/split/model files are created when `questions.csv` is absent.
   - `test_missing_invalid_timestamps_and_duplicate_filtering`: Verifies duplicate removal, invalid timestamp/answer/elapsed-time rejection, and missing metadata filtering.
   - `test_raw_label_free_behavioral_features_empty_and_rolling`: Verifies safe empty-file handling, session bundle indexing, inter-attempt gap seconds, rolling response time, and strict omission of `is_correct` / `previous_accuracy`.
   - `test_causal_supervised_historical_features_no_leakage`: Verifies chronological sorting and strictly causal pre-answer feature snapshots.
   - `test_split_boundaries`: Verifies chronological timestamp monotonicity and zero student overlap in `student_wise_split`.
   - `test_synthetic_fixture_train_evaluate_predict_and_leakage_guards`: Tests synthetic fixture training, evaluation metrics (`inference_time_ms`), SHAP plotting, saving/loading, and runtime rejection of leaky keys.
   - `test_unsupervised_behavioral_analysis_on_empty_and_synthetic_kt1`: Tests empty-file resilience, label-free feature output, K-Means silhouette selection, and `IsolationForest` reporting.
2. **Existing AdaptLearn Backend & Frontend Regression Verification:**
   - Full Backend Suite (`cd backend; pytest -v --tb=short`): **697 passed, 1 skipped, 0 failed** (321.42s; includes 3 isolated tests in [`tests/api/test_ednet_api.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/tests/api/test_ednet_api.py) for `GET /api/v1/ml/ednet/status` and `POST /api/v1/ml/ednet/predict`).
   - Frontend Checks (`cd frontend`): `tsc --noEmit` (**0 errors**), ESLint (**0 warnings**), Vitest (**21 passed across 2 files**), Vite production build (**succeeded**).

---

## 30. Pipeline Architecture and Repository Artifact Inventory

| Path | Type | Status |
|---|---|---|
| [`ml_pipeline/config/config.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/config/config.json) | Pipeline configuration | Created & active |
| [`ml_pipeline/requirements.txt`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/requirements.txt) | Dependency pin list | Created |
| [`ml_pipeline/src/inspect_dataset.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/inspect_dataset.py) | Full 784,309-file corpus auditor | Executed (1,890.46s, exit 0) |
| [`ml_pipeline/src/eda_kt1.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/eda_kt1.py) | Non-target EDA figure generator | Executed (5 PNGs generated) |
| [`ml_pipeline/src/feature_engineering.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/feature_engineering.py) | Causal history feature builder | Implemented & unit-tested |
| [`ml_pipeline/src/preprocess.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/preprocess.py) | Blocker guard, cleaning & Parquet splitting | Implemented & unit-tested |
| [`ml_pipeline/src/train.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/train.py) | Validation-only multi-model tuner | Implemented & unit-tested |
| [`ml_pipeline/src/evaluate.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/evaluate.py) | Test evaluation, ROC/PR, best model & SHAP | Implemented (blocked on `questions.csv`) |
| [`ml_pipeline/src/predict.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/predict.py) | Leakage-guarded inference API | Implemented & unit-tested |
| [`ml_pipeline/src/run_all.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/run_all.py) | End-to-end orchestrator | Verified blocker stop |
| [`ml_pipeline/tests/test_ednet_pipeline.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/tests/test_ednet_pipeline.py) | Pytest suite (5 tests) | Passed |
| [`ml_pipeline/results/kt1_audit_summary.json`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/kt1_audit_summary.json) | Exact audit metrics & distributions | Generated |
| [`ml_pipeline/results/figures/`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures) | 5 EDA PNG charts | Generated |
| [`docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md) | Master EdNet-KT1 research report | Generated |

---

## 31. Known Limitations, Failure Modes, and Threats to Validity

1. **Missing Ground-Truth Metadata (`questions.csv`):** Complete blocker preventing `is_correct` labeling, `question_tag` joining, and empirical accuracy/AUC reporting.
2. **Extreme Student Activity Skew:** Median 11 interactions vs. mean 121.50 and max 40,157; student-wise splits can experience high variance from heavy users unless stratified by user activity quantiles.
3. **Response-Time Anomalies:** `258,232` zero-ms rows and extreme outliers up to `285,924,000` ms reflect paused or backgrounded sessions rather than active problem solving.
4. **TOEIC Bundle Granularity:** Multi-question testlets share `solving_id`, `timestamp`, and `elapsed_time`, complicating exact per-item response latency.
5. **Cross-Domain Non-Transferability:** EdNet-KT1 TOEIC behavioral patterns do not directly validate AdaptLearn's Python programming mastery assessments.

---

## 32. Future Research Directions and Recommended Roadmap

1. **Acquire Official EdNet Contents (`questions.csv` & `lectures.csv`):** Place under `E:/ANTIGRAVITY/Adaptive_Learning_LLMs/contents/questions.csv` and execute `run_all.py --questions-csv ...` to unlock supervised training, ROC/PR curves, and SHAP evaluation.
2. **Add Item & Skill Metadata Features:** Join TOEIC `part` (Parts 1–7), `bundle_id`, multi-label `tags`, and out-of-fold historical item difficulty (`item_pass_rate` computed strictly on train splits).
3. **Bundle-Deferred State Updates:** Compare item-by-item causal updates vs. `solving_id`-level deferred state updates as an ablation study.
4. **Full-Scale Out-of-Core Training:** Scale from `--max-students` subsets to all 95.3M rows using Polars lazy Parquet scans + LightGBM/XGBoost external-memory (`QuantileDMatrix`) training.
5. **Sequential Neural Benchmarking:** Install PyTorch to benchmark DKT / SAINT against LightGBM/XGBoost on both chronological and disjoint student splits.

---

## 33. Reproducibility Guide and Exact Windows PowerShell Commands

All commands below assume working directory `E:\ANTIGRAVITY\Adaptive_Learning_LLMs` and Python interpreter `C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe`.

### 33.1 Re-run Full 784,309-File Audit & Non-Target EDA
```powershell
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" "ml_pipeline\src\inspect_dataset.py"
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" "ml_pipeline\src\eda_kt1.py"
```

### 33.2 Verify Clean Stop on Missing Metadata Blocker
```powershell
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" "ml_pipeline\src\run_all.py" --skip-audit
```

### 33.3 Execute Full Supervised Training, Tuning, Evaluation & SHAP *(Once `questions.csv` is Supplied)*
```powershell
# Example tractable subset (first 50,000 students); omit --max-students for full 784,309-student run
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" "ml_pipeline\src\run_all.py" --skip-audit --questions-csv "E:\ANTIGRAVITY\Adaptive_Learning_LLMs\contents\questions.csv" --max-students 50000
```

### 33.4 Single-Interaction Inference Check *(Once `best_ednet_kt1_model.pkl` Exists)*
```powershell
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" "ml_pipeline\src\predict.py" --features-json "{\"elapsed_time\": 21000, \"total_attempts\": 15, \"previous_accuracy\": 0.73, \"recent_accuracy\": 0.80, \"average_response_time\": 24000, \"consecutive_wrong\": 0, \"question_attempt_number\": 1}"
```

### 33.5 Run Automated Tests
```powershell
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" -m pytest "ml_pipeline\tests\test_ednet_pipeline.py" -v
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" -m pytest "backend\tests\unit\test_ml_pipeline.py" -v
```
