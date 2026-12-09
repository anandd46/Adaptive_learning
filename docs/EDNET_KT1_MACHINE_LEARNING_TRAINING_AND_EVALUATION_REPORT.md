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

## 5. EdNet Contents Metadata Audit (Blocker Verification)

A recursive search across `E:/ANTIGRAVITY/Adaptive_Learning_LLMs` for `questions.csv`, question metadata, answer keys, `tags`, or references to sample item IDs (e.g., `q5012`) returned **zero matches**:

- `contents_metadata_found`: `[]`
- `contents_metadata_missing_blocker`: `true`
- `unique_question_tags`: `"NOT AVAILABLE (questions.csv missing)"`

Both [`preprocess.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/preprocess.py#L24-L39) (`load_questions_metadata` raising `MetadataBlockerError`) and [`run_all.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/run_all.py#L49-L60) enforce this hard guard. Executing `run_all.py --skip-audit` without `--questions-csv` terminates cleanly before supervised training with:

```text
BLOCKER: EdNet Contents metadata (questions.csv) not found. Cannot derive `correct_answer`, `is_correct`, or `question_tag` without official question metadata. Do NOT fabricate correct answers.
Phase 1, Phase 2, and non-target Phase 4 EDA completed. Stopping before supervised training.
```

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

### 8.1 Completed Non-Target Visualizations

| Figure | Path | Key Empirical Finding |
|---|---|---|
| **Student Interaction Distribution** | [`student_interaction_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/student_interaction_distribution.png) | Extreme heavy right-skew: median is only 11 interactions, 75% have $\le 39$, while top 1% reach 2,197–40,157 interactions. |
| **Question Attempt Distribution** | [`question_attempt_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/question_attempt_distribution.png) | Popular diagnostic/bundle questions (`q176`, `q8074`, `q8098`) exceed 239k attempts, whereas rare items appear once. |
| **Response Time Distribution** | [`response_time_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/response_time_distribution.png) | Median elapsed time is 21,000 ms (21s) with IQR 16s–30s; extreme idle tail reaches `285,924,000` ms requiring outlier clipping. |
| **User Answer Distribution** | [`user_answer_distribution.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/user_answer_distribution.png) | Options `b` (27.04M), `a` (25.95M), and `c` (24.96M) dominate over `d` (17.31M), reflecting TOEIC part structures where Part 2 has only 3 choices (`a`/`b`/`c`). |
| **Missing Value Analysis** | [`missing_value_analysis.png`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/results/figures/missing_value_analysis.png) | Only `user_answer` contains missing values (`27,646` rows = 0.029%); all other raw columns have zero nulls. |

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

## 20. Chronological Split Experimental Results

> [!IMPORTANT]
> Supervised training and test evaluation on `chrono_train` / `chrono_val` / `chrono_test` are **BLOCKED** because `questions.csv` is missing. No fabricated numbers are reported.

| Model | Split | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time (s) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | `chrono_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |
| Random Forest | `chrono_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |
| XGBoost | `chrono_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |
| LightGBM | `chrono_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |

---

## 21. Student-Wise Disjoint Split Experimental Results

> [!IMPORTANT]
> Supervised training and test evaluation on unseen-student splits (`student_train` / `student_val` / `student_test`) are **BLOCKED** pending `questions.csv`.

| Model | Split | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time (s) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | `student_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |
| Random Forest | `student_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |
| XGBoost | `student_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |
| LightGBM | `student_test` | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED (BLOCKED) | NOT EVALUATED |

---

## 22. Confusion Matrices, ROC Curves, and Precision-Recall Curves

[`evaluate.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/evaluate.py#L109-L135) automatically generates `roc_curves.png` and `pr_curves.png` alongside per-model `confusion_matrix` arrays inside `evaluation_summary_{split_tag}.json`.  
- **Current Status:** **NOT EVALUATED (BLOCKED: `questions.csv` missing)**.

---

## 23. Overfitting / Generalization Gap Analysis

`evaluate.py` tracks `overfitting_gap_acc = round(train_accuracy - test_accuracy, 4)` for every model, alongside `val` vs. `test` delta comparison.  
- **Current Status:** **NOT EVALUATED (BLOCKED: `questions.csv` missing)**.

---

## 24. Model Comparison and Best Model Selection Justification

[`evaluate.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/evaluate.py#L137-L166) ranks evaluated classifiers by `(test_f1_score, test_pr_auc, test_roc_auc)` and exports the winner (with full hyperparameter & metric metadata) to `ml_pipeline/models/best_ednet_kt1_model.pkl` without overwriting any existing AdaptLearn backend model files.  
- **Current Status:** `best_ednet_kt1_model.pkl` **NOT GENERATED (BLOCKED: `questions.csv` missing)**.

---

## 25. Feature Importance and SHAP Explainability Analysis

[`evaluate.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/src/evaluate.py#L168-L195) implements automatic SHAP explanation generation on up to 500 test rows:
- Uses `shap.LinearExplainer` when the selected model is a `StandardScaler + LogisticRegression` `Pipeline`.
- Uses `shap.TreeExplainer` for Random Forest, XGBoost, and LightGBM, handling binary-class list or 3D ndarray outputs cleanly and exporting `shap_summary.png` + sorted mean `$|\text{SHAP}|$` rankings.
- **Current Status:** **NOT EVALUATED (BLOCKED: `questions.csv` missing)**.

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

1. **EdNet ML Pipeline Suite ([`test_ednet_pipeline.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/tests/test_ednet_pipeline.py)) — 5 Automated Unit Tests:**
   - `test_missing_questions_csv_raises_blocker`: Ensures missing `questions.csv` triggers `MetadataBlockerError` instead of fabricating answers.
   - `test_missing_and_invalid_rows_filtered`: Verifies duplicate removal, invalid answer rejection, negative elapsed-time rejection, and missing metadata filtering.
   - `test_causal_historical_features_no_leakage`: Verifies chronological sorting and strictly causal pre-answer feature snapshots.
   - `test_split_boundaries`: Verifies chronological timestamp monotonicity and zero student overlap in `student_wise_split`.
   - `test_train_predict_and_leakage_guard`: Tests training/saving/loading, deterministic predictions, and runtime rejection of leaky keys.
2. **Existing AdaptLearn Backend Suite ([`backend/tests/unit/test_ml_pipeline.py`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/tests/unit/test_ml_pipeline.py)):** Re-verified alongside EdNet tests to confirm zero regressions to AdaptLearn's native ML service.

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
