# ML Dataset, Training, Testing, and Evaluation Report — AdaptLearn

**Project Title:** Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models  
**Developer:** Anand D  
**Report Generated:** 2026-12-02  
**Verification Scope:** Complete repository inspection (`backend/`, `data/`, `notebooks/`, `research/`, `scripts/`, `frontend/`, `docs/`) and non-destructive execution against PostgreSQL 18.3 (`adaptive_learning`) and saved `joblib` model artifacts (`backend/models/`).

> [!IMPORTANT]
> **Research Integrity Notice:** No real-world institutional student pilot data exists in this project (`research_studies = 0`, `research_participants = 0`, `research_consents = 0`). All ML datasets, trained model artifacts, and evaluation metrics documented in this report are derived from **SYNTHETIC / DEMO** data and must **NOT** be cited as validated educational or clinical research conclusions.

---

## 1. Project Overview

**AdaptLearn** is an explainable AI-powered adaptive learning platform built with:

- **Backend:** Python 3.12.10, FastAPI, Pydantic v2, SQLAlchemy 2.0, PostgreSQL 18.3 (`adaptive_learning`)
- **Machine Learning Stack (verified runtime versions):** `scikit-learn==1.5.1`, `xgboost==3.4.0`, `shap==0.52.0`, `joblib==1.5.3`, `pandas==3.0.5`, `numpy==2.2.6`
- **Adaptive & Knowledge Layers:** Weighted linear adaptive scoring engine (`backend/app/adaptive/`), NetworkX prerequisite knowledge graph (`backend/app/knowledge_graph/`), ChromaDB + Google Gemini RAG & Socratic AI Tutor (`backend/app/rag/`, `backend/app/llm/`)
- **Explainability Layer:** `SHAPExplainer` (`shap`), `RuleExplainer` (deterministic formula decomposition and `FEATURE_EVIDENCE` heuristic fallback) (`backend/app/explainability/`)
- **Frontend:** React 18, TypeScript, Vite 5.4.21, Tailwind CSS (`frontend/`)

Within the platform, supervised machine learning addresses two tabular classification tasks defined in [backend/app/ml/dataset.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/dataset.py):

1. **Task A — `mastery_classification`:** Multi-class classification of a student's current topic mastery level (`0` to `4`: `not_started`, `beginner`, `intermediate`, `advanced`, `mastered`).
2. **Task B — `learning_risk`:** Binary classification identifying whether a student is currently at risk on a topic (`is_at_risk = 1` if `mastery_score < 0.35` and `attempts >= 2`, else `0`).

---

## 2. Dataset Overview

A full repository audit identified **four distinct data contexts** across the workspace. They are strictly separated below so synthetic demonstration files, pipeline validation arrays, and database training rows are never conflated.

| Dataset Context | Location | Origin / Type | Records (Rows) | Columns / Features | Actually Used to Train Deployed Models? | Primary Role |
|---|---|---|---:|---:|---|---|
| **D1. PostgreSQL Application Mastery Dataset** | PostgreSQL `adaptive_learning` (`student_topic_mastery`, `learner_profiles`, `knowledge_gaps`) | Seeded synthetic demo accounts (`scripts/seed_demo_data.py`, `scripts/seed_demo_full.py`) | **20** `(student, topic)` rows (2 students × 10 topics each) | **14** canonical features + 1 target (`v3`); 12–15 in `v1`/`v2` | **YES** (Trained all 18 artifacts in `backend/models/`) | Training, validation, testing, and live inference |
| **D2. File-Based Synthetic Learner Dataset (`DEMO-v2.0`)** | `data/synthetic/*.json` (`dataset.json`, `students.json`, `mastery_records.json`, `quiz_attempts.json`, `events.json`, `feature_records.json`) | Synthetic generator (`data/synthetic/generator.py` / `scripts/generate_synthetic_data.py`, seed=42) | **30** students, **300** mastery/feature rows, **1,079** quiz attempts, **5,058** events | **15** columns in `feature_records.json` | **NO** (Never loaded into PostgreSQL or `backend/app/ml/`) | Phase 2 EDA (`notebooks/phase2_learning_analytics_eda.py`) |
| **D3. In-Memory Gaussian Benchmark (`prediction_eval_001`)** | `research/experiments/prediction_eval.py` → `research/results/prediction/results_1791296526.json` | Synthetic standard normal $N(0,1)$ vectors + linear logit threshold | **2,000** rows | **10** numeric features + 1 binary target | **NO** (Ephemeral experiment only; no saved artifact) | Pipeline verification in `research/` framework |
| **D4. Original Public / Institutional Pilot Datasets** | `research/export_dataset.py` (exporter only; `research_participants = 0`) | `NOT FOUND` (no CSV/Parquet public datasets or real student records exist in workspace) | **0** | N/A | **NO** | Planned future Phase 13–14 IRB pilot collection |

> [!NOTE]
> Three SQLite files also exist in the repository from local test runs: `adaptive_learning.db` (43 tables, **0** rows in all checked tables), `test.db` (**0** tables), and `backend/test.db` (**0** tables). No ML training data is stored in SQLite.

---

## 3. Dataset Sources and Descriptions

### 3.1 Dataset D1 — PostgreSQL Application Mastery Dataset (ML Training Dataset)

- **Dataset Name:** `StudentTopicMastery` Feature Extraction Dataset (`DATASET_VERSION = "1.0"`)
- **Original Source / Download URL:** Not a public dataset; generated locally in PostgreSQL 18.3 (`adaptive_learning`) by two demo seeding scripts:
  - [scripts/seed_demo_data.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/scripts/seed_demo_data.py) → seeded `student@example.com` (Alex Turner, `student_id = ebda2318-...`, 10 topics, `last_assessed_at = NULL`, `confidence = 0.18–0.79`)
  - [scripts/seed_demo_full.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/scripts/seed_demo_full.py) → seeded `student@demo.com` (Alex Turner, `student_id = 24e056c7-...`, 10 topics, `last_assessed_at` from `2026-10-11` to `2026-10-17`, default `confidence = 0.0`)
- **Dataset Purpose:** Provides relational student mastery, learner profile, and knowledge gap rows for `build_dataset()` in [backend/app/ml/dataset.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/dataset.py) to train and evaluate Task A (`mastery_classification`) and Task B (`learning_risk`) models.
- **Nature of Data:** Synthetic / manually seeded demonstration records (`SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS`).
- **Intended Usage:** Model training, validation, testing, live demo API inference, and adaptive recommendation scoring.
- **PostgreSQL Table Inventory (Verified Read-Only on 2026-12-02):**
  - `users`: 4 | `students`: 2 | `teachers`: 2 | `courses`: 2 | `topics`: 20
  - `student_topic_mastery`: **20** | `learner_profiles`: 2 | `knowledge_gaps`: 5
  - `quiz_attempts`: **0** | `student_answers`: **0** | `student_events`: **0**
  - `recommendations`: 237 | `study_plans`: 4 | `study_plan_items`: 23 | `model_predictions`: **0**
  - `knowledge_graph_nodes`: 10 | `knowledge_graph_edges`: 17 | `rag_documents`: 0
  - `research_studies`: **0** | `research_participants`: **0** | `research_consents`: **0**
- **Dataset Limitations:**
  1. Extremely small sample size ($N = 20$ rows across only 2 distinct students).
  2. **Zero granular attempt/event rows (`quiz_attempts = 0`, `student_answers = 0`):** Because `extract_features_for_student_topic()` computes 7 behavioral features from `QuizAttempt` and `StudentAnswer` instead of reading `StudentTopicMastery.attempts`/`recent_accuracy`/`average_accuracy`, those **7 of 14 features are identically `0.0` across all 20 rows**.
  3. **Constant profile features:** Both students share `engagement_score = 0.78` and `current_streak_days = 5.0` (zero variance).
  4. **Inconsistent label rules between seed scripts:** `seed_demo_data.py` assigns `intermediate` at `mastery_score >= 0.50`, whereas `seed_demo_full.py` assigns `beginner` for `0.35 <= mastery_score < 0.65` and `"novice"` for `< 0.35`. Since `"novice"` is absent from `_MASTERY_LEVEL_MAP` in `dataset.py`, it maps to `0` (`not_started`) despite `attempts > 0`.

### 3.2 Dataset D2 — File-Based Synthetic Learner Dataset (`data/synthetic/`, `DEMO-v2.0`)

- **Dataset Name:** AdaptLearn Synthetic Python Programming Interaction Dataset (`DEMO-v2.0`)
- **Original Source / Download URL:** Locally generated via [data/synthetic/generator.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/data/synthetic/generator.py) / [scripts/generate_synthetic_data.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/scripts/generate_synthetic_data.py) (`seed = 42`, generated `2026-09-21T16:58:00.799178+00:00`). No external URL.
- **Dataset Purpose:** Simulates 5 learner archetypes (`fast_learner`, `steady_learner`, `struggling_learner`, `inconsistent_learner`, `at_risk_learner`) across 10 Python programming topics to validate Phase 2 exploratory data analysis ([notebooks/phase2_learning_analytics_eda.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/notebooks/phase2_learning_analytics_eda.py)).
- **Files in `data/synthetic/`:**
  - `students.json`: 30 rows, 10 columns
  - `mastery_records.json`: 300 rows, 5 columns
  - `quiz_attempts.json`: 1,079 rows, 12 columns
  - `events.json`: 5,058 rows, 6 columns
  - `feature_records.json`: 300 rows, 15 columns
  - `dataset.json`: Combined archive (3,566,736 bytes)
  - `metadata.json`: Provenance manifest (303 bytes)
- **Nature of Data:** Synthetic (`SYNTHETIC — NOT FOR RESEARCH CONCLUSIONS`).
- **Limitations:** Quiz accuracy and hint usage are mathematically simulated directly from `mastery_score` (introducing built-in correlation); **not connected to ML training scripts or PostgreSQL**; `skip_rate` is omitted/0; 30 students is demo-scale.

### 3.3 Dataset D3 — In-Memory Gaussian Pipeline Validation Dataset (`prediction_eval_001`)

- **Dataset Name:** Synthetic Pipeline Validation Gaussian Dataset (`research/experiments/prediction_eval.py`)
- **Original Source / Download URL:** Generated dynamically in memory using `np.random.RandomState(42)` (`n_samples=2000`, `n_features=10`, $X \sim \mathcal{N}(0, 1)$, binary target $y = \mathbb{I}(1.5 X_0 - 1.0 X_1 + 0.5\epsilon > 0)$).
- **Dataset Purpose:** Verifies that `research/run_experiment.py` and `research/metrics/prediction.py` execute end-to-end.
- **Nature of Data:** Purely synthetic Gaussian test data — carries zero educational domain semantics and is **not used by any application model**.

### 3.4 Dataset D4 — Public & Real Student Data Status

- **Public Datasets (Kaggle, ASSISTments, EdNet, OULAD, Junyi, UCI):** `NOT FOUND` in repository. Although `docs/architecture.md` and `docs/implementation-plan.md` mention public dataset exploration as a design option, no public dataset files or download scripts exist.
- **Real Student Application Activity Data:** `NOT FOUND` (`0` consented research participants, `0` real quiz attempts).

---

## 4. Dataset Statistics

All statistics below were programmatically verified on **2026-12-02** directly from PostgreSQL and `data/synthetic/*.json`.

### 4.1 Dataset D1 Statistics (Used for All Saved ML Models)

| Metric | Task A (`mastery_classification`) | Task B (`learning_risk`) |
|---|---:|---:|
| **Total Rows ($N$)** | **20** | **20** |
| **Total Feature Columns (v3 Canonical)** | **14** | **14** |
| **Numerical Features** | 13 continuous/count + 1 binary flag (`has_active_gap`) | 13 continuous/count + 1 binary flag (`has_active_gap`) |
| **Categorical Features (Post-extraction)** | **0** (all features coerced to `float64`) | **0** (all features coerced to `float64`) |
| **Missing Values (Raw Extracted Matrix)** | **0** (note: `last_assessed_at` is `NULL` on 10 DB rows, affecting sort order) | **0** |
| **Duplicate Feature Rows** | **0** | **0** |
| **Training Samples (70%)** | **14** (indices `0–13`) | **14** (indices `0–13`) |
| **Validation Samples (10%)** | **1** (index `14`) | **1** (index `14`) |
| **Testing Samples (20%)** | **5** (indices `15–19`) | **5** (indices `15–19`) |

#### Target Variable & Split Class Distribution (Dataset D1)

| Task | Class Label | Total ($N=20$) | Train ($N=14$) | Val ($N=1$) | Test ($N=5$) | Imbalance / Notes |
|---|---|---:|---:|---:|---:|---|
| **Task A (`mastery_classification`)** | `0` (`not_started` / mapped `novice`) | 2 (10.0%) | 2 | 0 | 0 | Absent in val/test |
| | `1` (`beginner`) | 7 (35.0%) | 4 | 0 | 3 | Majority in test (60%) |
| | `2` (`intermediate`) | 9 (45.0%) | 7 | 1 | 1 | Majority overall (45%) |
| | `3` (`advanced`) | 2 (10.0%) | 1 | 0 | 1 | Minority; only 1 in train |
| | `4` (`mastered`) | **0** (0.0%) | 0 | 0 | 0 | Completely absent from dataset |
| **Task B (`learning_risk`)** | `0` (not at risk) | 16 (80.0%) | 10 (71.4%) | 1 (100%) | 5 (100%) | 4:1 overall imbalance |
| | `1` (at risk) | 4 (20.0%) | 4 (28.6%) | **0 (0%)** | **0 (0%)** | **Zero positive cases in val & test** |

#### Descriptive Statistics of Non-Zero Features in Dataset D1 ($N = 20$)

*(The 7 quiz-attempt-derived features—`recent_accuracy`, `average_accuracy`, `accuracy_trend`, `avg_time_per_question_seconds`, `retry_rate`, `hint_usage_rate`, and `attempt_count`—all have `mean = 0.0`, `std = 0.0`, `min = 0.0`, `max = 0.0` due to `quiz_attempts = 0`.)*

| Feature | Mean | Std Dev | Min | 25% | Median (50%) | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mastery_score` | 0.5440 | 0.2159 | 0.2000 | 0.3500 | 0.5750 | 0.7000 | 0.8800 |
| `mastery_confidence` | 0.2455 | 0.2863 | 0.0000 | 0.0000 | 0.0900 | 0.5100 | 0.7900 |
| `engagement_score` | 0.7800 | 0.0000 | 0.7800 | 0.7800 | 0.7800 | 0.7800 | 0.7800 |
| `overall_mastery` | 0.6500 | 0.0308 | 0.6200 | 0.6200 | 0.6500 | 0.6800 | 0.6800 |
| `current_streak_days` | 5.0000 | 0.0000 | 5.0000 | 5.0000 | 5.0000 | 5.0000 | 5.0000 |
| `has_active_gap` | 0.2500 | 0.4443 | 0.0000 | 0.0000 | 0.0000 | 0.2500 | 1.0000 |
| `gap_score` | 0.1575 | 0.2885 | 0.0000 | 0.0000 | 0.0000 | 0.1125 | 0.8000 |

### 4.2 Dataset D2 Statistics (`data/synthetic/` — EDA Only, Not Trained)

| File | Rows | Columns | Missing Values | Duplicate Rows | Key Distributions |
|---|---:|---:|---|---:|---|
| `students.json` | 30 | 10 | `grade_level`: 6 | 0 | Archetypes: `fast_learner`=8, `steady_learner`=8, `struggling_learner`=8, `inconsistent_learner`=4, `at_risk_learner`=2 |
| `mastery_records.json` | 300 | 5 | 0 | 0 | 30 students × 10 topics |
| `quiz_attempts.json` | 1,079 | 12 | 0 | 0 | 1–7 attempts per student-topic |
| `events.json` | 5,058 | 6 | `duration_seconds`: 613 | 0 | `resource_view`=4,445; `video_started`=613 (which omit `duration_seconds`) |
| `feature_records.json` | 300 | 15 | 0 | 0 | `is_gap`: `1`=154 (51.3%), `0`=146 (48.7%); `difficulty`: `intermediate`=150, `beginner`=90, `advanced`=60 |

Summary statistics of `feature_records.json` ($N=300$, 9 numeric features + 1 binary target `is_gap` + 5 categorical/ID string columns):
- `mastery_score`: mean `0.4752`, std `0.2793`, min `0.0500`, median `0.4840`, max `0.9900`
- `recent_accuracy`: mean `0.4274`, std `0.2258` | `avg_accuracy`: mean `0.4102`, std `0.2351` | `accuracy_trend`: mean `0.0718`, std `0.1648`
- `total_attempts`: mean `3.5967`, std `1.6743` (range 1–7) | `avg_time_per_attempt`: mean `886.92s`, std `278.64s`
- `hint_usage_rate`: mean `0.2439`, std `0.1242` | `engagement_score`: mean `0.6633`, std `0.1422` | `consistency_score`: mean `0.6867`, std `0.1965`

### 4.3 Dataset D3 Statistics (`research/experiments/prediction_eval.py`)

- **Rows:** 2,000 | **Columns:** 10 numerical features (`float64`) + 1 binary target
- **Split:** Random 80/20 (`train_test_split(..., test_size=0.2, random_state=42)`): **1,600** training samples, **0** validation samples, **400** testing samples.
- **Missing / Duplicates:** 0 missing values, 0 duplicates (continuous standard normal draws).

---

## 5. Feature Description

All 14 canonical features in `FEATURE_COLUMNS` ([backend/app/ml/feature_engineering.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/feature_engineering.py)) are extracted per `(student_id, topic_id)` pair as `float64`:

| # | Feature Name | Data Type | Source Layer & Table | Engineering Formula / Definition | Active Variance in DB ($N=20$)? |
|---:|---|---|---|---|---|
| 1 | `recent_accuracy` | `float64` | Phase 2 (`QuizAttempt`) | Mean `(correct_count / total_questions)` over last 3 completed attempts | **No** (all `0.0`) |
| 2 | `average_accuracy` | `float64` | Phase 2 (`QuizAttempt`) | Mean `(correct_count / total_questions)` over all completed attempts | **No** (all `0.0`) |
| 3 | `accuracy_trend` | `float64` | Phase 2 (`QuizAttempt`) | `recent_accuracy - average_accuracy` | **No** (all `0.0`) |
| 4 | `avg_time_per_question_seconds` | `float64` | Phase 2 (`StudentAnswer`) | Mean `time_spent_seconds` across answers (`> 0`) | **No** (all `0.0`) |
| 5 | `retry_rate` | `float64` | Phase 2 (`StudentAnswer`) | Fraction of answers with `attempt_number > 1` | **No** (all `0.0`) |
| 6 | `hint_usage_rate` | `float64` | Phase 2 (`StudentAnswer`) | Fraction of answers where `hint_used == True` | **No** (all `0.0`) |
| 7 | `attempt_count` | `float64` | Phase 2 (`QuizAttempt`) | Count of completed `QuizAttempt` rows for student+topic | **No** (all `0.0`) |
| 8 | `mastery_score` | `float64` | Phase 2 (`StudentTopicMastery`) | Stored topic mastery score in `[0.0, 1.0]` | **Yes** (`0.20–0.88`) |
| 9 | `mastery_confidence` | `float64` | Phase 2 (`StudentTopicMastery`) | Stored confidence estimate in `[0.0, 1.0]` | **Yes** (`0.00–0.79`) |
| 10 | `engagement_score` | `float64` | Phase 2 (`LearnerProfile`) | Student-level engagement score in `[0.0, 1.0]` | **No** (constant `0.78`) |
| 11 | `overall_mastery` | `float64` | Phase 2 (`LearnerProfile`) | Student-level aggregate mastery (`0.68` or `0.62`) | **Yes** (2 unique values) |
| 12 | `current_streak_days` | `float64` | Phase 2 (`LearnerProfile`) | Student's active study streak in days | **No** (constant `5.0`) |
| 13 | `has_active_gap` | `float64` | Phase 3 (`KnowledgeGap`) | `1.0` if active gap exists for `(student, topic)`, else `0.0` | **Yes** (`0.0` or `1.0`) |
| 14 | `gap_score` | `float64` | Phase 3 (`KnowledgeGap`) | `KnowledgeGap.gap_score` if active gap exists, else `0.0` | **Yes** (`0.00–0.80`) |
| *(Dep.)* | `mastery_level_encoded` | `float64` | Removed in v2/v3 | Ordinal integer (`0–4`) of `mastery_level` — **REMOVED (target leakage)** | Removed |

**Target Variables:**
- **Task A (`mastery_level_label`):** `{"not_started": 0, "beginner": 1, "intermediate": 2, "advanced": 3, "mastered": 4}` (default `0` if unrecognized, which mapped `"novice"` to `0`).
- **Task B (`is_at_risk`):** `1` if `attempts >= 2` and `mastery_score < 0.35`, else `0`.

---

## 6. Data Preprocessing

Implemented in [backend/app/ml/dataset.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/dataset.py), [feature_engineering.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/feature_engineering.py), and [models.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/models.py):

1. **Filtering:** `load_mastery_records()` queries `StudentTopicMastery.attempts > 0` ordered by `last_assessed_at ASC NULLS FIRST`.
2. **Type Coercion & NaN/Inf Guarding:** `_safe_float()` casts every extracted value to `float` and substitutes `0.0` for `NaN`/`Inf`/`TypeError`.
3. **Schema Validation:** `validate_feature_dict()` verifies all 14 `FEATURE_COLUMNS` keys exist and are numeric before assembling the Pandas DataFrame.
4. **Missing-Value Handling:** `impute_missing(X, fill_value=0.0)` replaces any remaining `NaN` with `0.0` (representing absence of recorded activity).
5. **Duplicate Removal:** Not performed explicitly because `(student_id, topic_id)` has a database `UniqueConstraint("student_id", "topic_id")`. Zero duplicate feature rows were observed in Dataset D1.
6. **Categorical Encoding:** None needed at model input; string labels `mastery_level` are integer-encoded via `_MASTERY_LEVEL_MAP`.
7. **Numerical Scaling:**
   - **Logistic Regression:** Wrapped in `sklearn.pipeline.Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(...))])`. `StandardScaler` is fit strictly on `X_train` during `estimator.fit()` and applied to `X_val` / `X_test` to avoid scaling leakage.
   - **Random Forest & XGBoost:** Unscaled raw numeric inputs (tree splits are scale-invariant).
8. **Class Balancing:**
   - `LogisticRegression`: `class_weight="balanced"`
   - `RandomForestClassifier`: `class_weight="balanced"`
   - `XGBClassifier`: **No class-weight or `scale_pos_weight` balancing configured** (explains minority-class collapse on small imbalanced splits).
9. **Train/Validation/Test Preparation:** Deterministic index slicing via `temporal_split(X, y, 0.70, 0.10, 0.20)` with **no shuffling**.

---

## 7. Feature Engineering & Data Leakage Audit

### 7.1 Feature Engineering Evolution (`v1` → `v2` → `v3`)

Inspecting all 18 saved model directories in `backend/models/` reveals three distinct versioning iterations:

1. **`v20261112_062809` (`v1`, 15 features — `DEPRECATED_LEAKY`):** Included `mastery_level_encoded` in both tasks, plus `mastery_score` and `overall_mastery` in `learning_risk`. Marked `"deprecated": true` in `metadata.json` and `model_registry.json`.
2. **`v20261112_150519_v2_noleak` (`v2`, 14 features for Task A / 12 features for Task B — `ACTIVE`):** Removed `mastery_level_encoded` from Task A, and also removed `mastery_score` and `overall_mastery` from Task B (`12` features).
3. **`v20261114_v3_canonical_noleak` (`v3`, 14 features for both tasks — Latest Loaded by Runtime):** Uses the unified 14-column `FEATURE_COLUMNS` for both tasks. `mastery_level_encoded` remains excluded, while `mastery_score` and `overall_mastery` are included.

### 7.2 Data Leakage Assessment (Critical Findings)

1. **Cross-Sectional Target Coupling in `v3`:**
   - In Task A (`mastery_classification`), `mastery_score` is an input feature while `mastery_level` is a threshold discretization of `mastery_score`. As documented in `feature_engineering.py`, this makes the task **retrospective cross-sectional state classification**, not future mastery prediction.
   - In Task B (`learning_risk`), `is_at_risk` is defined directly by `mastery_score < 0.35 and attempts >= 2`. Including `mastery_score` in `v3` (`14` features) creates a direct deterministic boundary (explaining why `v3` jumped from `0.0` to `1.0` test accuracy for LR and XGBoost compared to `v2`). `feature_engineering.py` explicitly restricts interpretation to **cross-sectional association**, not future risk forecasting.
2. **Temporal Ordering Artifact (`NULLS FIRST`) & Student Overlap:**
   - `load_mastery_records()` orders by `last_assessed_at.asc().nullsfirst()`. Because Student 1 (`ebda2318`) has `last_assessed_at = NULL` on all 10 rows while Student 2 (`24e056c7`) has timestamps on all 10 rows, the 70/10/20 split assigns:
     - **Train (`0–13`):** All 10 rows of Student 1 + rows `10–13` of Student 2.
     - **Validation (`14`):** Row `14` of Student 2.
     - **Test (`15–19`):** Rows `15–19` of Student 2.
   - Because `Student 2` appears in **Train, Validation, AND Test**, and because Student 2 uniquely has `mastery_confidence = 0.0` and `overall_mastery = 0.62` (vs `>0` and `0.68` for Student 1), student-level identity leaks across splits.
3. **Recommendation: Student-Wise (`GroupKFold` / `GroupShuffleSplit`) vs. Row-Wise Temporal Split:**
   - For generalizing to **unseen students**, a **student-wise split** (holding out entire `student_id` groups) is strictly more appropriate than a row-wise or ungrouped temporal split because student-level profile features (`overall_mastery`, `engagement_score`, `current_streak_days`, `mastery_confidence`) leak student identity across rows. With only 2 students currently in PostgreSQL, student-wise splitting is degenerate (1 student train, 1 student test with different seeding threshold rules); it requires $N \ge 50$–$200$ students.

---

## 8. Training and Testing Methodology

1. **Data Extraction:** `build_dataset(db, task)` loads `StudentTopicMastery` rows (`attempts > 0`) sorted by `last_assessed_at ASC NULLS FIRST` and extracts `FEATURE_COLUMNS` via `build_feature_matrix()`.
2. **Imputation:** `impute_missing(X, fill_value=0.0)`.
3. **Data Split:** `temporal_split(X, y, 0.70, 0.10, 0.20)` → `n_train = 14`, `n_val = 1`, `n_test = 5`.
4. **Random Seed:** `RANDOM_SEED = 42`.
5. **Cross-Validation:** **Not executed during artifact training** (`notebooks/phase4_ml_training.py` and `MODEL_CARDS.md` note 5-fold CV is not meaningful at $N=20$). For completeness in this audit, non-destructive 5-fold CV (`StratifiedKFold(n_splits=5)` and `KFold(n_splits=5)`) was executed separately on `N=20` and is reported in Section 11 (with sklearn warnings because minority classes in Task A have `2` members $< 5$ folds and Task B has `4` positive members $< 5$ folds).
6. **Hyperparameter Tuning:** None performed (`GridSearchCV` / `RandomizedSearchCV` / `Optuna` are not implemented); default engineering parameters in `backend/app/ml/models.py` are used.
7. **Evaluation & Serialization:** `evaluate_model()` and `compare_models()` compute accuracy, weighted precision, weighted recall, weighted F1, OvR ROC-AUC, confusion matrix, and classification report on `X_test` (`N=5`), then `save_model()` writes `model.joblib`, `metadata.json`, and appends to `backend/models/model_registry.json`.

---

## 9. Machine-Learning Models

Inspection of `backend/app/ml/models.py` and all `.py` files confirms **exactly three ML algorithms** are implemented, trained, and serialized:

| Model | Implemented & Trained? | Artifact Directory (`backend/models/{task}/{model}/`) | Used by Application? | Status |
|---|---|---|---|---|
| **Logistic Regression** (`Pipeline[StandardScaler, LogisticRegression]`) | **YES** (6 artifacts across v1/v2/v3) | `logistic_regression/` | Exposed via `/api/v1/ml/*` & `/api/v1/explain/students/me/prediction` (not default in adaptive engine) | Trained & deployed (baseline) |
| **Random Forest** (`RandomForestClassifier`) | **YES** (6 artifacts across v1/v2/v3) | `random_forest/` | **YES — Active in Adaptive Engine** (`_try_get_ml_signal` uses `learning_risk/random_forest` `latest` = `v3`) & API endpoints | Trained & deployed (primary) |
| **XGBoost** (`XGBClassifier`) | **YES** (6 artifacts across v1/v2/v3) | `xgboost/` | Exposed via `/api/v1/ml/*` & `/api/v1/explain/students/me/prediction` (not default in adaptive engine) | Trained & deployed |
| **LightGBM** (`lightgbm>=4.3.0` in `requirements.txt`) | **NO** | None | No | Dependency listed only; NOT implemented |
| **Decision Tree** | **NO** | None | No | NOT implemented |

### Model Specifications

1. **Logistic Regression (`logistic_regression`)**
   - **Purpose:** Interpretable linear baseline classifier for mastery level and learning risk.
   - **Algorithm:** Multinomial / binary L2-penalized Logistic Regression (`lbfgs` solver) preceded by z-score standardization (`StandardScaler`).
   - **Verified Hyperparameters (from `model.joblib`):** `C=1.0`, `max_iter=1000`, `solver='lbfgs'`, `class_weight='balanced'`, `random_state=42`.
2. **Random Forest (`random_forest`)**
   - **Purpose:** Non-linear bagging ensemble classifier; **used in production adaptive recommendation scoring** (`task="learning_risk"`, `model_name="random_forest"`).
   - **Algorithm:** Ensemble of 100 CART decision trees trained on bootstrap samples with balanced class weights.
   - **Verified Hyperparameters (from `model.joblib`):** `n_estimators=100`, `max_depth=None`, `class_weight='balanced'`, `random_state=42`, `n_jobs=-1`.
3. **XGBoost (`xgboost`)**
   - **Purpose:** Gradient boosted decision tree classifier benchmarked against LR and RF.
   - **Algorithm:** Histogram/exact gradient boosted trees (`XGBClassifier`).
   - **Verified Hyperparameters (from `model.joblib`):** `n_estimators=100`, `max_depth=4`, `learning_rate=0.1`, `eval_metric='mlogloss'`, `random_state=42`.

---

## 10. Model Training Configuration

| Parameter | `v1` (`v20261112_062809`) | `v2` (`v20261112_150519_v2_noleak`) | `v3` (`v20261114_v3_canonical_noleak`) |
|---|---|---|---|
| **Training Dataset** | PostgreSQL `student_topic_mastery` (`N=20`) | PostgreSQL `student_topic_mastery` (`N=20`) | PostgreSQL `student_topic_mastery` (`N=20`) |
| **Split Counts (Train / Val / Test)** | 14 / 1 / 5 (70% / 10% / 20%) | 14 / 1 / 5 (70% / 10% / 20%) | 14 / 1 / 5 (70% / 10% / 20%) |
| **Random Seed** | 42 | 42 | 42 |
| **Features (`Task A` / `Task B`)** | 15 / 15 | 14 / 12 | 14 / 14 |
| **Training Timestamps (UTC)** | `2026-11-12T06:28:08–09Z` | `2026-11-12T15:05:20–23Z` | `2026-11-14T14:15:17–20Z` |
| **Training Duration** | `NOT RECORDED` in metadata (sub-second on $N=14$) | `NOT RECORDED` in metadata (sub-second on $N=14$) | `NOT RECORDED` in metadata (sub-second on $N=14$) |
| **Artifact Status** | `DEPRECATED_LEAKY` (`deprecated: true`) | `ACTIVE` | `ACTIVE` (**latest** loaded by `load_model`) |

---

## 11. Model Evaluation Metrics

All metrics below were verified directly against the saved `v20261114_v3_canonical_noleak` and `v20261112_150519_v2_noleak` `model.joblib` artifacts and `metadata.json` files on PostgreSQL Dataset D1 (`N_train=14`, `N_val=1`, `N_test=5`). Precision, Recall, and F1-score use `average="weighted"` matching `backend/app/ml/evaluation.py`.

### 11.1 Task A — Mastery Classification (`v3_canonical_noleak`, 14 features, Active Latest)

| Model | Training Accuracy | Testing Accuracy | Precision | Recall | F1-score | ROC-AUC (Test) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8571 | 0.2000 | 0.0667 | 0.2000 | 0.1000 | NOT EVALUATED (`ValueError`: class `0` absent in `y_test`) |
| Random Forest | 1.0000 | **0.6000** | **0.6667** | **0.6000** | **0.5800** | NOT EVALUATED (`ValueError`: class `0` absent in `y_test`) |
| XGBoost | 0.9286 | 0.2000 | 0.0400 | 0.2000 | 0.0667 | NOT EVALUATED (`ValueError`: class `0` absent in `y_test`) |

*Training ROC-AUC (OvR weighted, where all 4 classes `[0,1,2,3]` exist in `y_train`):* Logistic Regression = `0.9857`, Random Forest = `1.0000`, XGBoost = `0.9922`.  
*Validation Set (`N_val = 1`, single row class `2`):* All 3 models achieved `1.0000` accuracy (`1/1` correct), ROC-AUC `NOT EVALUATED` (1 sample).  
*(Note: `v2_noleak` Task A produced identical test metrics to `v3_canonical_noleak` because both used the same 14 features.)*

### 11.2 Task B — Learning Risk (`v3_canonical_noleak`, 14 features, Active Latest)

| Model | Training Accuracy | Testing Accuracy | Precision | Recall | F1-score | ROC-AUC (Test) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8571 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | NOT EVALUATED (`y_test` has only class `0`) |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | NOT EVALUATED (`y_test` has only class `0`) |
| XGBoost | 0.8571 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | NOT EVALUATED (`y_test` has only class `0`) |

*Training ROC-AUC (binary, where `y_train` has `10` class-0 and `4` class-1):* Logistic Regression = `0.9750`, Random Forest = `1.0000`, XGBoost = `0.9375`.  
*Validation Set (`N_val = 1`, class `0`):* All 3 models achieved `1.0000` (`1/1` correct).

### 11.3 Task B — Learning Risk Historical Comparison (`v2_noleak`, 12 features without `mastery_score`/`overall_mastery`)

| Model | Training Accuracy | Testing Accuracy | Precision | Recall | F1-score | ROC-AUC (Test) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (`v2`) | 0.7857 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | NOT EVALUATED (`y_test` single class) |
| Random Forest (`v2`) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | NOT EVALUATED (`y_test` single class) |
| XGBoost (`v2`) | 0.7857 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | NOT EVALUATED (`y_test` single class) |

### 11.4 Supplementary 5-Fold Cross-Validation Check (Run Non-Destructively on 2026-12-02, $N=20$)

> [!WARNING]
> Because `mastery_classification` has only `2` instances in classes `0` and `3`, and `learning_risk` has `4` instances in class `1` (all `< n_splits=5`), `StratifiedKFold(n_splits=5)` emits `UserWarning: The least populated class in y has only 2 [or 4] members`. These results are reported solely for completeness on synthetic `N=20` data.

| Task | Model | `StratifiedKFold(5)` Mean ± Std Acc | `StratifiedKFold(5)` Fold Scores | `KFold(5)` Mean ± Std Acc |
|---|---|---:|---|---:|
| `mastery_classification` | Logistic Regression | **0.6000 ± 0.2000** | `[0.75, 0.50, 0.25, 0.75, 0.75]` | 0.6000 ± 0.2550 |
| `mastery_classification` | Random Forest | **0.7500 ± 0.2236** | `[0.75, 0.50, 0.50, 1.00, 1.00]` | 0.7500 ± 0.2739 |
| `mastery_classification` | XGBoost | **0.5500 ± 0.1000** | `[0.50, 0.50, 0.75, 0.50, 0.50]` | 0.6000 ± 0.1225 |
| `learning_risk` | Logistic Regression | **0.9000 ± 0.1225** | `[0.75, 1.00, 1.00, 1.00, 0.75]` | 0.9000 ± 0.1225 |
| `learning_risk` | Random Forest | **0.9500 ± 0.1000** | `[0.75, 1.00, 1.00, 1.00, 1.00]` | 0.9500 ± 0.1000 |
| `learning_risk` | XGBoost | **0.7500 ± 0.0000** | `[0.75, 0.75, 0.75, 0.75, 0.75]` | 0.7500 ± 0.1581 |

### 11.5 Pipeline Validation Experiment D3 (`research/results/prediction/results_1791296526.json`)

*(2,000 synthetic Gaussian samples, 80/20 split, `N_train=1600`, `N_test=400`, binary linear target — NOT educational data):*

| Model | Training Accuracy | Testing Accuracy | Precision | Recall | F1-score | ROC-AUC (Test) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | NOT EVALUATED | 0.9075 | 0.9076 | 0.9075 | 0.9075 | 0.9753 |
| Random Forest | NOT EVALUATED | 0.8975 | 0.8975 | 0.8975 | 0.8975 | 0.9638 |

---

## 12. Results and Model Comparison

1. **Highest Testing Accuracy:**
   - **Task A (`mastery_classification`):** **Random Forest** (`0.6000` vs `0.2000` for LR and XGBoost).
   - **Task B (`learning_risk` `v3`):** **Tied at `1.0000`** across LR, RF, and XGBoost, solely because all `5` test samples belong to class `0` (`not at risk`) and `mastery_score` directly encodes the `< 0.35` boundary. In `v2` (without `mastery_score`), **Random Forest** (`1.0000`) outperformed LR (`0.0000`) and XGBoost (`0.0000`), though again only by predicting the majority class `0` on an all-zero test set.
2. **Highest F1-score:** **Random Forest** (`0.5800` on Task A; `1.0000` on Task B, tied in `v3`).
3. **Best ROC-AUC:** `NOT EVALUATED` on the held-out test set for both tasks due to missing/single classes in `N_test = 5`. On the training set (`N=14`), Random Forest scored `1.0000` (overfit), followed by XGBoost (`0.9922` Task A) and Logistic Regression (`0.9857` Task A, `0.9750` Task B).
4. **Generalization & Evidence of Overfitting:**
   - **Severe overfitting is directly observed across all Task A models:** Training accuracies are `0.8571` (LR), `1.0000` (RF), and `0.9286` (XGB), dropping sharply on the 5-row test set to `0.2000` (LR), `0.6000` (RF), and `0.2000` (XGB)—a generalization gap of **40 to 73 percentage points**.
   - **Root causes of poor generalization on Task A:** (a) tiny training sample (`14` rows), (b) `7` of `14` features identically `0.0`, (c) XGBoost lacked `class_weight="balanced"` and collapsed into predicting class `2` (`intermediate`) for all 5 test rows, and (d) inconsistent `mastery_level` threshold definitions between `seed_demo_data.py` (train) and `seed_demo_full.py` (test) caused identical scores (`0.50`, `0.55`, `0.60`) to carry different ground-truth labels (`2` in train vs `1` in test).
5. **Model Selected for the Application and Justification:**
   - `backend/app/adaptive/engine.py` explicitly loads **`random_forest` for `learning_risk`** (`version="latest"`, resolving to `v20261114_v3_canonical_noleak`).
   - It was selected because it achieved the highest Task A test accuracy (`0.60`), highest F1-score (`0.58`), highest 5-fold CV accuracy (`0.75` Task A, `0.95` Task B), handles non-linear thresholds without scaling, integrates natively with `shap.TreeExplainer`, and never collapsed to predicting a single minority class on `v2`/`v3`. Crucially, in the adaptive engine, its `model_probability` carries only a **`0.10` (`10%`) weight** alongside rule-based mastery, gap, accuracy, prerequisite, and engagement signals so the platform degrades gracefully.

---

## 13. Confusion Matrix Analysis

### Task A — `mastery_classification` (`v3_canonical_noleak`, `N_test = 5`, true labels `[1, 1, 1, 2, 3]`)

- **Random Forest (`v3`):** Confusion matrix (over present classes `[1, 2, 3]`): `[[2, 1, 0], [0, 1, 0], [0, 1, 0]]`
  - Class `1` (`beginner`, support=3): 2 correct, 1 misclassified as `2` (`precision=1.00`, `recall=0.67`, `F1=0.80`).
  - Class `2` (`intermediate`, support=1): 1 correct (`precision=0.33`, `recall=1.00`, `F1=0.50`).
  - Class `3` (`advanced`, support=1): 0 correct, 1 misclassified as `2` (`precision=0.00`, `recall=0.00`, `F1=0.00`).
- **Logistic Regression (`v3`):** Confusion matrix (over classes `[0, 1, 2, 3]`): `[[0, 0, 0, 0], [2, 0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0]]`
  - Predicted class `0` for 2 `beginner` rows and class `2` for the remaining 3 rows (`1/5 = 0.20` accuracy).
- **XGBoost (`v3`):** Confusion matrix (over classes `[1, 2, 3]`): `[[0, 3, 0], [0, 1, 0], [0, 1, 0]]`
  - Complete majority-class collapse: predicted class `2` (`intermediate`, which had 7/14 training rows) for **all 5** test rows (`1/5 = 0.20` accuracy).

### Task B — `learning_risk` (`N_test = 5`, true labels `[0, 0, 0, 0, 0]`)

- **All `v3` models (LR, RF, XGBoost):** `[[5]]` (5 true negatives, 0 false positives, 0 false negatives, 0 true positives). **No at-risk test samples exist to measure true-positive recall on unseen data.**
- **`v2` LR & XGBoost (without `mastery_score`):** `[[0, 5], [0, 0]]` — predicted class `1` (at-risk) for all 5 non-at-risk test samples (`0.00` accuracy), caused by `mastery_confidence = 0.0` and `has_active_gap = 1` on Student 2 triggering false alarms.

---

## 14. Explainable AI and SHAP Analysis

Implemented in [backend/app/explainability/](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/explainability/service.py):

1. **SHAP Implementation Status:** **Implemented and enabled (`shap==0.52.0` installed, `explainability_shap_enabled=True`).**
   - Code location: [shap_explainer.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/explainability/explainers/shap_explainer.py).
   - Explainer mapping: `Pipeline(LogisticRegression)` → `shap.LinearExplainer` on inner `clf` (scaled via `StandardScaler`); `RandomForestClassifier` → `shap.TreeExplainer`; `XGBClassifier` → `shap.TreeExplainer`; unknown estimators → `shap.KernelExplainer`.
   - **Verified Runtime Finding (2026-12-02):** `SHAPExplainer.explain()` executes cleanly and returns valid non-zero SHAP attributions for **Random Forest (both tasks)** and **all 3 binary `learning_risk` models**. However, on multi-class `mastery_classification` with `shap==0.52.0`, `shap.Explainer()` fails on `Pipeline(LogisticRegression)` and `XGBClassifier`, and the legacy fallback expects old `<0.45` SHAP list/shape ordering `(n_classes, n_samples, n_features)` rather than `(n_samples, n_features, n_classes)` (`(5, 14, 4)`), causing `SHAPExplainer.explain()` to return `0.0` SHAP values for LR and XGBoost on Task A.
2. **Global SHAP & Model Feature Importance (`v3_canonical_noleak`, $N_{test} = 5$):**
   *(All 7 zero-valued quiz features + constant `engagement_score` and `current_streak_days` had `0.0000` importance and `0.0000` SHAP across all models.)*

| Feature | Task A RF Gini Importance | Task A RF Mean \|SHAP\| (`SHAPExplainer`) | Task A XGB Mean \|SHAP\| (Direct `TreeExplainer`) | Task B RF Gini Importance | Task B RF Mean \|SHAP\| (`SHAPExplainer`) | Task B LR Mean \|SHAP\| (`SHAPExplainer`) | Task B XGB Mean \|SHAP\| (`SHAPExplainer`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mastery_score` | **0.4399** | **0.1111** | **0.6645** | **0.5321** | **0.1834** | **0.8432** | 0.5111 |
| `mastery_confidence` | 0.2518 | 0.0885 | 0.1487 | 0.2811 | 0.0841 | 0.8269 | **0.8298** |
| `has_active_gap` | 0.1404 | 0.0784 | 0.1289 | 0.0723 | 0.0341 | 0.0142 | 0.0000 |
| `gap_score` | 0.1036 | 0.0381 | 0.0000 | 0.0686 | 0.0267 | 0.1569 | 0.0000 |
| `overall_mastery` | 0.0643 | 0.0230 | 0.0000 | 0.0459 | 0.0600 | 0.2470 | 0.0000 |

3. **Sample Instance SHAP Explanation (`X_test.iloc[0]`, verified on 2026-12-02):**
   - **Task A (`random_forest`, `pred_class=2`, `prob=0.7700`, `base=0.2914`):**
     - Positive pushes: `mastery_score=0.65` (`+0.2379`), `has_active_gap=0.0` (`+0.0593`), `gap_score=0.0` (`+0.0196`)
     - Negative pushes: `mastery_confidence=0.0` (`-0.0836`)
   - **Task B (`random_forest`, `pred_class=0`, `prob=0.9100`, `base=0.3057`):**
     - Positive pushes toward class 0: `mastery_score=0.65` (`+0.1932`), `overall_mastery=0.62` (`+0.0668`), `has_active_gap=0.0` (`+0.0214`)
     - Negative pushes: `mastery_confidence=0.0` (`-0.0861`)
4. **Rule-Based & Hybrid Explainability (`RuleExplainer`):**
   - Always available without external ML dependencies for Knowledge Gaps (`0.4*mastery_deficit + 0.2*accuracy_deficit + 0.2*retry_penalty + 0.2*prereq_penalty`), Recommendations (Phase 5 scoring weights), Difficulty Adaptation, Learning Path ordering, Study Plan scheduling, and `FEATURE_EVIDENCE` fallback (ranking features by `|value - 0.5|`) when SHAP is disabled/unavailable.
   - **Display to Teachers & Students:** `ExplanationPanel.tsx` in the frontend consumes rule-based gap explanations on `TeacherStudentProfile.tsx` and supports rendering `FeatureContributionChart` whenever `method_used === 'SHAP'`.

---

## 15. Integration with AdaptLearn

| Stage / Component | Implementation Status | Details & File Paths |
|---|---|---|
| **Model Artifact Store** | **Implemented** | `backend/models/{task}/{model_name}/v{version}/{model.joblib, metadata.json}` + `model_registry.json` (`persistence.py`) |
| **Inference Service** | **Implemented** | `predict_for_student_topic()` & `persist_prediction()` (`backend/app/ml/prediction.py`) |
| **Recommendation Engine Integration** | **Implemented (Live)** | `_try_get_ml_signal()` (`backend/app/adaptive/engine.py`) loads `learning_risk/random_forest` (`v20261114_v3_canonical_noleak`) and feeds `class_probabilities["1"]` (`ml_signal`, weight `0.10`) into `compute_recommendation_score()` |
| **REST API Endpoints** | **Implemented** | `GET /api/v1/ml/models` (teacher), `POST /api/v1/ml/students/me/predict` (student), `GET /api/v1/ml/students/me/predictions`, `GET /api/v1/ml/teacher/students/{id}/predictions`, `POST /api/v1/explain/students/me/prediction` |
| **PostgreSQL Prediction Logging** | **Implemented (Unused at runtime)** | `model_predictions` and `model_explanations` tables exist; currently `0` rows (`engine.py` uses read-only inference; `/predict` not called by UI) |
| **Frontend Integration** | **Indirect Only** | Frontend displays `/students/me/recommendations` and `/learning-path` (which embed `ml_signal` in `score` and `"ml_available": true` in `context_snapshot`). Frontend does **not** directly call `/api/v1/ml/*` or `/api/v1/explain/students/me/prediction`. |

---

## 16. Complete ML Workflow

```mermaid
flowchart TD
    A["PostgreSQL: student_topic_mastery (N=20), learner_profiles, knowledge_gaps"] --> B["Dataset Preparation: build_dataset() + load_mastery_records()"]
    B --> C["Feature Engineering: extract_features_for_student_topic() (14 features)"]
    C --> D["Preprocessing: _safe_float(), validate_feature_dict(), impute_missing(0.0)"]
    D --> E["Temporal Split (70/10/20): Train=14, Val=1, Test=5"]
    E --> F1["Logistic Regression (StandardScaler + balanced)"]
    E --> F2["Random Forest (100 trees, balanced)"]
    E --> F3["XGBoost (100 trees, max_depth=4, lr=0.1)"]
    F1 & F2 & F3 --> G["Evaluation: evaluate_model() & compare_models() (Acc, Prec, Rec, F1, CM)"]
    G --> H["Model Persistence: model.joblib + metadata.json + model_registry.json"]
    H --> I["Backend Inference: predict_for_student_topic() & _try_get_ml_signal()"]
    I --> J["Adaptive Recommendation Engine: compute_recommendation_score() (ml_signal weight=0.10)"]
    H --> K["Explainability Service: SHAPExplainer / RuleExplainer"]
    J & K --> L["FastAPI JSON Responses -> React Student Dashboard & Learning Path"]
```

---

## 17. Research Findings

1. **Synthetic Pipeline Functionality Verified:** The end-to-end pipeline—database feature extraction, leakage-free feature contract, temporal splitting, training of 3 classifiers across 2 tasks, artifact versioning (`v1` deprecated, `v2`/`v3` active), recommendation integration (`ml_available=True`), and SHAP/rule-based explainability—executes reliably and reproducibly with `RANDOM_SEED=42`.
2. **Leakage Audit Impact Quantified:** Removing `mastery_level_encoded` (`v1` → `v2`/`v3`) and explicitly separating cross-sectional association (`learning_risk` `v3` using `mastery_score`) from non-mastery behavioral prediction (`learning_risk` `v2`) prevented circular reporting of inflated accuracy.
3. **Random Forest Outperforms Linear and Unbalanced Boosted Baselines on Small Noisy Data:** On `mastery_classification` ($N_{train}=14$), Random Forest (`0.60` test accuracy, `0.75` 5-fold CV) outperformed Logistic Regression (`0.20` test, `0.60` CV) and XGBoost (`0.20` test, `0.55` CV), largely because XGBoost lacked class balancing and collapsed to the majority class.
4. **Data Quality Bottlenecks Exposed by Code Audit:** Seven quiz-attempt features were zeroed out because `QuizAttempt`/`StudentAnswer` tables had `0` rows, and inconsistent seeding thresholds (`>=0.50` vs `>=0.65` + unmapped `"novice"`) introduced direct label noise between training and testing splits.

---

## 18. Limitations

1. **No Real Student Pilot Data:** Zero consented participants (`research_participants = 0`) and zero real student attempts; IRB approval and pilot execution remain pending.
2. **No Public Benchmark Dataset Evaluation:** No external datasets (e.g., ASSISTments, EdNet, OULAD) are present or benchmarked in the repository.
3. **Severely Underpowered Training Sample ($N=20$):** Only 20 rows across 2 students exist in PostgreSQL (`14` train, `1` val, `5` test), leaving class `4` (`mastered`) completely absent, validation ROC-AUC uncomputable, and test ROC-AUC `None`.
4. **Zero-Variance Features (`7` + `2` of `14`):** Seven performance features are identically `0.0` (because `quiz_attempts = 0`), and `engagement_score` / `current_streak_days` are constant across all 20 rows, leaving only 5 active features.
5. **Cross-Sectional Target Coupling & Student Overlap Leakage:** Same-timestamp `mastery_score` derives `learning_risk` (`v3`), and Student 2 appears across train, validation, and test splits with unique `mastery_confidence=0.0` / `overall_mastery=0.62`.
6. **Multi-Class SHAP Fallback Bug (`shap==0.52.0`):** `SHAPExplainer.explain()` returns zeroed SHAP arrays for multi-class `mastery_classification` on `LogisticRegression` and `XGBClassifier` due to 3D `(samples, features, classes)` axis handling in legacy fallback.
7. **Unimplemented Planned Components:** `LightGBM`, `DecisionTree`, `LIMEExplainer`, hyperparameter tuning, and direct frontend ML prediction cards are not yet implemented.

---

## 19. Future Improvements

1. **Populate Granular Attempt/Event Data & Reconcile Mastery Thresholds:** Seed or ingest real `QuizAttempt`, `StudentAnswer`, and `StudentEvent` rows (or fall back to `StudentTopicMastery.attempts`/`recent_accuracy` when `QuizAttempt` is empty) and unify `seed_demo_data.py` / `seed_demo_full.py` with `classify_mastery_level()`.
2. **Adopt Student-Wise Splitting & Longitudinal Outcome Windows:** Partition splits by `student_id` (`GroupShuffleSplit` / `GroupKFold`) and predict *future* mastery/risk at $t + \Delta t$ from behavior prior to $t$.
3. **Collect Real Pilot Data & Benchmark on Public Datasets:** Execute the Phase 13–14 IRB pilot (`research/export_dataset.py` → `validate_dataset.py`) and benchmark against public EDM/LAK datasets (e.g., OULAD, ASSISTments).
4. **Add Class Balancing for XGBoost & Multi-Class SHAP Axis Fix:** Configure `sample_weight` / `compute_sample_weight` for XGBoost and update `shap_explainer.py` to slice `(n_samples, n_features, n_classes)` (`arr[0, :, ci]`) for `shap >= 0.45`.
5. **Expose ML Predictions & Interactive SHAP Charts in the Frontend:** Wire `/api/v1/ml/students/me/predict` and `/api/v1/explain/students/me/prediction` into `TeacherStudentProfile.tsx` and student analytics views.

---

## 20. References and Dataset Sources

- **Codebase ML Modules:** [dataset.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/dataset.py), [feature_engineering.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/feature_engineering.py), [models.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/models.py), [training.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/training.py), [evaluation.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/evaluation.py), [persistence.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/persistence.py), [prediction.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/ml/prediction.py)
- **Model Registry & Cards:** [model_registry.json](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/models/model_registry.json), [MODEL_CARDS.md](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/models/MODEL_CARDS.md)
- **Explainability & Adaptive Engine:** [shap_explainer.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/explainability/explainers/shap_explainer.py), [rule_explainer.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/explainability/explainers/rule_explainer.py), [service.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/explainability/service.py), [engine.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/adaptive/engine.py), [scoring.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/backend/app/adaptive/scoring.py)
- **Synthetic Data & Training Scripts:** [generator.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/data/synthetic/generator.py), [generate_synthetic_data.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/scripts/generate_synthetic_data.py), [seed_demo_data.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/scripts/seed_demo_data.py), [seed_demo_full.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/scripts/seed_demo_full.py), [phase4_ml_training.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/notebooks/phase4_ml_training.py)
- **Research Methodology & Pipeline Evaluation:** [research-methodology.md](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/research-methodology.md), [pilot-study.md](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/pilot-study.md), [prediction_eval.py](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/research/experiments/prediction_eval.py), [results_1791296526.json](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/research/results/prediction/results_1791296526.json)

---

## 21. Reproducibility Commands

All commands below assume Windows PowerShell and Python 3.12 (`C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe`):

```powershell
# 1. Regenerate file-based synthetic dataset (data/synthetic/, 30 students, seed=42)
cd E:\ANTIGRAVITY\Adaptive_Learning_LLMs
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" scripts/generate_synthetic_data.py --students 30 --seed 42 --output-dir data/synthetic

# 2. Run Phase 2 Exploratory Data Analysis on data/synthetic/
cd E:\ANTIGRAVITY\Adaptive_Learning_LLMs\notebooks
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" phase2_learning_analytics_eda.py

# 3. Run Phase 4 ML Training & Evaluation against PostgreSQL (creates new timestamped version; does NOT overwrite v3)
cd E:\ANTIGRAVITY\Adaptive_Learning_LLMs\backend
$env:PYTHONPATH="."
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" ..\notebooks\phase4_ml_training.py

# 4. Run ML & Explainability Unit Tests (non-destructive)
cd E:\ANTIGRAVITY\Adaptive_Learning_LLMs\backend
$env:PYTHONPATH="."
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" -m pytest tests/unit/test_ml_pipeline.py tests/api/test_ml.py tests/unit/test_shap_explainer.py -v

# 5. Run Research Framework Synthetic Prediction Pipeline Validation
cd E:\ANTIGRAVITY\Adaptive_Learning_LLMs
$env:PYTHONPATH="."
& "C:\Users\anand\AppData\Local\Programs\Python\Python312\python.exe" research/run_experiment.py --experiment prediction --seed 42
```
