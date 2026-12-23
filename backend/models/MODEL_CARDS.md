# AdaptLearn — ML Model Cards

> **IMPORTANT:** All models in this registry were trained on **synthetic/demo data (N=20 records)**.
> These models are for **demonstration and development purposes only**.
> No results should be used for research conclusions, clinical/academic decisions, or pilot study claims without real data collection and IRB-approved methodology.

---

## 1. Study Design Classification

| Task | Study Design | Valid Use |
|---|---|---|
| `mastery_classification` | **Retrospective cross-sectional classification** — labels current mastery state from same-timestamp features | Demonstrate adaptive UI; NOT for future mastery prediction |
| `learning_risk` | **Cross-sectional at-risk association** — identifies currently-at-risk students from behavioural signals at the same timepoint | Demonstrate at-risk alerts; NOT for future dropout/failure prediction |

> **Note:** Neither task has longitudinal structure. There is no future outcome window. Claims about "predicting future learning" are not supported by this data or model design.

---

## 2. Task A — Mastery Classification

### Purpose
Classify a student's current mastery level (not_started / beginner / intermediate / advanced / mastered) from behavioural and performance features.

### Model Variants

| Model | Version | Status | Accuracy | F1 | Notes |
|---|---|---|---|---|---|
| `random_forest` | v20261112_062809 | ❌ DEPRECATED_LEAKY | 0.60 | 0.58 | Contains target-leaking feature |
| `logistic_regression` | v20261112_062809 | ❌ DEPRECATED_LEAKY | 0.20 | 0.10 | Contains target-leaking feature |
| `xgboost` | v20261112_062809 | ❌ DEPRECATED_LEAKY | 0.20 | 0.07 | Contains target-leaking feature |
| `random_forest` | v20261112_150519_v2_noleak | ✅ ACTIVE | 0.60 | 0.58 | No leakage, N=20 synthetic |
| `logistic_regression` | v20261112_150519_v2_noleak | ✅ ACTIVE | 0.20 | 0.10 | No leakage, N=20 synthetic |
| `xgboost` | v20261112_150519_v2_noleak | ✅ ACTIVE | 0.20 | 0.07 | No leakage, N=20 synthetic |

### V1 Deprecation Reason
`mastery_level_encoded` (a direct numeric encoding of the target label `mastery_level`) was included as a training feature. This creates a perfect circular dependency — the model learned to predict the target by reading the target. All v1 mastery_classification models are **INVALID for inference**.

### V2 Safe Features (14)
```
recent_accuracy, average_accuracy, accuracy_trend,
avg_time_per_question_seconds, retry_rate, hint_usage_rate,
attempt_count, mastery_score, mastery_confidence, engagement_score,
overall_mastery, current_streak_days, has_active_gap, gap_score
```

### Target Variable
`mastery_level` — 5 classes: `not_started(0)`, `beginner(1)`, `intermediate(2)`, `advanced(3)`, `mastered(4)`

> **Class distribution note:** With N=20 records, some classes may be absent from training data. The trained classifier only predicts classes present in its training set. The API response `class_probabilities` reflects `estimator.classes_` (the actual trained classes), not the full 5-class schema.

### Dataset Statistics
- Total records: 20 (synthetic)
- Train: 14, Validation: 1, Test: 5
- Statistically insufficient for any predictive claims

### Limitations
- N=20 is far below the minimum for reliable classification (typically N≥100 per class)
- Synthetic data does not represent real student behaviour distributions
- 5-fold CV not meaningful with N=20
- Results not generalisable to real students

---

## 3. Task B — Learning Risk

### Purpose
Identify students currently showing at-risk behavioural patterns (`is_at_risk = mastery_score < 0.35`).

### Model Variants

| Model | Version | Status | Accuracy | F1 | Notes |
|---|---|---|---|---|---|
| `random_forest` | v20261112_062809 | ❌ DEPRECATED_LEAKY | 1.00 | 1.00 | Perfect score = target leakage |
| `logistic_regression` | v20261112_062809 | ❌ DEPRECATED_LEAKY | 1.00 | 1.00 | Perfect score = target leakage |
| `xgboost` | v20261112_062809 | ❌ DEPRECATED_LEAKY | 1.00 | 1.00 | Perfect score = target leakage |
| `random_forest` | v20261112_150519_v2_noleak | ✅ ACTIVE | 1.00 | 1.00 | Trivial majority (all test=class 0) |
| `logistic_regression` | v20261112_150519_v2_noleak | ✅ ACTIVE | 0.00 | 0.00 | Cannot learn from N=14 |
| `xgboost` | v20261112_150519_v2_noleak | ✅ ACTIVE | 0.00 | 0.00 | Cannot learn from N=14 |

### V1 Deprecation Reason
`mastery_score` and `overall_mastery` are both direct components of the target definition (`is_at_risk = mastery_score < 0.35`). Including them as features is a tautological leak — the model trivially achieves 100% accuracy. All v1 learning_risk models are **INVALID for inference**.

### V2 Safe Features (12)
```
recent_accuracy, average_accuracy, accuracy_trend,
avg_time_per_question_seconds, retry_rate, hint_usage_rate,
attempt_count, mastery_confidence, engagement_score,
current_streak_days, has_active_gap, gap_score
```

### Target Variable
`is_at_risk` — binary: 1 if `mastery_score < 0.35`, else 0

> **Class imbalance note:** With N=20, all 5 test samples in this dataset are class 0 (not at risk). The random_forest v2 achieves 100% accuracy trivially by predicting majority class. This is a **degenerate result**, not a learning outcome.

### Dataset Statistics
- Total records: 20 (synthetic)
- Train: 14, Validation: 1, Test: 5
- Class 1 (at-risk) samples: very few — class imbalance extreme

### Limitations
- 100% RF accuracy is due to trivial majority prediction, not model quality
- 0% LR/XGB accuracy reflects inability to learn with this few samples
- Target is defined from same-timepoint mastery_score (not future window)
- Not suitable for research or pilot study claims

---

## 4. Active Inference Policy

The `load_model(task, model_name, version="latest")` function automatically:
1. Lists all version directories
2. Reads `metadata.json` and skips any entry where `"deprecated": true`
3. Returns the newest non-deprecated version
4. If ALL versions are deprecated, logs an `ERROR` and loads the newest anyway (for compatibility), never silently using leaky models without warning

---

## 5. Research Validity Summary

| Claim | Valid? | Reason |
|---|---|---|
| "Model predicts future mastery" | ❌ No | Same-timepoint features, no future outcome window |
| "Model predicts future dropout" | ❌ No | Same-timepoint; binary label from current mastery_score |
| "Model classifies current mastery" | ✅ Demo only | Retrospective classification, N=20 synthetic |
| "Model identifies currently-at-risk students" | ✅ Demo only | Cross-sectional, N=20 synthetic |
| "Results are generalisable" | ❌ No | Synthetic data, N=20 |
| "V2 models are free of target leakage" | ✅ Yes | Leaking features verified and removed |
| "V1 models are deprecated" | ✅ Yes | metadata.json + registry flagged |

---

*Generated: 2026-11-13 by AdaptLearn audit. Last reviewed: Anand D.*

