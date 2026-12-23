# SHAP Explainability Report — EdNet-KT1 (AdaptLearn)

Full numeric CSV: [`../tables/SHAP_Global_Importance.csv`](../tables/SHAP_Global_Importance.csv).

## 1. Methodology

- **Explainer:** `shap.TreeExplainer` applied to the unwrapped underlying tree booster (`raw_estimator`, Tuned XGBoost 24-feature model) from [`best_tuned_ednet_model.pkl`](../../ml_pipeline/experiments/hyperparameter_tuning/models/best_tuned_ednet_model.pkl).
- **Evaluation Cohort:** Deterministic `1,000`-interaction random sample (`seed=42`) drawn strictly from the held-out **Protocol B (`student_test`)** split (`1,000` unseen students).
- **Important Caveat:** SHAP values quantify additive log-odds feature contributions to the *trained model's predictions* (observational attribution), **not** causal educational intervention effects.

## 2. Global Feature Importance Comparison (Baseline 10f vs. Tuned 24f)

| Rank | Tuned XGBoost (24 Features) | Mean `|SHAP|` | Baseline XGBoost (10 Features) | Mean `|SHAP|` |
|---:|---|---:|---|---:|
| 1 | `train_question_pass_rate` | **0.66418** | `elapsed_time` | 0.26817 |
| 2 | `previous_accuracy` | **0.21535** | `previous_accuracy` | 0.25816 |
| 3 | `same_part_prior_accuracy` | **0.17208** | `recent_accuracy` | 0.16431 |
| 4 | `rt_vs_item_avg` | **0.14868** | `total_attempts` | 0.07603 |
| 5 | `train_bundle_pass_rate` | **0.13620** | `session_question_index` | 0.06982 |
| 6 | `question_attempt_number` | **0.10345** | `rolling_recent_response_time` | 0.06886 |
| 7 | `rt_diff_from_recent` | **0.08134** | `consecutive_wrong` | 0.06520 |
| 8 | `total_attempts` | **0.05706** | `inter_attempt_gap_seconds` | 0.05520 |
| 9 | `recent_accuracy` | **0.05591** | `average_response_time` | 0.05268 |
| 10 | `rt_ratio` | **0.04330** | `question_attempt_number` | 0.04869 |

![SHAP Summary Beeswarm](../graphs/shap_summary.png)
![SHAP Global Importance](../graphs/shap_global_importance.png)

## 3. Feature Contribution Directions & Dependence Analysis

![SHAP Dependence Plots](../graphs/shap_dependence_plots.png)

- **`train_question_pass_rate` (`+` higher pass rate → higher predicted correctness):** Item easiness prior is the strongest discriminator (`0.66418`). Questions solved accurately by >80% of training students generate strongly positive log-odds (`+1.0` to `+1.6`), whereas difficult questions (`<25%` pass rate) push predictions sharply negative (`-1.2` to `-1.8`).
- **`previous_accuracy` & `same_part_prior_accuracy`:** Higher cumulative and TOEIC-part-specific prior student accuracy both increase `P(correct)`, demonstrating that the model separates global learner proficiency from topic/part familiarity.
- **`rt_vs_item_avg` & `consecutive_wrong`:** Extreme rushing (`elapsed_time` far below `train_question_avg_rt`) and sustained `consecutive_wrong` streaks contribute negatively toward `P(correct)`.

## 4. Representative Local Student Explanations

![SHAP Local Explanations](../graphs/shap_local_explanations.png)

1. **High-Confidence Correct Example (`P(correct) = 0.9834`, True `y = 1`):**
   - `train_question_pass_rate = 0.8661` (`SHAP = +1.63086`)
   - `previous_accuracy = 0.7948` (`SHAP = +0.69252`)
   - `train_bundle_pass_rate = 0.8661` (`SHAP = +0.33854`)
   - `same_part_prior_attempts = 3286.0` (`SHAP = +0.33312`)
   - `same_part_prior_accuracy = 0.7572` (`SHAP = +0.25810`)
2. **High-Confidence Incorrect Risk Example (`P(correct) = 0.0596`, True `y = 0`):**
   - `train_question_pass_rate = 0.1554` (`SHAP = -1.24128`)
   - `previous_accuracy = 0.1509` (`SHAP = -0.47733`)
   - `same_part_prior_accuracy = 0.1509` (`SHAP = -0.28922`)
   - `train_bundle_pass_rate = 0.4719` (`SHAP = -0.20507`)
   - `recent_accuracy = 0.0000` (`SHAP = -0.13342`) and `consecutive_wrong = 12` (`SHAP = -0.08588`)
