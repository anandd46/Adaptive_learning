# Feature Ablation Analysis (Protocol B: Unseen Students)

Full CSV: [`../tables/Feature_Ablation_Results.csv`](../tables/Feature_Ablation_Results.csv).

## 1. HPO Feature Ablation Suite (`Exp_A` through `Exp_F`)

All six feature experiments were evaluated using a **fixed LightGBM classifier architecture** (`n_estimators=400`, `learning_rate=0.05`, `num_leaves=47`, `min_child_samples=50`, `early_stopping(35)`, `seed=42`) on the identical Protocol B (`student_train` / `student_val` / `student_test`, $N_{\text{test}}=114,101$) partitions. All train-only item encoders (`TrainStatsEncoder`) were fitted strictly on `student_train`.

| Experiment | $d$ | Included Features | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Acc | Test F1 | Test Bal Acc | $\Delta$ Test AUC vs Exp A |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`Exp_A_Baseline_10`** | 10 | `elapsed_time`, `total_attempts`, `previous_accuracy`, `recent_accuracy`, `average_response_time`, `consecutive_wrong`, `question_attempt_number`, `rolling_recent_response_time`, `inter_attempt_gap_seconds`, `session_question_index` | 0.6798 | 0.6661 | 0.7731 | 0.6764 | 0.7836 | 0.5804 | `0.0000` |
| **`Exp_B_Historical_Perf`** | 8 | `total_attempts`, `previous_accuracy`, `recent_accuracy`, `consecutive_wrong`, `question_attempt_number`, `accuracy_trend`, `same_part_prior_accuracy`, `same_part_prior_attempts` | 0.6549 | 0.6529 | 0.7631 | 0.6726 | 0.7845 | 0.5682 | `-0.0132` |
| **`Exp_C_Response_Time`** | 7 | `elapsed_time`, `log_elapsed_time`, `average_response_time`, `rolling_recent_response_time`, `inter_attempt_gap_seconds`, `rt_ratio`, `rt_diff_from_recent` | 0.6311 | 0.6051 | 0.7211 | 0.6578 | 0.7827 | 0.5338 | `-0.0610` |
| **`Exp_D_Session_Behavior`** | 5 | `session_question_index`, `total_attempts`, `inter_attempt_gap_seconds`, `question_attempt_number`, `bundle_size` | 0.5944 | 0.5975 | 0.7153 | 0.6627 | 0.7859 | 0.5391 | `-0.0686` |
| **`Exp_E_Question_Metadata`** | 7 | `toeic_part`, `bundle_size`, `tag_count`, `train_question_pass_rate`, `train_bundle_pass_rate`, `train_part_pass_rate`, `train_question_avg_rt` | 0.7031 | 0.7132 | 0.8093 | 0.6984 | 0.7951 | 0.6122 | `+0.0471` |
| **`Exp_F_Combined_All`** | **24** | Union of causal student history, normalized response times, `rt_vs_item_avg`, and train-only smoothed item/bundle/part difficulty | **0.7684** | **0.7625** | **0.8501** | **0.7209** | **0.7991** | **0.6639** | **`+0.0964`** |

## 2. Baseline Validation Ablations (`A1`–`A4`, `research_validation_report.json`)

An earlier baseline ablation study (`A1`–`A4`) also quantified incremental gains from adding supervised history and TOEIC part metadata before full feature expansion:

| Suite ID | $d$ | Description | Test ROC-AUC | Test PR-AUC | Test Accuracy | Test F1 |
|---|---:|---|---:|---:|---:|---:|
| `A1_raw_label_free_7` | 7 | Strictly label-free timing/count features | 0.6271 | 0.7386 | 0.6661 | 0.7845 |
| `A2_core_7_historical` | 7 | Core 7 historical accuracy + timing features | 0.6578 | 0.7655 | 0.6727 | 0.7827 |
| `A3_full_10_causal` | 10 | Complete 10 baseline causal features | 0.6643 | 0.7712 | 0.6748 | 0.7828 |
| `A4_full_10_plus_toeic_part` | 11 | Baseline 10 + `toeic_part` | 0.6759 | 0.7844 | 0.6772 | 0.7835 |

## 3. Key Ablation Insights

1. **Question Difficulty & Student Mastery Are Complementary:** Neither historical student performance alone (`Exp_B`: `0.6529`) nor question priors alone (`Exp_E`: `0.7132`) matches their interaction (`Exp_F`: `0.7625`, **`+0.0964` over baseline `Exp_A`** and **`+0.0493` over `Exp_E` alone**).
2. **Response Time / Session Signals Without Accuracy Are Weak Standalone Predictors:** Timing (`Exp_C`: `0.6051`) and session counts (`Exp_D`: `0.5975`) capture pacing/engagement, but become highly predictive only once contextualized against `train_question_avg_rt` (`rt_vs_item_avg` in `Exp_F`).

![Feature Ablation Comparison](../graphs/feature_ablation_comparison.png)
