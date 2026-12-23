# EdNet-KT1 Supervised Training & Evaluation Summary

- **Sample Scope:** `10,000` of `784,309` real students (`1,144,048` kept interactions; sampling: `deterministic_uniform_sample_seed_42`)
- **Target Distribution (`is_correct`):** `{1: 746653, 0: 397395}`
- **Best Model (`student` protocol):** `xgboost` -> `E:\ANTIGRAVITY\Adaptive_Learning_LLMs\ml_pipeline\artifacts\ednet_kt1\best_ednet_kt1_model.pkl`

| Protocol | Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Gen Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chrono | dummy_baseline | 0.6346 | 0.6346 | 1.0000 | 0.0000 | 0.7764 | 0.5 | 0.6346 | +0.0210 |
| chrono | logistic_regression | 0.6177 | 0.7024 | 0.6901 | 0.4922 | 0.6962 | 0.6268 | 0.7256 | +0.0093 |
| chrono | random_forest | 0.6121 | 0.7225 | 0.6310 | 0.5792 | 0.6737 | 0.6475 | 0.7509 | +0.0771 |
| chrono | xgboost | 0.6053 | 0.7314 | 0.5975 | 0.6190 | 0.6577 | 0.6515 | 0.7559 | +0.0312 |
| chrono | lightgbm | 0.6028 | 0.7323 | 0.5897 | 0.6256 | 0.6533 | 0.6502 | 0.7556 | +0.0324 |
| student | dummy_baseline | 0.6494 | 0.6494 | 1.0000 | 0.0000 | 0.7874 | 0.5 | 0.6494 | +0.0027 |
| student | logistic_regression | 0.6253 | 0.7218 | 0.6885 | 0.5083 | 0.7048 | 0.6329 | 0.7375 | -0.0015 |
| student | random_forest | 0.6378 | 0.7381 | 0.6854 | 0.5495 | 0.7108 | 0.6638 | 0.7707 | +0.0530 |
| student | xgboost | 0.6299 | 0.7440 | 0.6557 | 0.5820 | 0.6970 | 0.6661 | 0.7728 | +0.0051 |
| student | lightgbm | 0.6301 | 0.7433 | 0.6575 | 0.5794 | 0.6978 | 0.6654 | 0.7725 | +0.0056 |
