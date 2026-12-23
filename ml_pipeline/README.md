# EdNet-KT1 Machine Learning & Learning Analytics Pipeline (`ml_pipeline/`)

Standalone, domain-isolated machine learning, data auditing, behavioral analytics, and SHAP explainability pipeline for **EdNet-KT1** inside **AdaptLearn**, created and built by **Anand D**.

> **Domain Isolation Notice:** EdNet-KT1 contains **TOEIC English** problem-solving logs. Models and artifacts live under `ml_pipeline/artifacts/ednet_kt1/` and serve only the dedicated `/api/v1/ml/ednet/*` endpoints. They **never overwrite or influence** AdaptLearn's native Python programming curriculum models in `backend/models/`.

---

## Current Status (2026-12-10)

- **Corpus Audited (`KT1/`):** **784,309** student CSVs (`95,293,926` rows, `12,284` unique questions, `2.8614 GB`, `2017-04-18` to `2019-12-02` UTC)
- **EdNet Contents (`contents/questions.csv`):** **ACQUIRED & VERIFIED** from official `github.com/riiid/ednet` release (`13,169` questions, `100.0%` match across all `12,284` unique `KT1` questions)
- **Supervised Cohort Preprocessed:** Deterministic sample of **10,000 real students** (`1,144,048` kept interactions; class balance `65.26%` correct / `34.74%` incorrect)
- **Models Evaluated (Protocol A Chronological & Protocol B Student-Wise):** Dummy Baseline, Logistic Regression, Random Forest, XGBoost, LightGBM
- **Selected Baseline Model:** **`xgboost`** (`ml_pipeline/artifacts/ednet_kt1/best_ednet_kt1_model.pkl`, version `20261210_140734`, 10 baseline features): ROC-AUC **`0.6661`**, PR-AUC **`0.7728`**, ECE **`0.1303`**
- **Selected Tuned & Calibrated Model ([`best_tuned_ednet_model.pkl`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/ml_pipeline/experiments/hyperparameter_tuning/models/best_tuned_ednet_model.pkl), `tuned_v20261210_154536`, 24 validated causal + train-only metadata features + Platt calibration):**
  - `student_test` (`114,101` rows, `1,000` unseen students @ `t=0.63`): Accuracy **`0.6944`**, Precision **`0.8059`**, Recall **`0.6974`**, Specificity **`0.6889`**, F1 **`0.7477`**, Balanced Accuracy **`0.6931`**, ROC-AUC **`0.7632`** (95% student-cluster CI `[0.7542, 0.7706]`), PR-AUC **`0.8504`**, ECE **`0.0076`**
  - `chrono_test` (`114,405` future interactions @ `t=0.64`): Accuracy **`0.6787`**, Balanced Accuracy **`0.6706`**, ROC-AUC **`0.7349`** (95% CI `[0.7307, 0.7439]`), PR-AUC **`0.8233`**, ECE **`0.0286`**
  - Full details: [`docs/EDNET_KT1_ADVANCED_HYPERPARAMETER_TUNING_REPORT.md`](file:///E:/ANTIGRAVITY/Adaptive_Learning_LLMs/docs/EDNET_KT1_ADVANCED_HYPERPARAMETER_TUNING_REPORT.md)
- **Label-Free Behavioral Analysis:** K-Means `k=5` (`N = 8,767` eligible students, Silhouette **`0.5091`**, CH **`5035.43`**, DB **`0.6745`**) + `IsolationForest` response-time anomaly detection (`5%` flagged across `50,000` interactions)
- **Automated Tests:** **`13 passed`** in `ml_pipeline/tests/` (`9` baseline + `4` HPO/calibration/SHAP tests)

---

## Directory Layout

```text
ml_pipeline/
├── config/config.json                  # Portable configuration pointing to KT1/ & contents/questions.csv
├── requirements.txt                    # Pinned Python dependencies
├── artifacts/ednet_kt1/                # Isolated EdNet outputs (best_ednet_kt1_model.pkl, metrics JSONs, manifest)
├── data/{raw,processed,splits}/        # Parquet processed & split datasets (gitignored)
├── results/
│   ├── figures/                        # 30 real-data EDA, ROC/PR, CM, calibration, learning curve & SHAP plots
│   └── reports/ednet_evaluation_summary.md
├── src/
│   ├── inspect_dataset.py              # Full-corpus KT1 audit & quality validation
│   ├── eda_kt1.py                      # Whole-dataset non-target visualizations
│   ├── behavioral_analysis.py          # Label-free behavioral summaries, K-Means & IsolationForest
│   ├── feature_engineering.py          # Raw label-free vs supervised causal historical features
│   ├── preprocess.py                   # Metadata validation, cleaning, chronological & student splits
│   ├── train.py                        # Validation-only Dummy, LR, RF, XGBoost, LightGBM training
│   ├── evaluate.py                     # Held-out test metrics, 95% CIs, target EDA, ROC/PR/CM & SHAP
│   ├── research_validation.py          # Calibration curve, learning curve, seed stability, ablation, errors
│   ├── predict.py                      # Leakage-guarded CLI prediction (--features-json / --features-file)
│   └── run_all.py                      # Unified CLI orchestrator
└── tests/test_ednet_pipeline.py        # Schema, blocker, leakage, split, target-EDA & training tests
```

---

## Commands (PowerShell)

```powershell
# 1. Inspect CLI help
python ml_pipeline/src/run_all.py --help

# 2. Validate EdNet Contents (contents/questions.csv) availability & item overlap
python ml_pipeline/src/run_all.py --validate-metadata

# 3. Run full supervised training, Protocol A/B evaluation, SHAP & research validation (10,000 students)
python ml_pipeline/src/run_all.py --skip-audit --skip-behavioral --questions-csv "contents/questions.csv" --max-students 10000

# 4. Run label-free behavioral analysis & unsupervised clustering
python ml_pipeline/src/run_all.py --behavioral-only --sample-students 10000

# 5. Run isolated HPO, feature ablation (Exp A-F), Platt/Isotonic calibration & threshold tuning
python ml_pipeline/experiments/hyperparameter_tuning/run_tuning_pipeline.py

# 6. Run automated tests (baseline + HPO suites)
pytest ml_pipeline/tests -v
```
