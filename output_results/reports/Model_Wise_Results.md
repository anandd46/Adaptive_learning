# Model-Wise Detailed Results — EdNet-KT1 (AdaptLearn)

This report provides an individual architectural, training, held-out test, confusion-matrix, explainability, and limitation breakdown for every model family evaluated on **EdNet-KT1**. Complete numeric records reside in [`../tables/All_Model_Metrics.csv`](../tables/All_Model_Metrics.csv) and per-family CSVs under [`../model_wise/`](../model_wise/).

---

## 1. XGBoost Classifier (Overall Best Model)

- **Architecture & Methodology:** Histogram-based gradient-boosted decision trees (`XGBClassifier`, `tree_method="hist"`) with second-order Taylor split regularization (`reg_alpha`, `reg_lambda`, `gamma`), depth/leaf constraints (`max_depth`, `min_child_weight`), column/row subsampling, and class-balance weighting (`scale_pos_weight`). Selected winner was post-hoc calibrated with Platt Sigmoid Scaling and threshold-tuned on validation (`t=0.63` Protocol B; `t=0.64` Protocol A).
- **Training & Hyperparameters:**
  - *Baseline (10 features, `t=0.50`):* `n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `scale_pos_weight=0.5267` (A) / `0.5306` (B). Duration: `11.61s` (A), `11.21s` (B).
  - *Tuned HPO (24 features, Protocol B winner):* `n_estimators=500` (`best_iteration=239` via early stopping 40), `max_depth=8`, `learning_rate=0.05`, `min_child_weight=10`, `subsample=0.9`, `colsample_bytree=0.6`, `gamma=0.1`, `reg_alpha=5.0`, `reg_lambda=1.0`, `max_delta_step=1`, `scale_pos_weight=0.5306`. Duration: `18.95s` (B), `21.26s` (A, `best_iteration=266`).
- **Held-Out Test Metrics:**
  - *Baseline Protocol A (`t=0.50`):* `Acc=0.6053`, `Prec=0.7314`, `Rec=0.5975`, `Spec=0.6190`, `F1=0.6577`, `BalAcc=0.6082`, `MCC=0.2086`, `ROC-AUC=0.6515`, `PR-AUC=0.7559`, `LogLoss=0.6556`, `Brier=0.2321`, `ECE=0.1218` (`TN=25,877, FP=15,928, FN=29,222, TP=43,378`).
  - *Baseline Protocol B (`t=0.50`):* `Acc=0.6299`, `Prec=0.7440`, `Rec=0.6557`, `Spec=0.5820`, `F1=0.6970`, `BalAcc=0.6189`, `MCC=0.2293`, `ROC-AUC=0.6661`, `PR-AUC=0.7728`, `LogLoss=0.6450`, `Brier=0.2269`, `ECE=0.1303` (`TN=23,283, FP=16,719, FN=25,514, TP=48,585`).
  - *Tuned Protocol A Raw (`t=0.50`):* `Acc=0.6646`, `BalAcc=0.6725`, `MCC=0.3324`, `ROC-AUC=0.7349`, `PR-AUC=0.8233`, `LogLoss=0.6065`, `Brier=0.2102`, `ECE=0.1145`.
  - *Tuned Protocol A + Platt (`t=0.64`):* `Acc=0.6787`, `Prec=0.7720`, `Rec=0.7005`, `Spec=0.6407`, `F1=0.7345`, `BalAcc=0.6706`, `MCC=0.3325`, `ROC-AUC=0.7349`, `PR-AUC=0.8233`, `LogLoss=0.5754`, `Brier=0.1966`, `ECE=0.0286` (`TN=26,786, FP=15,019, FN=21,744, TP=50,856`).
  - *Tuned Protocol B Raw (`t=0.50`):* `Acc=0.6896`, `Prec=0.8098`, `Rec=0.6822`, `Spec=0.7032`, `F1=0.7406`, `BalAcc=0.6927`, `MCC=0.3695`, `ROC-AUC=0.7632`, `PR-AUC=0.8504`, `LogLoss=0.5750`, `Brier=0.1970`, `ECE=0.1063` (`TN=28,130, FP=11,872, FN=23,548, TP=50,551`).
  - ***Tuned Protocol B + Platt (`t=0.63`, Selected Best):*** `Acc=0.6944`, `Prec=0.8059`, `Rec=0.6974`, `Spec=0.6889`, `F1=0.7477`, `MacroF1=0.6801`, `BalAcc=0.6931`, `MCC=0.3715`, **`ROC-AUC=0.7632`**, **`PR-AUC=0.8504`**, **`LogLoss=0.5439`**, **`Brier=0.1834`**, **`ECE=0.0076`** (`TN=27,556, FP=12,446, FN=22,424, TP=51,675`).
  - *Tuned Protocol B + Platt (`t=0.39`, F1-Opt):* `Acc=0.7105`, `Prec=0.7097`, `Rec=0.9378`, `Spec=0.2893`, `F1=0.8080`, `BalAcc=0.6136`, `MCC=0.3107` (`TN=11,571, FP=28,431, FN=4,606, TP=69,493`).
- **Top Features & SHAP:** Top baseline gain drivers (`recent_accuracy`, `previous_accuracy`, `elapsed_time`); top tuned SHAP drivers (`train_question_pass_rate`, `previous_accuracy`, `same_part_prior_accuracy`, `rt_vs_item_avg`, `train_bundle_pass_rate`).
- **Baseline Comparison & Observations:** Exceeds Majority Dummy ROC-AUC (`0.5000`) by `+0.2632` and Baseline XGBoost (`0.6661`) by `+0.0971` (DeLong $p < 10^{-300}$) with compact artifact size (`4.21 MB`) and ultra-low ECE (`0.0076`). Limitation: requires item-level priors from `TrainStatsEncoder` for cold-start items (mitigated cleanly via Laplace fallback to global training pass rate).

![Selected XGBoost CM](../model_wise/xgboost/cm_protocol_b_tuned_xgboost_platt_t063.png)

---

## 2. LightGBM Classifier

- **Architecture & Methodology:** Leaf-wise histogram gradient boosting (`LGBMClassifier`) with `class_weight="balanced"`.
- **Hyperparameters:**
  - *Baseline (`t=0.50`):* `n_estimators=200`, `num_leaves=31`, `max_depth=-1`, `learning_rate=0.05` (A) / `0.1` (B), `class_weight="balanced"`.
  - *Tuned HPO (24f):* `n_estimators=300` (`best_iteration=200` A / `297` B), `num_leaves=95`, `max_depth=-1`, `learning_rate=0.08`, `min_child_samples=50`, `subsample=0.9`, `colsample_bytree=0.8`, `reg_lambda=5.0`, `min_split_gain=0.1`, `class_weight="balanced"`.
- **Held-Out Test Metrics:**
  - *Baseline A:* `Acc=0.6028`, `F1=0.6533`, `BalAcc=0.6077`, `MCC=0.2074`, `ROC-AUC=0.6502`, `PR-AUC=0.7556`, `LogLoss=0.6568`, `Brier=0.2327`.
  - *Baseline B:* `Acc=0.6301`, `F1=0.6978`, `BalAcc=0.6184`, `MCC=0.2286`, `ROC-AUC=0.6654`, `PR-AUC=0.7725`, `LogLoss=0.6448`, `Brier=0.2268`.
  - *Tuned A (24f):* `Acc=0.6635`, `F1=0.7067`, `BalAcc=0.6726`, `MCC=0.3325`, `ROC-AUC=0.7338`, `PR-AUC=0.8228`, `LogLoss=0.6072`, `Brier=0.2106`.
  - *Tuned B (24f):* `Acc=0.6887`, `F1=0.7398`, `BalAcc=0.6918`, `MCC=0.3676`, `ROC-AUC=0.7624`, `PR-AUC=0.8498`, `LogLoss=0.5755`, `Brier=0.1972`.
- **Observations:** Fast training (`4.6s–9.5s`) and close runner-up to XGBoost (`-0.0008` ROC-AUC on Tuned Protocol B; DeLong baseline Protocol B $\Delta=0.00068$, $p=0.0038$), also serving as the fixed backbone for Experiments A–F feature ablation.

![Tuned LightGBM CM Protocol B](../model_wise/lightgbm/cm_protocol_b_tuned_lightgbm.png)

---

## 3. Random Forest Classifier

- **Architecture & Methodology:** Parallel ensemble of CART decision trees (`RandomForestClassifier`) with `class_weight="balanced"`.
- **Hyperparameters:**
  - *Baseline (`t=0.50`):* `n_estimators=100`, `max_depth=16`, `min_samples_split=20`, `min_samples_leaf=10`, `class_weight="balanced"`.
  - *Tuned HPO Protocol A:* `n_estimators=100`, `max_depth=12`, `min_samples_split=50`, `min_samples_leaf=15`, `max_features=0.6`, `bootstrap=False`.
  - *Tuned HPO Protocol B:* `n_estimators=150`, `max_depth=16`, `min_samples_split=50`, `min_samples_leaf=5`, `max_features=0.8`, `bootstrap=True`.
- **Held-Out Test Metrics:**
  - *Baseline A:* `Acc=0.6121`, `F1=0.6737`, `BalAcc=0.6051`, `MCC=0.2037`, `ROC-AUC=0.6475`, `PR-AUC=0.7509`, `LogLoss=0.6514`, `Brier=0.2300`.
  - *Baseline B:* `Acc=0.6378`, `F1=0.7108`, `BalAcc=0.6175`, `MCC=0.2291`, `ROC-AUC=0.6638`, `PR-AUC=0.7707`, `LogLoss=0.6401`, `Brier=0.2245`.
  - *Tuned A:* `Acc=0.6609`, `F1=0.7064`, `BalAcc=0.6676`, `MCC=0.3230`, `ROC-AUC=0.7286`, `PR-AUC=0.8181`, `LogLoss=0.6097`, `Brier=0.2115`.
  - *Tuned B:* `Acc=0.6963`, `F1=0.7528`, `BalAcc=0.6896`, `MCC=0.3665`, `ROC-AUC=0.7599`, `PR-AUC=0.8486`, `LogLoss=0.5695`, `Brier=0.1945`.
- **Observations & Limitations:** Achieves slightly higher raw accuracy (`0.6963`) than raw XGBoost (`0.6896`) at default `t=0.50` due to less aggressive negative calibration, but exhibits lower ROC-AUC (`0.7599` vs `0.7632`), lower Balanced Accuracy (`0.6896` vs `0.6931`), slowest training (`557.9s`), largest memory/disk footprint (`156–162 MB` baseline), and widest generalization gap (`+0.0642` Acc / `+0.0862` AUC).

![Tuned Random Forest CM Protocol B](../model_wise/random_forest/cm_protocol_b_tuned_random_forest.png)

---

## 4. Logistic Regression

- **Architecture & Methodology:** `Pipeline(StandardScaler(), LogisticRegression)` with L2 penalty and `class_weight="balanced"`.
- **Hyperparameters:** Baseline A `C=10.0`, Baseline B `C=1.0`; Tuned A & B `C=10.0`, `penalty="l2"`, `solver="saga"`, `max_iter=300`, `class_weight="balanced"`.
- **Held-Out Test Metrics:**
  - *Baseline A:* `Acc=0.6177`, `F1=0.6962`, `BalAcc=0.5911`, `MCC=0.1811`, `ROC-AUC=0.6268`, `PR-AUC=0.7256`, `LogLoss=0.6619`.
  - *Baseline B:* `Acc=0.6253`, `F1=0.7048`, `BalAcc=0.5984`, `MCC=0.1935`, `ROC-AUC=0.6329`, `PR-AUC=0.7375`, `LogLoss=0.6664`.
  - *Tuned A:* `Acc=0.6790`, `F1=0.7417`, `BalAcc=0.6617`, `MCC=0.3190`, `ROC-AUC=0.7185`, `PR-AUC=0.7981`, `LogLoss=0.6091`.
  - *Tuned B:* `Acc=0.6876`, `F1=0.7507`, `BalAcc=0.6719`, `MCC=0.3354`, `ROC-AUC=0.7385`, `PR-AUC=0.8275`, `LogLoss=0.6014`.
- **Observations & Limitations:** Extremely compact (`2.48 KB`) with near-zero train-test overfitting gap, yet consistently trails GBDTs by ~`0.025` ROC-AUC (`0.7385` vs `0.7632`) because linear log-odds cannot capture non-linear pacing/difficulty interactions (`elapsed_time` vs `train_question_avg_rt`).

![Tuned Logistic Regression CM Protocol B](../model_wise/logistic_regression/cm_protocol_b_tuned_logistic_regression.png)

---

## 5. Dummy Classifier & Additional Unsupervised Behavioral Models (`other_models/`)

- **Dummy Majority Baseline (`strategy="most_frequent"`):** Always predicts `is_correct=1`. Protocol A: `Acc=0.6346`, `Spec=0.0000`, `BalAcc=0.5000`, `MCC=0.0000`, `ROC-AUC=0.5000`, `LogLoss=5.0484`. Protocol B: `Acc=0.6494`, `Spec=0.0000`, `BalAcc=0.5000`, `MCC=0.0000`, `ROC-AUC=0.5000`, `LogLoss=4.8435`.
- **Unsupervised K-Means Behavioral Clustering (`behavioral_analysis_report.json`):** `k=5` across `8,767` students with $\ge 5$ interactions (`Silhouette = 0.5091`, `Calinski-Harabasz = 5035.43`, `Davies-Bouldin = 0.6745`), identifying distinct engagement/repeat-attempt archetypes without using target labels.
- **Unsupervised IsolationForest Anomaly Detection:** Evaluated on `50,000` sampled interactions (`contamination=0.05`, flagging `2,500` anomalous rapid/idle response behaviors).
