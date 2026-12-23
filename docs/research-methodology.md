# Research Methodology

## 1. Research Objectives
To scientifically evaluate the individual components and the integrated adaptive learning platform, focusing on prediction accuracy, recommendation relevance, explainability faithfulness, graph structural validity, and RAG retrieval quality.

## 2. Research Questions
- **RQ1 — Prediction**: How accurately can the system predict learner outcomes?
- **RQ2 — Adaptive Recommendation**: Does adaptive recommendation prioritize appropriate learning topics compared with simpler baselines?
- **RQ3 — Learning Progress**: Does adaptive intervention produce better simulated learning progress than non-adaptive strategies?
- **RQ4 — Explainability**: How faithfully and consistently do explanations represent the underlying decision process?
- **RQ5 — RAG**: How relevant and grounded are retrieved educational resources?
- **RQ6 — Knowledge Graph**: Does prerequisite-aware sequencing improve the logical ordering of learning concepts?

## 3. Dataset
The framework supports real and synthetic datasets. Currently, synthetic datasets are used for pipeline validation. Datasets are documented via manifests that track versions, collection methods, and real/synthetic tags.

## 4. Data Preparation
Raw interaction logs are processed into engineered features. For learner interaction data, temporal and student-level splitting strategies are employed to prevent data leakage.

## 5. Models
Evaluated models include Logistic Regression, Random Forest, and XGBoost.

## 6. Adaptive Strategy
Recommendations are evaluated on their ability to target diagnosed knowledge gaps while respecting knowledge graph prerequisites.

## 7. Baselines
- **Random Baseline**: Uniform random selection among valid topics.
- **Popularity Baseline**: Select topics with the highest historical interaction frequency.
- **Non-Adaptive / Static Baseline**: Follow a fixed curriculum sequence.

## 8. Knowledge Graph
Evaluated using structural checks: cycle count (must be zero for DAGs), self-loop count, duplicate-edge count, and blocked prerequisite count.

## 9. Explainability
Evaluated by checking explanation consistency with model outputs, SHAP sign consistency, and ranking stability across controlled conditions.

## 10. RAG
Evaluated using context sufficiency detection, citation completeness, and retrieved chunk relevance (using constructed ground-truth evaluation datasets where applicable).

## 11. Experimental Conditions
- **Condition A**: Traditional / static learning
- **Condition B**: Adaptive learning
- **Condition C**: Adaptive + Explainability
- **Condition D**: Adaptive + Knowledge Graph
- **Condition E**: Adaptive + RAG Tutor
- **Condition F**: Full Integrated System

## 12. Metrics
- **Prediction**: Accuracy, Precision, Recall, F1, ROC-AUC.
- **Recommendation**: Precision@K, Recall@K, Hit Rate.
- **Graph**: Sequence validity rate, blocked prerequisite count.
- **Explainability**: Top feature overlap, sign consistency.

## 13. Statistical Analysis
Tests include paired t-tests, Mann-Whitney U, and McNemar, paired with effect sizes (Cohen's d, odds ratio) and 95% confidence intervals.

## 14. Reproducibility
All experiments require fixed seeds, store configuration manifests, and log the runtime environment to guarantee deterministic reproduction where external APIs permit.

## 15. Threats to Validity
- **Internal**: Use of synthetic data; simulation assumptions may not hold.
- **External**: Absence of real students; domain-specific curriculum limitation.
- **Construct**: Mastery score used as a proxy for actual learning.
- **Statistical**: Potential for small sample sizes or distributional assumptions not being met.

## 16. Limitations
Synthetic learner interactions demonstrate pipeline behavior and structural correctness rather than real educational effectiveness. Simulated outcomes must be treated as engineering validation, not pedagogical evidence.
