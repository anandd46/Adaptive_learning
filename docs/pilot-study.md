# Pilot Study Protocol

## 1. Objective
To validate the educational effectiveness of the Adaptive Learning Platform in a real-world setting using human subjects.

## 2. Prerequisites
- [ ] IRB / Institutional Ethics approval obtained.
- [ ] Consent forms distributed and signed.
- [ ] `RESEARCH_DATA_COLLECTION_ENABLED=true` set in production.
- [ ] Database backups configured and monitored.

## 3. Study Design
The study uses a controlled comparison:
- **Condition A (Control)**: Standard linear curriculum without adaptive recommendations.
- **Condition B (Adaptive)**: Adaptive learning paths with Explainable AI recommendations and LLM RAG tutoring.

Participants are assigned to conditions via the `ResearchStudyAssignment` model, allowing longitudinal tracking of learning outcomes.

## 4. Learning Outcomes
Genuine outcome measures are recorded in the `AssessmentOutcome` table, supporting:
- **Pre-Test**: Baseline mastery before the intervention.
- **Post-Test**: Mastery immediately after the intervention.
- **Retention Test**: Mastery evaluated after a designated delay (e.g., 2 weeks).

## 5. Data Flow
1. Participants interact with the platform.
2. Analytics events are logged into the production database.
3. At the end of the study period, the research admin executes `export_dataset.py`.
4. The dataset is pseudonymized, versioned (e.g., `REAL-PILOT-v1.0`), and stored locally.
5. `validate_dataset.py` is run to produce the Data Quality Report.
6. The `research/run_experiment.py` framework (from Phase 11) is directed to target this real dataset for statistical evaluation.

## 6. UAT (User Acceptance Testing)
Before launching the pilot, human UAT must be completed.
Execute scenarios defined in `docs/uat/test-cases.md`. Ensure edge cases like RAG fallback and LLM context limits are successfully validated by a QA analyst.

## 7. Reporting
The final pilot report will synthesize statistical outcomes, effect sizes (Cohen's d), UAT results, and human feedback. All research reports must strictly distinguish between **Observational Evidence** and **Causal Evidence**.
