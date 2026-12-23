# Experimental Design

## Protocol
The study executes over a predefined period controlled by the `ResearchStudy` model.
1. Registration & Consent.
2. Initial Pre-Test Assessment (`AssessmentOutcome`).
3. Random Assignment to Condition (`ResearchStudyAssignment`).
4. Learning Period (Logging of `LearningEvent`).
5. Final Post-Test Assessment (`AssessmentOutcome`).

## Data Governance
All data is pseudonymized using SHA-256 hashing prior to extraction via `export_dataset.py`.
