# Research Protocol Template

**Study Title:** [Study Title]
**Study ID:** [Study ID]
**Principal Investigator:** [Researcher Name]
**Institution:** [Institution Name]
**Contact:** [Contact]

## 1. Background
One-size-fits-all education fails students because different learners have different mastery levels.

## 2. Research Objectives
To evaluate whether adaptive learning paths and explainable recommendations improve learning gains compared to non-adaptive sequences.

## 3. Research Questions
1. Do explainable recommendations increase mastery?
2. Does RAG-powered tutoring improve retention?

## 4. Participants & Eligibility
- **Target Population:** Adult learners.
- **Inclusion Criteria:** Consented students enrolled in the platform.
- **Exclusion Criteria:** Students who withdraw consent or lack pre-test data.

## 5. Study Conditions
- **Control:** Non-adaptive linear path.
- **Explainable Adaptive:** Personalized paths with SHAP-based explanations.

## 6. Procedure
1. **Consent:** Students sign the consent form.
2. **Pre-Test:** Baseline assessment.
3. **Learning Period:** 4 weeks of platform usage.
4. **Post-Test:** Final assessment.
5. **Retention Test:** Optional follow-up after 2 weeks.

## 7. Data Collected
- Assessment Outcomes (Pre/Post scores).
- Platform Interaction Events (Time spent, retry counts).
- Explanation Interaction.

## 8. Privacy & Pseudonymization
Direct identifiers (Name, Email) are stripped during extraction. A secure SHA-256 `participant_id` is used.

## 9. Risks & Benefits
- **Risks:** Minimal risk. Data breach mitigated via hashing.
- **Benefits:** Personalized tutoring.

## 10. Withdrawal & Data Retention
Participants may withdraw at any time via `CONSENT_WITHDRAWN`. Data retention is [Retention Policy].

## 11. Institutional Approval
[PENDING INSTITUTIONAL APPROVAL - DO NOT EXECUTE PILOT UNTIL APPROVED]
