# Methodology

This section outlines the research methodology used to evaluate the Explainable AI-Powered Adaptive Learning Platform. 
The study is designed as a randomized controlled trial (RCT) embedded within the platform's native architecture.

## Participants
Participants are drawn from the platform's user base, contingent on explicit `CONSENT_GRANTED` statuses in the `ResearchConsent` table. 

## Conditions
1. **Control:** Standard linear progression.
2. **Adaptive:** AI-driven path recommendations.
3. **Explainable Adaptive:** Recommendations accompanied by SHAP feature-contribution charts.

## Measures
- **Pre-Test:** Baseline knowledge.
- **Post-Test:** Final mastery.
- **Engagement:** Time on task, interaction with explainability components.
