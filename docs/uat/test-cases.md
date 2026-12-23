# UAT Test Cases (User Acceptance Testing)

## Student Workflows

### UAT-STU-001: Login and Access Dashboard
- **Role**: Student
- **Feature**: Authentication & Dashboard
- **Precondition**: Student account exists.
- **Steps**:
  1. Login with student credentials.
  2. Navigate to dashboard.
- **Expected Result**: Dashboard loads successfully showing enrolled courses, progress, and pending study plans.
- **Status**: NOT_RUN

### UAT-STU-002: View Explainable Recommendations
- **Role**: Student
- **Feature**: Explainability (Phase 8)
- **Precondition**: Student has an active recommendation.
- **Steps**:
  1. Click on "Why was this recommended?" on a learning path item.
- **Expected Result**: Explanation panel opens showing SHAP or Rule-based attributions.
- **Status**: NOT_RUN

### UAT-STU-003: LLM RAG Grounding Fallback
- **Role**: Student
- **Feature**: LLM Tutor & RAG
- **Precondition**: Tutor is active.
- **Steps**:
  1. Ask the tutor a question explicitly outside the scope of the course material.
- **Expected Result**: Tutor responds with a state indicating "insufficient context" to answer grounded in course material.
- **Status**: NOT_RUN

## Teacher Workflows

### UAT-TCH-001: Inspect Student Profile & Insights
- **Role**: Teacher
- **Feature**: Instructor Dashboard (Phase 10)
- **Precondition**: Teacher is authorized for the student's course.
- **Steps**:
  1. Navigate to class list.
  2. Click on a specific student.
- **Expected Result**: Student's detailed insights, knowledge gaps, and recent interactions load successfully.
- **Status**: NOT_RUN

### UAT-TCH-002: View Knowledge Graph Validations
- **Role**: Teacher
- **Feature**: Knowledge Graph (Phase 9)
- **Precondition**: Topic exists with prerequisites.
- **Steps**:
  1. Open Course editor.
  2. View Knowledge Graph layout.
- **Expected Result**: Graph loads, showing prerequisite relationships visually.
- **Status**: NOT_RUN
