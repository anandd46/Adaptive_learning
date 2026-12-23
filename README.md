# Explainable AI-Powered Adaptive Learning Platform
### Using Learning Analytics and Large Language Models for Personalized Education

**Created and Built by Anand D**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI%200.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/frontend-React%2018%20%2B%20TypeScript-61DAFB.svg)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/database-PostgreSQL%2016-336791.svg)](https://www.postgresql.org/)
[![ChromaDB](https://img.shields.io/badge/vector--store-ChromaDB%200.5+-orange.svg)](https://www.trychroma.com/)
[![Docker Compose](https://img.shields.io/badge/deployment-Docker%20Compose-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Backend Tests: 694 passed](https://img.shields.io/badge/backend%20tests-694%20passed%20%7C%200%20failed%20%7C%201%20skipped-brightgreen.svg)](backend/tests/)
[![Frontend Tests: PASS](https://img.shields.io/badge/frontend%20tests-PASS%20%7C%200%20errors-brightgreen.svg)](frontend/)
[![Pilot Status: Ready](https://img.shields.io/badge/pilot%20infrastructure-READY%20(Software%20Complete)-blue.svg)](#current-completion-status)
[![Real Pilot: Pending](https://img.shields.io/badge/human%20pilot-PENDING%20(No%20Data%20Collected)-orange.svg)](#important-status-distinction)

---

## ⚠️ Important Status Distinction

> [!IMPORTANT]
> **PLEASE READ BEFORE REVIEWING OR USING THIS SYSTEM**
>
> | Dimension | Status | Meaning |
> |---|---|---|
> | **Software & Engineering Architecture** | ✅ **COMPLETE** | All 14 software engineering phases are fully implemented, typed, tested, and operational. |
> | **Automated Quality Assurance** | ✅ **PASSING** | 694 backend tests pass (1 skipped), frontend builds with 0 errors, Vitest passes, strict TypeScript passes. |
> | **Pilot Operational Infrastructure** | ✅ **PILOT READY** | Consent tracking, audit logging, study configurations, incident tracking, pseudonymous exports, and validation scripts are operational. |
> | **Manual Human UAT** | ⏳ **PENDING / NOT RUN** | Human user acceptance testing has not yet been executed with live users. |
> | **Institutional Ethics Approval (IRB)** | ⏳ **PENDING** | No formal institutional review board submission or approval has taken place. |
> | **Real-World Learner Pilot** | ⏳ **NOT CONDUCTED** | No real human learners have participated in an educational trial using this platform. |
> | **Real Learner Research Data** | ⏳ **NONE COLLECTED** | Current repository data is 100% **SYNTHETIC** or developer demo data. `RESEARCH_DATA_COLLECTION_ENABLED=false` by default. |
> | **Educational Effectiveness Claims** | ⏳ **NOT VALIDATED** | No claim of proven educational efficacy, grade improvement, or learning gain is made or supported by real data. |
>
> **Automated software test passes demonstrate system correctness, schema integrity, and algorithmic stability. They do NOT constitute evidence of educational effectiveness.**

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. README Purpose — What, Why, Who, When, Where, How](#2-readme-purpose)
- [3. Problem Statement](#3-problem-statement)
- [4. Motivation — Why This Project Was Built](#4-motivation--why-this-project-was-built)
- [5. Project Objectives](#5-project-objectives)
- [6. Project Scope](#6-project-scope)
- [7. Key Features](#7-key-features)
- [8. How the Platform Works — The 9 AI Layers](#8-how-the-platform-works--the-9-ai-layers)
- [9. End-to-End Architecture](#9-end-to-end-architecture)
- [10. Data Flow](#10-data-flow)
- [11. End-to-End Learner Journey](#11-end-to-end-learner-journey)
- [12. Teacher Workflow](#12-teacher-workflow)
- [13. Research Workflow](#13-research-workflow)
- [14. Technology Stack](#14-technology-stack)
- [15. Why Each Technology Is Used](#15-why-each-technology-is-used)
- [16. Project Directory Structure](#16-project-directory-structure)
- [17. Database Design & Entity Relationships](#17-database-design--entity-relationships)
- [18. API Overview](#18-api-overview)
- [19. Detailed 14-Phase Development History](#19-detailed-14-phase-development-history)
- [20. Phase Completion Matrix](#20-phase-completion-matrix)
- [21. Research Questions](#21-research-questions)
- [22. Research Evaluation Framework](#22-research-evaluation-framework)
- [23. Security & Privacy](#23-security--privacy)
- [24. Data Governance](#24-data-governance)
- [25. Testing & Quality Assurance](#25-testing--quality-assurance)
- [26. Deployment & MLOps](#26-deployment--mlops)
- [27. Research Operations](#27-research-operations)
- [28. Pilot Readiness](#28-pilot-readiness)
- [29. Current Completion Status](#29-current-completion-status)
- [30. Software Complete vs Research Complete](#30-software-complete-vs-research-complete)
- [31. Limitations](#31-limitations)
- [32. Future Work](#32-future-work)
- [33. Installation & Setup](#33-installation--setup)
- [34. Running the Application](#34-running-the-application)
- [35. Testing](#35-testing)
- [36. Configuration Reference](#36-configuration-reference)
- [37. Research Artifacts](#37-research-artifacts)
- [38. Who Can Use This Platform?](#38-who-can-use-this-platform)
- [39. Key Contributions of the Platform](#39-key-contributions-of-the-platform)
- [40. FAQ](#40-faq)
- [41. Glossary](#41-glossary)
- [42. Research Integrity Statement](#42-research-integrity-statement)
- [43. Final Audit Results](#43-final-audit-results)
- [44. Final Conclusion](#44-final-conclusion)
- [45. Documentation](#45-documentation)
- [46. Contributing](#46-contributing)
- [47. License](#47-license)
- [48. EdNet-KT1 Dataset Integration, ML Training and Evaluation](#ednet-kt1-dataset-integration-ml-training-and-evaluation)
- [Summary & Author Attribution](#summary)

---

## 1. Project Overview

The **Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models for Personalized Education** is an enterprise-grade, research-ready, open-source educational intelligence system created and built by **Anand D**.

The platform is designed to support **personalized, adaptive, explainable, and grounded learning** by connecting continuous learning evidence with multi-factor pedagogical decision engines and state-of-the-art AI interactions. Unlike simple chatbot wrappers or isolated predictive models, this platform unifies 17 foundational capabilities into an end-to-end educational architecture:

1. **Learning Analytics**: Real-time event ingestion and multi-dimensional mastery estimation using exponential moving averages and cognitive weighting.
2. **Knowledge Gap Detection**: Multi-signal detection engine identifying severe, high-priority learning gaps before failure occurs.
3. **Machine Learning**: Predictive modeling (Logistic Regression, Random Forest, XGBoost) estimating quiz drop-off and struggle likelihood.
4. **Adaptive Recommendation**: Multi-factor scoring combining mastery deficits, gap priority, prerequisite readiness, engagement signals, and ML predictions.
5. **Adaptive Learning Paths**: Dynamic sequencing of curriculum topics tailored to the individual learner's current mastery state.
6. **Study Planning**: Automated generation of daily and weekly goal-directed study plans with granular activity time allocations.
7. **Large Language Model Tutoring**: Interactive, multi-provider (Google Gemini, OpenAI, Ollama) Socratic tutoring, progressive hints, and practice quizzes.
8. **Retrieval-Augmented Generation (RAG)**: Document-grounded instructional responses with section citations and strict hallucination prevention.
9. **Explainable AI (XAI)**: Dual-level explanations delivering student-friendly rationales alongside SHAP feature attributions and mathematical evidence.
10. **Knowledge Graphs**: Directed Acyclic Graph (DAG) prerequisite modeling with topological sorting, cycle detection, and dynamic readiness calculation.
11. **Instructor Dashboards**: Real-time classroom telemetry, student roster monitoring, at-risk filtering, and pedagogical intervention tools.
12. **Student Insights**: Comprehensive metacognitive dashboards showing mastery distribution, active gaps, learning paths, and recommended actions.
13. **Research Evaluation**: Statistical evaluation harness supporting 5 formal Research Questions (RQ1, RQ2, RQ4, RQ5, RQ6) across standard benchmarks and ablations.
14. **Security & RBAC**: Strict role-based access control (Student, Teacher, Admin, Research Admin) with resource ownership enforcement and secure headers.
15. **MLOps & Deployment Foundations**: Docker Compose multi-container topology, Nginx reverse proxy, automated migrations, health checks, and request telemetry.
16. **Research Data Governance**: Formal consent tracking (`CONSENT_GRANTED` / `CONSENT_WITHDRAWN`), SHA-256 pseudonymization, and direct identifier stripping.
17. **Pilot Readiness Infrastructure**: Controlled assessment delivery, incident anomaly tracking, study assignment matrices, and validation runbooks.

---

## 2. README Purpose

This document serves as the **single comprehensive source of truth for the entire project**, providing transparent answers to key evaluative questions:

### What?
* **What is this project?** An open-source research and engineering platform designed to investigate how Learning Analytics, Machine Learning, Knowledge Graphs, and Large Language Models can be harmonized to deliver personalized, explainable, and grounded education.
* **What does the platform do?** It tracks granular learning interactions, estimates topic mastery, identifies hidden knowledge gaps, predicts learner struggle, adapts learning pathways and study plans, provides conversational Socratic tutoring grounded in verified curriculum texts, and explains every pedagogical decision to both students and educators.
* **What technologies does it use?** FastAPI, React 18, TypeScript, PostgreSQL, SQLAlchemy, ChromaDB, scikit-learn, XGBoost, SHAP, NetworkX, Google Gemini, OpenAI, Ollama, Docker, and Nginx.
* **What are its major subsystems?** Core Auth, Learning Events & Sessions, Analytics Engine, Knowledge Gap Engine, ML Pipeline, Adaptive Engine, LLM Tutor Service, RAG Vector Service, Explainability Service, Knowledge Graph Engine, Presentation Dashboards, and Research Operations.
* **What are the 14 development/research phases?** Foundation (1), Analytics (2), Gaps (3), ML (4), Adaptive (5), Tutor (6), RAG (7), Explainability (8), Knowledge Graph (9), Dashboards (10), Research Framework (11), Production Deployment (12), Pilot Readiness (13), and Research Operations (14).
* **What is currently complete?** All software engineering, database schemas, API routers, frontend components, unit tests, integration tests, and pilot operational infrastructure across all 14 phases are 100% complete and passing.
* **What is still pending?** Institutional Ethics Approval (IRB), real participant recruitment, live human UAT execution, conducting the real-world learner pilot, collecting authentic learner outcomes, and validating real-world educational efficacy.

### Why?
* **Why was this platform built?** To solve the fundamental limitations of modern edtech: static "one-size-fits-all" courseware, black-box AI recommendations that alienate educators, ungrounded LLM hallucinations, and isolated predictive models that do not take pedagogical prerequisites into account.
* **Why combine these technologies?** Because no single technology solves adaptive education alone. Learning analytics provides historical context; machine learning predicts near-term risks; knowledge graphs enforce curriculum logic; adaptive algorithms orchestrate interventions; LLMs provide fluid human interaction; RAG bounds responses to truth; and explainability builds trust.

### Who?
* **Who is the intended student/learner?** Self-directed or enrolled students who need personalized practice, clear explanations of why certain topics are recommended, and on-demand Socratic tutoring without hallucinated advice.
* **Who is the teacher/instructor?** Educators who require cohort-level analytics, early identification of at-risk students, inspection of active knowledge gaps, and transparent algorithmic rationales behind student recommendations.
* **Who is the researcher/research administrator?** Educational data scientists and learning science researchers conducting controlled trials (A/B testing), evaluating algorithmic ablations, and managing compliant, pseudonymous data exports.
* **Who manages the system?** System administrators managing deployments, environment configurations, container infrastructure, database backups, and security policies.
* **What role-based permissions exist?** Fine-grained RBAC enforces strict separation across `student`, `teacher`, `admin`, and `research_admin` roles.

### When?
* **Project Progression**: The project progressed through 14 structured engineering phases from initial database foundation to production deployment, pilot instrumentation, and publication preparation.
* **Current Completion State**: The software implementation is fully complete, frozen, and verified by 694 backend tests and end-to-end frontend verification.
* **Future Work Timeline**: Real-world educational trials, human UAT, and empirical publication will occur after formal institutional ethics clearance.

### Where?
Major subsystems reside cleanly within the workspace:
* **Backend**: [`backend/app/`](backend/app/) (API routers, models, services, repositories)
* **Frontend**: [`frontend/src/`](frontend/src/) (React components, pages, hooks, state management)
* **Analytics**: [`backend/app/analytics/`](backend/app/analytics/) (Mastery estimation, session analytics)
* **Machine Learning**: [`backend/app/ml/`](backend/app/ml/) (Feature engineering, training pipelines, model persistence)
* **Adaptive Engine**: [`backend/app/adaptive/`](backend/app/adaptive/) (Recommendation scoring, path generation, difficulty scaling)
* **Tutor & LLM**: [`backend/app/llm/`](backend/app/llm/) (Prompt templates, provider abstraction, Socratic conversation)
* **RAG**: [`backend/app/rag/`](backend/app/rag/) (Chunking, vector embeddings, semantic retrieval, citations)
* **Explainability**: [`backend/app/explainability/`](backend/app/explainability/) (Rule explanations, SHAP feature contributions)
* **Knowledge Graph**: [`backend/app/knowledge_graph/`](backend/app/knowledge_graph/) (DAG traversal, prerequisite validation, readiness)
* **Research**: [`research/`](research/) & [`backend/app/research/`](backend/app/research/) (Evaluation harnesses, templates, demo banks)
* **Deployment**: [`docker-compose.yml`](docker-compose.yml), [`frontend/Dockerfile`](frontend/Dockerfile), [`backend/Dockerfile`](backend/Dockerfile)

### How?
* **How does a learner interact with the system?** Learners complete assessments, study resources, converse with the AI tutor, follow adaptive learning paths, and complete tailored study plans.
* **How is learner data transformed into analytics?** Learning events (`quiz_submission`, `content_view`, etc.) update rolling mastery estimates using decay-weighted exponential moving averages.
* **How are knowledge gaps detected?** A multi-signal heuristic compares topic mastery, repeated failure rates, and time-on-task against confidence thresholds to flag severe, high-priority gaps.
* **How are predictions generated?** Offline-trained classifiers (XGBoost, Random Forest, Logistic Regression) ingest 15+ student behavioral features to output struggle and drop-off probabilities.
* **How are recommendations generated?** A hybrid scoring function computes a weighted sum of mastery deficits, gap priorities, prerequisite readiness, engagement decay, and ML risk scores.
* **How is difficulty adapted?** Dynamic difficulty scaling adjusts recommended content difficulty up or down based on recent quiz streaks and mastery thresholds.
* **How does the LLM tutor use learner context?** Every tutor prompt is dynamically injected with the learner's active mastery level, open knowledge gaps, and current difficulty tier.
* **How does RAG ground responses?** User queries retrieve semantic chunks from ChromaDB; LLM prompts enforce strict boundaries: *answer solely using the retrieved text and provide citations; if context is insufficient, explicitly state so*.
* **How does explainability work?** Every recommendation returns both a human-readable rule rationale ("Recommended because your mastery in Recursion is 35%") and SHAP feature importance values showing exact numerical contributions.
* **How does the knowledge graph influence prerequisite readiness?** Directed graph traversal computes topological prerequisite paths. If a student has not mastered upstream prerequisites, downstream topics receive low readiness scores and are withheld.
* **How are research datasets governed?** User registration does not imply research participation. Explicit `ResearchConsent` records must be active; exports strip direct identifiers and map students to SHA-256 pseudonymous participant codes.
* **How is security handled?** JWT bearer authentication, Argon2/bcrypt password hashing, strict SQL parameterized queries, CORS restrictions, HSTS, security headers, and structured JSON logs that never record sensitive tokens or query payloads.

#### How is privacy handled?
The platform enforces strict privacy safeguards: direct identifiers (names, emails, IP addresses) are stripped before research export, passwords use Argon2/bcrypt hashing, and sensitive query tokens are never logged to console or disk.

#### How is consent separated from normal registration?
Standard account registration allows learners to use the educational platform for studying, but **does NOT grant research consent**. Research data inclusion requires an explicit, separate `ResearchConsent` agreement (`CONSENT_GRANTED`). If a student declines or withdraws consent (`CONSENT_WITHDRAWN`), their data is automatically excluded from research exports.

#### How is synthetic data distinguished from real research data?
All current repository data is explicitly labeled with `SYNTHETIC` or `DEMO` provenance tags. Synthetic datasets generated via `scripts/generate_data.py` simulate 5 learner archetypes for code verification and developer testing only. Production research data collection is guarded by `RESEARCH_DATA_COLLECTION_ENABLED=false`.

#### How are unsupported scientific claims prevented?
The platform documentation explicitly separates software engineering completion from empirical educational validation. No claims of improved test scores, learning gains, or causal outcomes are made without live human trials under formal IRB ethics approval.

#### How are tests used to establish software correctness?
Automated test suites (694 backend tests, Vitest component tests, TypeScript type checking, and ESLint) establish that APIs fulfill data contracts, mathematical scoring formulas execute properly without runtime errors, DAGs prevent cycles, and RBAC security rules reject unauthorized callers.

#### Why do automated tests not constitute educational effectiveness validation?
Automated tests prove that software executes in accordance with its engineering specification. However, only randomized controlled trials (RCTs) or quasi-experimental studies with live human learners can measure whether pedagogical interventions genuinely improve comprehension, learning velocity, or knowledge retention.

---

## 3. Problem Statement

Modern educational technology continues to struggle with fundamental structural challenges that limit its effectiveness in real-world learning environments:

### The Challenge of Personalized Education at Scale

1. **One-Size-Fits-All Learning**: Traditional educational platforms deliver uniform, linear instructional sequences that fail to account for the reality that **learners have drastically different mastery levels, learning paces, and baseline preparations**.
2. **Hidden Knowledge Gaps**: Learners frequently struggle with advanced concepts not because of the topic itself, but because of **hidden knowledge gaps in fundamental prerequisite concepts** that remain undetected by standard aggregate gradebooks.
3. **Difficulty Identifying Prerequisite Weaknesses**: Standard assessment systems report summative scores (e.g., 65% on an exam) without decomposing performance into prerequisite dependency graphs, leaving both learners and instructors blind to root causes.
4. **Lack of Continuous Learner-Level Analytics**: In most platforms, learning analytics are post-hoc, aggregated periodically rather than computed continuously at the interaction level to drive immediate interventions.
5. **Difficulty Translating Learning Data into Actionable Recommendations**: While modern platforms log vast quantities of clickstream data, they struggle to translate raw telemetry into prioritized, pedagogically sound learning actions.
6. **Opaque ML Predictions**: Early warning systems and machine learning models often operate as "black boxes." When an algorithm flags a student as "at-risk" without explaining the underlying factors, instructors cannot design targeted interventions, and students lose trust in the platform.
7. **Generic AI Tutoring**: Standard LLM-based tutoring chatbots lack awareness of the student's mastery profile, delivering generic, textbook-style answers rather than personalized pedagogical scaffolding.
8. **LLM Hallucination Risk**: Unconstrained Large Language Models regularly invent facts, cite non-existent papers, or introduce conceptual errors that can actively misinform learners during study.
9. **Lack of Curriculum/Prerequisite Awareness**: Standalone LLMs generate content without understanding the hierarchical curriculum structure, frequently suggesting advanced material before foundational concepts are understood.
10. **Difficulty Giving Instructors a Complete Learner View**: Instructors are overwhelmed by disconnected data silos, lacking a unified view that connects individual mastery, active gaps, and recommended actions.
11. **Disconnect Between Adaptive Recommendations and Explainability**: When adaptive algorithms recommend a study activity, learners are rarely told *why* it was chosen, leading to low compliance and decision fatigue.
12. **Lack of Rigorous Evaluation and Research Instrumentation**: Most commercial AI learning tools are not built with the rigorous logging, ablation harnesses, consent controls, and pseudonymous export frameworks required for sound scientific research.

> [!NOTE]
> This platform is **designed to address**, **aims to address**, and **provides an engineering framework for** solving these structural challenges. It does **not** claim to have solved them in empirical reality; rather, it provides the end-to-end software architecture required to study and address them scientifically.

---

## 4. Motivation — Why This Project Was Built

### The Central Insight

The foundational architectural principle of this platform is:

> **Use learner evidence to understand the learner, use models to estimate learning-related states, use adaptive logic to choose appropriate learning actions, use LLMs to provide interactive instruction, use RAG to ground instructional responses, use explainability to make decisions understandable, and use knowledge graphs to represent prerequisite relationships.**

No single technological component is sufficient for personalized education:
* A **Large Language Model** is fluent and conversational, but prone to hallucination, unaware of curriculum prerequisites, and lacking memory of learner mastery.
* A **Machine Learning Model** can predict struggle and drop-off, but cannot engage the learner conversationally, explain its internal logic in natural language, or structure an entire curriculum.
* A **Rule-Based Engine** enforces pedagogical guardrails and prerequisite constraints, but cannot hold an open-ended Socratic dialogue or adapt dynamically to nuanced student questions.
* A **Knowledge Graph** models concept dependencies with mathematical rigor, but cannot generate dynamic practice exercises or evaluate natural language answers.

### Architectural Principle: Separation of Concerns

The platform rigorously separates five distinct operational paradigms:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Deterministic / Rule-Based Logic (Pedagogical Guardrails)               │
│    • Computes mastery thresholds, gap severity, and candidate filtering     │
├─────────────────────────────────────────────────────────────────────────────┤
│ 2. Statistical / Machine Learning Prediction (Empirical Estimation)         │
│    • Predicts risk probabilities, struggle likelihood, and feature weights  │
├─────────────────────────────────────────────────────────────────────────────┤
│ 3. Graph-Based Reasoning (Curriculum Structure)                             │
│    • Enforces topological DAG constraints, cycles, and prerequisite readiness│
├─────────────────────────────────────────────────────────────────────────────┤
│ 4. Retrieval-Augmented Generation (Grounding & Truth)                       │
│    • Retrieves authoritative curriculum chunks to eliminate hallucinations  │
├─────────────────────────────────────────────────────────────────────────────┤
│ 5. Large Language Model Generation (Pedagogical Delivery)                   │
│    • Delivers Socratic dialogue, multi-tier hints, and friendly explanations│
└─────────────────────────────────────────────────────────────────────────────┘
```

**Large Language Models do NOT decide recommendations, calculate mastery, or determine curriculum sequences.** The adaptive decision engine remains fully deterministic, auditable, and grounded in learning analytics.

---

## 5. Project Objectives

### Software & Engineering Objectives

1. **Learner Modeling**: Architect a robust learner profile tracking multi-topic mastery, engagement recency, practice streaks, and behavioral attributes.
2. **Learning Analytics**: Build a streaming event-processing layer calculating decay-weighted mastery updates and session duration telemetry.
3. **Knowledge Gap Detection**: Implement an evidence-based gap detection engine categorizing gaps by severity (critical, moderate, minor) and pedagogical priority.
4. **Machine Learning Prediction**: Engineer an ML pipeline training, comparing, and persisting Logistic Regression, Random Forest, and XGBoost models for learner risk estimation.
5. **Adaptive Recommendation**: Construct a hybrid multi-factor recommendation engine combining mastery deficits, gap priorities, prerequisite readiness, engagement signals, and ML predictions.
6. **Difficulty Adaptation**: Build dynamic difficulty adjustment scaling challenge levels across beginner, intermediate, and advanced tiers based on rolling accuracy.
7. **Learning Path Generation**: Implement topological path sequencing that orders target competencies while respecting strict prerequisite dependencies.
8. **Study Plan Generation**: Automate the creation of goal-directed daily and weekly study schedules with balanced activity type allocations (concept, practice, quiz, review).
9. **Personalized AI Tutoring**: Implement an LLM service with provider abstraction (Google Gemini, OpenAI, Ollama) supporting Socratic dialogue, progressive hints, and quizzes.
10. **RAG-Based Grounded Responses**: Integrate ChromaDB vector search to retrieve verified curriculum chunks, enforce section citations, and detect insufficient context.
11. **Explainable AI (XAI)**: Build a multi-tier explainability layer generating both natural-language rationales and SHAP feature importance attributions for every algorithmic action.
12. **Prerequisite-Aware Knowledge Graphs**: Implement a NetworkX-backed DAG engine with cycle detection, BFS traversal, and dynamic mastery readiness calculations.
13. **Instructor Insights**: Deliver a responsive teacher dashboard with cohort-level analytics, student rosters, at-risk filters, and individual deep-dive profiles.
14. **Research Evaluation Framework**: Implement an experimental evaluation harness supporting 5 formal research questions, baseline comparisons, and statistical testing.
15. **Research Data Governance**: Implement strict consent management (`CONSENT_GRANTED`/`CONSENT_WITHDRAWN`), SHA-256 pseudonymization, and privacy-preserving export controls.
16. **Production Security & Observability**: Deliver Docker Compose infrastructure, Nginx reverse proxy, structured JSON logging, request IDs, and readiness health checks.
17. **Pilot-Readiness Infrastructure**: Build assessment bank management, incident tracking, study assignment logic, and operational verification runbooks.

### Research Objectives (Dependent on Future Real-World Human Trials)

* **RO1**: Empirically evaluate whether multi-factor adaptive recommendations improve learning gains compared to static or popularity-based baselines.
* **RO2**: Measure the impact of dual-level explainability (rule + SHAP) on student trust, cognitive load, and recommendation compliance.
* **RO3**: Quantify the reduction in factual hallucination achieved by RAG-grounded tutoring compared to ungrounded LLM responses in computer science curricula.
* **RO4**: Investigate the predictive accuracy of gradient-boosted models versus baseline logistic regression in identifying at-risk students from early session telemetry.
* **RO5**: Assess whether graph-enforced prerequisite readiness accelerates topic mastery compared to unconstrained self-sequenced study.

---

## 6. Project Scope

### In Scope (Fully Implemented & Verified in Software)

- Complete backend implementation across 14 development phases using FastAPI and SQLAlchemy.
- Complete frontend single-page application using React 18, TypeScript, Tailwind CSS, and Vite.
- Complete analytics, mastery estimation, and gap detection pipelines.
- Complete offline ML training, evaluation, persistence, and inference pipeline.
- Complete hybrid adaptive recommendation, difficulty scaling, and study plan generation engine.
- Complete LLM tutor service supporting Gemini, OpenAI, and Ollama with prompt safety filters.
- Complete RAG vector pipeline with document ingestion (PDF/TXT/MD), section chunking, and ChromaDB retrieval.
- Complete explainability service generating natural-language rationales and SHAP feature contributions.
- Complete Knowledge Graph engine with NetworkX DAG validation, cycle detection, and readiness traversal.
- Complete instructor dashboards, student insight pages, and interactive knowledge graph visualizer (`@xyflow/react`).
- Complete research evaluation harness (RQ1, RQ2, RQ4, RQ5, RQ6) with statistical testing functions (t-test, Cohen's d).
- Complete research data governance: consent tracking, pseudonymous participant mapping, and manifest generation.
- Complete production deployment configuration: Docker Compose, Nginx reverse proxy, health checks, JSON logging.
- Complete test suite: **694 backend tests passing**, frontend Vitest passing, zero lint errors, successful production build.

### Out of Scope / Not Yet Validated (Pending Future Real-World Research)

- **Real-World Educational Effectiveness**: No claim of proven learning gain, grade improvement, or retention enhancement in real human populations.
- **Completed Human UAT**: Manual user acceptance testing with live students and instructors has not been conducted.
- **Completed Human Pilot Study**: No live cohort of students has used the platform for educational credit or coursework.
- **Institutional / Ethics Approval**: No formal IRB protocol submission or approval has occurred.
- **Real Learner Data**: Current repository datasets are 100% synthetic or developer test data.
- **Causal Claims**: No causal relationships between platform interventions and educational outcomes have been empirically established.
- **Continuous Online Retraining**: Models are versioned and dynamically loaded; automated streaming retraining in production is deliberately out of scope for stability.

---

## 7. Key Features

### Student Experience
* **Metacognitive Dashboard**: High-level mastery breakdown across topics, recent learning events, and active knowledge gap alerts.
* **Adaptive Learning Path**: Real-time sequenced topic roadmap dynamically adapted to current mastery and prerequisite readiness.
* **Personalized Study Plans**: Daily and weekly task schedules balancing concept review, coding practice, and quiz assessments.
* **Socratic AI Tutor**: Interactive dialogue that guides students through problem-solving steps without prematurely revealing answers.
* **Progressive Multi-Tier Hints**: Request level-1 conceptual hints, level-2 algorithmic hints, or level-3 code scaffold hints.
* **RAG-Grounded Answers & Citations**: Verifiable textbook citations accompanying tutor responses, ensuring factual curriculum accuracy.
* **Transparent Algorithmic Explanations**: Click "Why is this recommended?" to inspect plain-English explanations and contributing factors.
* **Interactive Knowledge Graph Visualizer**: Explore the curriculum prerequisite map, inspect topic mastery, and verify prerequisite readiness.

### Teacher Experience
* **Cohort-Level Dashboard**: Real-time telemetry on active students, average class mastery, at-risk student counts, and common gaps.
* **At-Risk Student Filtering**: Flag students with declining accuracy, prolonged inactivity, or critical knowledge gaps.
* **Individual Learner Deep Dive**: Drill down into individual student profiles, inspecting historical events, mastery distribution, and study plan adherence.
* **Curriculum Knowledge Gap Heatmaps**: Identify challenging curriculum topics where multiple students have active knowledge gaps.
* **Explainable Intervention Support**: Inspect both rule-based rationales and SHAP feature contributions before scheduling 1-on-1 interventions.

### Research & Admin Experience
* **Research Admin Dashboard**: Monitor active pilot studies, participant enrollment, incident telemetry, and data collection status.
* **Explicit Consent Lifecycle**: Track versioned consent records (`CONSENT_GRANTED`, `CONSENT_WITHDRAWN`) with automatic audit trails.
* **Privacy-Preserving Data Export**: One-click generation of research bundles with SHA-256 pseudonymization, stripping all direct identifiers.
* **Automated Data Quality Validation**: Automated verification checking for orphan records, missing timestamps, and negative durations.
* **Experiment & Ablation Harness**: Run reproducible evaluations comparing full adaptive logic against Random, Popularity, and Static baselines.

---

## 8. How the Platform Works — The 9 AI Layers

To make the system fully understandable to reviewers, educators, and developers, the AI architecture is organized into **9 distinct layers**, each answering a specific pedagogical question:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ Layer 1 — Analytics: What has the learner done?                            │
│           • Raw event streaming, session durations, clickstream logging     │
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 2 — Mastery: What does the learner appear to know?                    │
│           • Exponential moving average (EMA) score across curriculum topics │
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 3 — Knowledge Gaps: Where does the learner appear to struggle?        │
│           • Multi-signal heuristic flagging severe, high-priority gaps      │
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 4 — ML Prediction: What does the model estimate?                      │
│           • Gradient-boosted classifiers predicting struggle & drop-off risk│
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 5 — Adaptive Engine: What learning action is most appropriate?        │
│           • Multi-factor scoring prioritizing candidate learning actions    │
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 6 — Knowledge Graph: What prerequisites matter?                       │
│           • Directed Acyclic Graph ensuring prerequisite mastery readiness  │
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 7 — LLM Tutor: How is instruction delivered conversationally?         │
│           • Socratic dialogue, progressive hints, and adaptive practice     │
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 8 — RAG: How is supporting content retrieved and verified?            │
│           • Semantic vector search in ChromaDB providing cited grounding    │
├─────────────────────────────────────────────────────────────────────────────┤
│ Layer 9 — Explainability: Why was this specific decision made?              │
│           • Rule rationales and SHAP feature contributions for trust & audit│
└─────────────────────────────────────────────────────────────────────────────┘
```

### Layer 1 — Analytics: What Has the Learner Done?
The learner interacts with the platform by answering quiz questions, viewing concept notes, and completing practice exercises. The system logs append-only `LearningEvent` records capturing event type, topic ID, score, duration, and session context.

### Layer 2 — Mastery: What Does the Learner Appear to Know?
Rather than relying on simple lifetime averages, the analytics engine maintains a continuous `TopicMastery` estimate ($0.0 \le \text{mastery} \le 1.0$) using an Exponential Moving Average (EMA) with recency weighting and temporal decay:
$$\text{Mastery}_{t} = \alpha \cdot \text{Score}_{t} + (1 - \alpha) \cdot \text{Mastery}_{t-1}$$
This ensures recent performance is weighted appropriately while retaining historical stability.

### Layer 3 — Knowledge Gaps: Where Does the Learner Appear to Struggle?
When a student's mastery in a topic drops below threshold $\theta_{\text{mastery}} = 0.60$, or when repeated quiz failures occur ($\ge 2$ consecutive attempts $< 50\%$), the gap detection engine creates or updates a `KnowledgeGap` record. Each gap is assigned:
* **Severity**: `critical` (mastery $< 0.40$), `moderate` ($0.40 \le \text{mastery} < 0.60$), or `minor`.
* **Priority**: Integer score (1–10) determined by gap severity, consecutive failures, and curriculum centrality.

### Layer 4 — ML Prediction: What Does the Model Estimate?
Trained offline on learner behavioral features (mastery average, accuracy variance, study frequency, hint requests), machine learning models (XGBoost, Random Forest, Logistic Regression) predict:
* **Struggle Likelihood**: Probability that the student will fail their next assessment on topic $T$.
* **Drop-off Likelihood**: Probability of session abandonment based on interaction intervals.

### Layer 5 — Adaptive Engine: What Learning Action Is Most Appropriate?
The adaptive engine evaluates all eligible candidate topics using a composite hybrid scoring function:
$$\text{Score}(T) = w_m \cdot (1 - M_T) + w_g \cdot G_T + w_p \cdot P_T + w_e \cdot E_T + w_{ml} \cdot \hat{y}_{ml}$$
Where $M_T$ is current mastery, $G_T$ is normalized gap priority, $P_T$ is prerequisite readiness, $E_T$ is engagement recency decay, and $\hat{y}_{ml}$ is ML struggle risk. The topic with the highest composite score is selected for recommendation, learning paths, or study plans.

### Layer 6 — Knowledge Graph: What Prerequisites Matter?
A topic cannot be effectively learned if its foundational prerequisites are missing. The Knowledge Graph models curriculum concepts as nodes and directed edges as prerequisite relationships. If student mastery across upstream parent nodes is below $\theta_{\text{prereq}} = 0.70$, the prerequisite readiness $P_T$ drops, penalizing the topic's score and preventing premature exposure.

### Layer 7 — LLM Tutor: How Is Instruction Delivered?
When the student enters the tutor interface, the LLM service delivers conversational guidance. System prompts inject the student's mastery state, active gaps, and recommended difficulty. The tutor adopts a **Socratic pedagogical persona**, asking guiding questions, offering analogies, and providing progressive 3-tier hints rather than giving direct solutions.

### Layer 8 — RAG: How Is Supporting Content Retrieved?
To eliminate factual hallucination, user queries are routed through ChromaDB. Dense semantic search retrieves the top-$K$ most relevant document chunks from verified curriculum materials. The LLM is instructed: *"Answer solely based on the retrieved context. Provide section citations. If the retrieved context is insufficient, state clearly that the text does not contain the answer."*

### Layer 9 — Explainability: Why Was This Decision Made?
Trust is paramount in education. For every recommendation, prediction, and gap flag, the explainability service generates:
1. **Student Explanation**: A clear, empowering natural-language explanation (e.g., *"We recommend practicing Recursion because your recent quiz accuracy was 35% and it is a prerequisite for Dynamic Programming."*).
2. **Teacher / Technical Explanation**: A detailed breakdown of feature weights, mathematical inputs, and SHAP feature importance values showing exactly how each factor influenced the model.

---

## 9. End-to-End Architecture

```text
Learner Interaction
        ↓
Learning Events / Assessments
        ↓
Learning Analytics
        ↓
Mastery Estimation
        ↓
Knowledge Gap Detection
        ↓
ML Prediction
        ↓
Adaptive Learning Engine
        ↓
Learning Path / Study Plan / Recommendation
        ↓
LLM Tutor
        ↓
RAG Retrieval + Grounding
        ↓
Explainability + Evidence
        ↓
Student / Teacher / Research Interfaces
```

### Knowledge Graph Dependency & Readiness Flow

```text
Knowledge Graph
   ↓
Prerequisite Relationships
   ↓
Readiness / Dependency Reasoning
   ↓
Adaptive Learning Path
```

### Component Responsibility Map

| Architectural Layer | Core Responsibilities | Key Backend Modules | Key Frontend Views |
|---|---|---|---|
| **Data & Storage** | Relational data persistence, audit logging, vector storage | PostgreSQL, SQLAlchemy, ChromaDB | N/A (Infrastructure) |
| **Analytics Layer** | Event streaming, session duration, rolling mastery | `app.analytics.engine`, `app.analytics.mastery` | `DashboardPage.tsx` |
| **Knowledge Gap Layer** | Multi-signal gap detection, severity & priority scoring | `app.api.v1.knowledge_gaps` | `DashboardPage.tsx`, `TeacherStudentProfile.tsx` |
| **ML Layer** | Feature engineering, risk prediction, model persistence | `app.ml.feature_engineering`, `app.ml.prediction` | `TeacherDashboardPage.tsx` |
| **Adaptive Layer** | Hybrid scoring, difficulty scaling, paths & study plans | `app.adaptive.scoring`, `app.adaptive.engine` | `LearningPathPage.tsx`, `StudyPlanPage.tsx` |
| **LLM Tutor Layer** | Provider abstraction, Socratic dialogue, progressive hints | `app.llm.service`, `app.llm.prompts`, `app.llm.factory` | `TutorPage.tsx` |
| **RAG Layer** | Document ingestion, chunking, semantic search, citations | `app.rag.service`, `app.rag.vector_store` | `TutorPage.tsx` |
| **Explainability Layer** | Dual-level explanations, SHAP feature attributions | `app.explainability.service`, `app.explainability.explainers` | `ExplanationPanel.tsx`, `FeatureContributionChart.tsx` |
| **Knowledge Graph** | NetworkX DAG traversal, cycle checks, readiness scoring | `app.knowledge_graph.service`, `app.knowledge_graph.traversal` | `KnowledgeGraphPage.tsx` (`@xyflow/react`) |
| **Presentation Layer** | Single-page application, responsive views, role-based UI | FastAPI API Routers (`/api/v1/*`) | React 18, Tailwind CSS, React Query |
| **Research Layer** | Consent tracking, pseudonymous exports, ablation testing | `app.research.*`, `research.eval.*` | `ResearchAdminDashboard.tsx` |

---

## 10. Data Flow

```text
Raw Learning Activity
        ↓
Events / Sessions
        ↓
Analytics Features
        ↓
Mastery
        ↓
Knowledge Gaps
        ↓
ML Features / Predictions
        ↓
Adaptive Decisions
        ↓
Learning Path / Study Plan
```

### Detailed Information Transformations

1. **Activity to Event**: A student answers a 5-question quiz on "Binary Trees". The client submits answers to `POST /api/v1/events`.
2. **Event to Analytics**: The analytics engine updates the student's `TopicMastery` for "Binary Trees" from $0.72 \to 0.45$ following multiple errors.
3. **Mastery to Knowledge Gap**: The gap engine detects that mastery is now below $0.60$ and consecutive failures $= 2$. It creates a `KnowledgeGap` with `severity='moderate'` and `priority=7`.
4. **Analytics to ML Features**: Feature engineering transforms historical events into a feature vector (mean mastery $= 0.52$, failure streak $= 2$, time-on-task $= 420\text{s}$, hint requests $= 3$).
5. **Feature Vector to ML Prediction**: The persisted XGBoost classifier outputs `struggle_probability = 0.81`.
6. **Inputs to Adaptive Engine**: The adaptive scoring engine pulls the active gap, the ML risk score, current mastery, and checks the Knowledge Graph for "Binary Trees" prerequisites (Pointers $\to$ Structs $\to$ Trees). All prerequisites are met ($\text{readiness} = 1.0$).
7. **Adaptive Decision Output**: "Binary Trees Review" scores highest ($0.88$). The engine generates a prioritized `Recommendation` and inserts a targeted task into the student's `StudyPlan`.
8. **Context Injection to LLM Tutor**: When the student opens the tutor, the conversation context includes: *"Topic: Binary Trees, Mastery: 0.45, Active Gap: moderate, Recommended Difficulty: beginner"*.
9. **RAG Grounding**: When the student asks *"How does tree balancing work?"*, ChromaDB retrieves chunks from textbook sections `3.2 AVL Trees`. The LLM synthesizes an explanation citing `[Section 3.2, p. 114]`.
10. **Explainability Generation**: The student clicks *"Why this activity?"*. `RuleExplainer` returns: *"Recommended because your mastery in Binary Trees dropped to 45% with 2 recent quiz struggles"*, while `SHAPExplainer` provides exact numerical feature weights.
11. **Research Data Export**: If `ResearchConsent` is active, the session data is scrubbed of direct identifiers, hashed into `PARTICIPANT_7a8f9c`, and exported into the research dataset bundle.

---

## 11. End-to-End Learner Journey

```text
Learner
  ↓
Registration / Authentication
  ↓
Learning Activity
  ↓
Events + Sessions + Assessments
  ↓
Learning Analytics
  ↓
Mastery Estimation
  ↓
Knowledge Gap Detection
  ↓
ML Prediction
  ↓
Prerequisite / Knowledge Graph Reasoning
  ↓
Adaptive Recommendation
  ↓
Difficulty / Learning Path
  ↓
Study Plan
  ↓
LLM Tutor
  ↓
RAG-Grounded Support
  ↓
Explainability
  ↓
Dashboard Feedback
  ↓
New Learning Activity
  ↓
Continuous Learner Model Update
```

1. **Authentication**: Learner signs up (`POST /api/v1/auth/register`) and authenticates (`POST /api/v1/auth/login`).
2. **Baseline Assessment**: Learner takes an initial assessment or works through curriculum modules.
3. **Continuous Tracking**: The platform tracks learning events and study sessions in real time.
4. **Model Updates**: Analytics, mastery estimates, and knowledge gap evaluations trigger automatically on every submission.
5. **Adaptive Guidance**: The dashboard updates with tailored recommendations, updated learning paths, and refreshed daily study plans.
6. **Interactive Remediation**: The student uses the AI tutor for Socratic support, guided hints, and cited conceptual explanations.
7. **Transparent Feedback**: The student inspects algorithmic rationales, building metacognitive awareness of their own learning process.
8. **Feedback Loop**: Subsequent quiz successes raise topic mastery, close active knowledge gaps, advance the learning path, and unlock downstream prerequisite nodes.

---

## 12. Teacher Workflow

```text
Teacher
  ↓
Dashboard
  ↓
Learner Roster
  ↓
Student Profile
  ↓
Performance / Mastery
  ↓
Knowledge Gaps
  ↓
Recommendations
  ↓
Explainability
  ↓
Intervention / Instructional Insight
```

1. **Classroom Monitoring**: The instructor logs in and views the `TeacherDashboardPage`, examining cohort averages, total active students, and overall curriculum mastery.
2. **At-Risk Identification**: The instructor filters the roster by "At Risk" to isolate students experiencing significant failure streaks or severe knowledge gaps.
3. **Student Profile Inspection**: Clicking a student navigates to `TeacherStudentProfile`, displaying recent activity, mastery distributions, and pending recommendations.
4. **Algorithmic Audit**: The teacher reviews SHAP feature importance charts and rule explanations behind system recommendations.
5. **Human-in-the-Loop Intervention**: The teacher uses system insights to schedule 1-on-1 tutoring, adjust course assignments, or provide custom classroom support. **The platform supports teachers; it does not replace them.**

---

## 13. Research Workflow

```text
Study Definition
      ↓
Research Protocol
      ↓
Consent
      ↓
Study Assignment
      ↓
Assessment / Learning Events
      ↓
Dataset Validation
      ↓
Pseudonymous Export
      ↓
Experiment Execution
      ↓
Metrics
      ↓
Statistical Analysis
      ↓
Results
      ↓
Manuscript / Thesis
```

1. **Protocol Configuration**: Research administrators define a `ResearchStudy` record with protocol versions, experimental conditions (e.g., Control vs. Adaptive vs. Explainable), and assessment versions.
2. **Consent Enrollment**: Participants review formal information sheets and sign digital consent (`ResearchConsent`). Participation is strictly opt-in.
3. **Condition Assignment**: Consented participants are deterministically or randomly mapped to study conditions.
4. **Controlled Data Collection**: Pre-tests, intervention sessions, post-tests, and retention assessments are tracked under `assessment_outcomes`.
5. **Data Quality Audit**: Validation scripts verify dataset integrity (checking for missing timestamps, negative durations, and orphaned records).
6. **Privacy-Preserving Export**: Export scripts strip direct identifiers, map students to SHA-256 pseudonyms, and package data into immutable manifest bundles.
7. **Empirical Evaluation**: Researchers run evaluation harnesses (`prediction_eval.py`, `recommendation_eval.py`, `explainability_eval.py`, `rag_eval.py`, `graph_eval.py`) to compute metrics and statistical significance tests.
8. **Reporting & Publication**: Findings are compiled into pre-structured manuscript and thesis templates without manual data fabrication.

---

## 14. Technology Stack

### Frontend
* **Core Framework**: React 18 with TypeScript 5
* **Build Tooling**: Vite 5 (fast HMR, optimized tree-shaking production bundles)
* **Styling**: Tailwind CSS 3 (curated dark mode, responsive layouts, design tokens)
* **Server State Management**: `@tanstack/react-query` (React Query) for caching, optimistic updates, and background refetching
* **Graph Visualization**: `@xyflow/react` (React Flow) for interactive curriculum knowledge graph exploration
* **Iconography**: Lucide React
* **Testing**: Vitest, React Testing Library, jsdom
* **Code Quality**: ESLint, TypeScript (`tsc --noEmit`)

### Backend
* **Runtime**: Python 3.11+
* **Web Framework**: FastAPI 0.115+ (asynchronous ASGI, automatic OpenAPI documentation, high performance)
* **ORM & Database Toolkit**: SQLAlchemy 2.0 (mapped declarative models, async engine support)
* **Data Validation**: Pydantic v2 (strict type validation, fast Rust-based core serialization)
* **Database Migrations**: Alembic 1.13+ (declarative schema versioning)
* **ASGI Server**: Uvicorn (uvloop-backed high-throughput HTTP server)
* **HTTP Client**: HTTPX (async requests for LLM and external integrations)
* **Testing Suite**: Pytest, Pytest-Asyncio, HTTPX TestClient

### Database & Storage
* **Production Relational DB**: PostgreSQL 16 (ACID transactions, JSONB indexing, relational constraints)
* **Test Environment DB**: SQLite (in-memory and file-based execution with UUID compatibility layer)
* **Vector Store**: ChromaDB 0.5+ (dense vector embeddings, cosine distance similarity, local persistent volume)
* **Persistent Volumes**: Docker named volumes for PostgreSQL data, ChromaDB indices, and uploaded documents

### AI & Machine Learning
* **Predictive Classifiers**: scikit-learn (Logistic Regression, Random Forest), XGBoost (Gradient Boosting)
* **Explainability (XAI)**: SHAP (SHapley Additive exPlanations) for model-agnostic feature attributions
* **Graph Theory & DAGs**: NetworkX 3.2+ (topological sorting, cycle detection, BFS traversal)
* **Vector Embeddings**: Sentence-Transformers / ChromaDB default embeddings
* **Model Serialization**: Joblib, Pickle with versioned metadata envelopes

### LLM Providers (Pluggable Abstraction)
* **Google Gemini**: Gemini 1.5 Pro / Flash via Google Generative AI SDK
* **OpenAI**: GPT-4o / GPT-4o-mini via OpenAI SDK
* **Local / Private LLMs**: Ollama (Llama 3, Mistral, Qwen) for air-gapped or cost-free local inference
* **Fallback Handler**: Automatic graceful degradation between primary, secondary, and rule-based fallback providers

### DevOps & Infrastructure
* **Containerization**: Docker, Docker Compose
* **Web Server & Reverse Proxy**: Nginx (static asset serving, proxy pass, gzip compression, security headers)
* **CI/CD Automation**: GitHub Actions (linting, type checking, pytest, Vite build)
* **Observability**: Structured JSON logging, `X-Request-ID` tracing, `X-Process-Time-Ms` headers, `/health/live`, `/health/ready`

---

## 15. Why Each Technology Is Used

| Technology / Method | Why It Is Used |
|---|---|
| Learning Analytics | Understand learner behavior and performance |
| Logistic Regression | Interpretable predictive baseline |
| Random Forest | Non-linear predictive modeling |
| XGBoost | Strong gradient-boosting model |
| Adaptive Rules | Deterministic educational decision logic |
| LLM | Interactive personalized tutoring |
| RAG | Ground responses in retrieved learning material |
| SHAP | Explain model feature contributions |
| Knowledge Graph | Represent prerequisites and dependencies |
| PostgreSQL | Production relational storage |
| ChromaDB | Vector retrieval |
| React/TypeScript | Interactive frontend |
| FastAPI | Backend API layer |
| Docker | Reproducible deployment |
| GitHub Actions | Continuous integration |
| NetworkX | Graph validation and traversal |
| SQLAlchemy 2.0 | Declarative ORM providing robust relationship mapping and migration safety |
| Pydantic v2 | High-speed data parsing and strict schema contracts between frontend and backend |
| React Query | Eliminates manual state synchronization by handling server cache invalidation |
| React Flow (`@xyflow/react`) | Interactive canvas library ideal for rendering and navigating curriculum DAGs |
| Tailwind CSS | Utility-first CSS allowing design token management and accessible dark-mode styling |
| Google / OpenAI / Ollama SDKs | Pluggable provider abstraction ensuring zero vendor lock-in |
| Docker Compose | Multi-container orchestration ensuring uniform development and production environments |

---

## 16. Project Directory Structure

```text
Adaptive_Learning_LLMs/
├── .github/
│   └── workflows/
│       └── ci.yml                      # GitHub Actions CI workflow (lint, test, build)
├── backend/
│   ├── app/
│   │   ├── adaptive/                   # Phase 5: Adaptive Learning Engine
│   │   │   ├── difficulty.py           # Dynamic difficulty scaling logic
│   │   │   ├── engine.py               # Main adaptive orchestration engine
│   │   │   ├── learning_path.py        # Topological learning path generator
│   │   │   ├── scoring.py              # Multi-factor hybrid candidate scoring
│   │   │   └── study_plan.py           # Daily/weekly study plan generator
│   │   ├── analytics/                  # Phase 2: Learning Analytics
│   │   │   ├── engine.py               # Event ingestion & session processing
│   │   │   └── mastery.py              # Exponential moving average mastery updates
│   │   ├── api/
│   │   │   ├── v1/                     # Versioned API Routers
│   │   │   │   ├── adaptive.py         # /api/v1/students/me/recommendations, /learning-path
│   │   │   │   ├── auth.py             # /api/v1/auth/register, /login, /me
│   │   │   │   ├── events.py           # /api/v1/events, /api/v1/sessions
│   │   │   │   ├── explainability.py   # /api/v1/explain/students/me/..., /teacher/...
│   │   │   │   ├── knowledge_gaps.py   # /api/v1/students/me/knowledge-gaps
│   │   │   │   ├── knowledge_graph.py  # /api/v1/knowledge-graph/concepts, /relationships
│   │   │   │   ├── ml.py               # /api/v1/ml/models, /predict
│   │   │   │   ├── rag.py              # /api/v1/rag/documents, /search, /ask, /chat
│   │   │   │   ├── students.py         # /api/v1/students/me, /mastery, /profile
│   │   │   │   ├── teachers.py         # /api/v1/teacher/dashboard, /students
│   │   │   │   └── tutor.py            # /api/v1/tutor/chat, /explain, /hint, /quiz
│   │   │   └── router.py               # Main API v1 router aggregator
│   │   ├── explainability/             # Phase 8: Explainable AI Service
│   │   │   ├── explainers/
│   │   │   │   ├── rule_explainer.py   # Deterministic heuristic rationales
│   │   │   │   └── shap_explainer.py   # SHAP model feature attribution
│   │   │   ├── confidence.py           # Explanation confidence metrics
│   │   │   ├── evidence.py             # Recommendation evidence builder
│   │   │   ├── schemas.py              # XAI DTOs & response schemas
│   │   │   └── service.py              # Central explainability coordinator
│   │   ├── knowledge_graph/            # Phase 9: Curriculum Knowledge Graph
│   │   │   ├── constants.py            # Relationship types & default thresholds
│   │   │   ├── readiness.py            # Dynamic prerequisite readiness calculation
│   │   │   ├── repository.py           # Graph DB access layer
│   │   │   ├── schemas.py              # Node, edge, and traversal schemas
│   │   │   ├── seeding.py              # Canonical CS curriculum graph seeder
│   │   │   ├── service.py              # Graph manipulation & validation service
│   │   │   ├── traversal.py            # NetworkX BFS & topological traversals
│   │   │   └── validation.py           # DAG cycle detection & self-loop prevention
│   │   ├── llm/                        # Phase 6: LLM Tutor Service
│   │   │   ├── providers/
│   │   │   │   ├── gemini.py           # Google Gemini provider implementation
│   │   │   │   ├── ollama.py           # Local Ollama provider implementation
│   │   │   │   └── openai.py           # OpenAI provider implementation
│   │   │   ├── context.py              # Student mastery context assembler
│   │   │   ├── factory.py              # Pluggable provider factory
│   │   │   ├── fallback.py             # Graceful fallback handler
│   │   │   ├── prompts.py              # Socratic, hint, and quiz prompt templates
│   │   │   ├── safety.py               # Content & prompt-injection filters
│   │   │   └── service.py              # Central LLM tutor service
│   │   ├── ml/                         # Phase 4: Machine Learning Pipeline
│   │   │   ├── dataset.py              # Training dataset preparation
│   │   │   ├── evaluation.py           # Offline model evaluation (ROC-AUC, F1)
│   │   │   ├── feature_engineering.py  # 15+ student behavioral features
│   │   │   ├── models.py               # Logistic Regression, RF, XGBoost definitions
│   │   │   ├── persistence.py          # Model versioning & joblib serialization
│   │   │   ├── prediction.py           # Inference service & probability calibration
│   │   │   └── training.py             # Model training runner script
│   │   ├── models/
│   │   │   └── models.py               # Complete SQLAlchemy ORM database models
│   │   ├── rag/                        # Phase 7: RAG Retrieval Service
│   │   │   ├── chunking.py             # Section-aware markdown & text chunker
│   │   │   ├── context.py              # Retrieved context window constructor
│   │   │   ├── embeddings.py           # Dense vector embedding client
│   │   │   ├── ingestion.py            # Document parsing (PDF, TXT, MD)
│   │   │   ├── prompts.py              # Strict grounded answering prompts
│   │   │   ├── repositories.py         # Document & chunk relational repositories
│   │   │   ├── retrieval.py            # Top-K semantic similarity search
│   │   │   ├── safety.py               # Document safety & untrusted input boundaries
│   │   │   ├── schemas.py              # RAG request/response schemas
│   │   │   ├── service.py              # Central RAG orchestrator
│   │   │   └── vector_store.py         # ChromaDB client & in-memory test fallback
│   │   ├── repositories/               # Data access repositories
│   │   ├── schemas/                    # Pydantic v2 schemas
│   │   ├── config.py                   # Centralized application configuration
│   │   └── main.py                     # FastAPI application factory & middleware
│   ├── tests/
│   │   ├── api/                        # API route integration tests
│   │   │   ├── test_adaptive.py
│   │   │   ├── test_auth.py
│   │   │   ├── test_events.py
│   │   │   ├── test_explainability.py
│   │   │   ├── test_knowledge_graph.py
│   │   │   ├── test_ml.py
│   │   │   ├── test_rag.py
│   │   │   ├── test_sessions.py
│   │   │   └── test_tutor.py
│   │   └── unit/                       # Unit tests across all services
│   │       ├── test_adaptive_difficulty.py
│   │       ├── test_adaptive_scoring.py
│   │       ├── test_analytics.py
│   │       ├── test_explainability_service.py
│   │       ├── test_gap_detection.py
│   │       ├── test_knowledge_graph_service.py
│   │       ├── test_llm_service.py
│   │       ├── test_ml_pipeline.py
│   │       ├── test_rag_service.py
│   │       └── test_synthetic.py
│   ├── Dockerfile                      # Backend production container specification
│   └── requirements.txt                # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── components/                 # Reusable UI components
│   │   │   ├── explainability/         # XAI panels & charts
│   │   │   │   └── ExplanationPanel.tsx
│   │   │   ├── knowledge_graph/        # React Flow graph canvas
│   │   │   │   └── GraphCanvas.tsx
│   │   │   └── ui/                     # Layout, navigation, buttons, cards
│   │   │       ├── AppLayout.tsx
│   │   │       └── FeatureContributionChart.tsx
│   │   ├── pages/                      # Application route pages
│   │   │   ├── dashboard/
│   │   │   │   ├── DashboardPage.tsx   # Student overview & metrics
│   │   │   │   ├── KnowledgeGraphPage.tsx # Interactive curriculum graph
│   │   │   │   ├── LearningPathPage.tsx # Sequenced learning pathway
│   │   │   │   └── StudyPlanPage.tsx   # Daily & weekly study schedule
│   │   │   ├── teacher/
│   │   │   │   ├── TeacherDashboardPage.tsx # Cohort metrics & at-risk flags
│   │   │   │   ├── TeacherStudentProfile.tsx # Individual student deep dive
│   │   │   │   └── TeacherStudentsPage.tsx  # Searchable student roster
│   │   │   ├── tutor/
│   │   │   │   └── TutorPage.tsx       # AI conversational tutor interface
│   │   │   └── ResearchAdminDashboard.tsx # Pilot telemetry & consent manager
│   │   ├── services/                   # Frontend API client services
│   │   ├── types/                      # TypeScript interface declarations
│   │   ├── App.tsx                     # React Router routes & providers
│   │   ├── index.css                   # Tailwind CSS styling tokens
│   │   └── main.tsx                    # Application entry point
│   ├── Dockerfile                      # Frontend multi-stage Nginx container
│   ├── nginx.conf                      # Production Nginx reverse proxy configuration
│   ├── package.json                    # Node dependencies & scripts
│   └── vite.config.ts                  # Vite build configuration
├── research/                           # Research evaluation & publication assets
│   ├── demo_assessment_bank.json       # Demo assessment bank (Development Only)
│   ├── eval/                           # Formal experiment runners
│   │   ├── explainability_eval.py      # RQ4 evaluation runner
│   │   ├── graph_eval.py               # RQ6 evaluation runner
│   │   ├── prediction_eval.py          # RQ1 evaluation runner
│   │   ├── rag_eval.py                 # RQ5 evaluation runner
│   │   └── recommendation_eval.py      # RQ2 evaluation runner
│   ├── publication/
│   │   ├── manuscript-template.md      # IEEE/ACM styled research manuscript draft
│   │   └── README.md                   # Publication preparation guide
│   └── templates/
│       └── research-report.md          # Comprehensive study reporting template
├── docs/                               # Architectural & protocol documentation
│   ├── consent-and-privacy.md          # Privacy architecture & consent model
│   ├── consent-form-template.md        # Participant informed consent form template
│   ├── deployment.md                   # Production deployment runbook
│   ├── participant-information-template.md # Participant info sheet template
│   ├── pilot-readiness-checklist.md    # 10-point pilot launch checklist
│   ├── pilot-readiness-report.md       # Operational verification audit report
│   ├── research-protocol-template.md   # Formal IRB/ethics protocol template
│   ├── security.md                     # Security controls & threat model
│   └── thesis/                         # Full academic thesis chapters
│       ├── experimental-design.md      # Methodology & condition definitions
│       ├── future-work.md              # Long-term academic research roadmap
│       ├── implementation.md           # Deep architectural implementation chapter
│       ├── limitations.md              # Honest research & system limitations
│       ├── methodology.md              # Scientific methodology chapter
│       └── results-template.md         # Empirical results reporting template
├── notebooks/
│   └── phase4_ml_training.py           # Standalone ML training script
├── scripts/
│   ├── eda_summary.py                  # Exploratory Data Analysis script
│   └── generate_data.py                # Synthetic learner data generator
├── docker-compose.yml                  # Complete multi-service orchestration
└── README.md                           # This single comprehensive documentation page
```

---

## 17. Database Design & Entity Relationships

The relational database architecture is defined in [`backend/app/models/models.py`](backend/app/models/models.py) using SQLAlchemy 2.0 declarative mappings. It is organized into **7 coherent entity groups**:

```text
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│      User       │◀─────▶│     Student     │◀─────▶│     Teacher     │
└─────────────────┘       └─────────────────┘       └─────────────────┘
         │                         │                         │
         ▼                         ▼                         ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ ResearchConsent │       │  TopicMastery   │       │ TeacherClassMap │
└─────────────────┘       └─────────────────┘       └─────────────────┘
                                   │
                                   ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│  KnowledgeGap   │◀─────▶│ Recommendation  │◀─────▶│ RecEvidence     │
└─────────────────┘       └─────────────────┘       └─────────────────┘
                                   │
                                   ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│   StudyPlan     │◀─────▶│  StudyPlanItem  │       │ LearningPath    │
└─────────────────┘       └─────────────────┘       └─────────────────┘
                                   │
                                   ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ LLMConversation │◀─────▶│   LLMMessage    │       │ RAGDocument     │
└─────────────────┘       └─────────────────┘       └─────────────────┘
                                   │                         │
                                   ▼                         ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│    KGNode       │◀─────▶│     KGEdge      │       │    RAGChunk     │
└─────────────────┘       └─────────────────┘       └─────────────────┘
```

### Entity Groups

1. **Authentication & Core Users**:
   - `User`: System-wide account holding email, hashed password, role (`student`, `teacher`, `admin`, `research_admin`), active flag, and timestamps.
   - `Student`: Learner profile linked 1-to-1 with `User`, storing target grade, current streak, learning style preference, and aggregate accuracy.
   - `Teacher`: Instructor profile linked 1-to-1 with `User`, managing classroom assignments.
2. **Learning Events & Analytics**:
   - `LearningEvent`: Immutable, append-only log of granular learner interactions (`quiz_submission`, `content_view`, `hint_request`, `search`) with scores and durations.
   - `LearningSession`: Time-bounded study sessions tracking start time, end time, total minutes, and activity counts.
   - `TopicMastery`: Rolling mastery estimate ($0.0 \le \text{mastery} \le 1.0$), confidence score, attempt count, and last-tested timestamp per student per topic.
3. **Adaptive Recommendations & Knowledge Gaps**:
   - `KnowledgeGap`: Detected learning deficits storing topic ID, gap severity (`critical`, `moderate`, `minor`), priority (1–10), consecutive failures, and status (`active`, `resolved`).
   - `Recommendation`: Tailored pedagogical actions storing candidate topic, recommended difficulty, action type (`review`, `practice`, `quiz`, `tutor`), composite score, and status (`pending`, `accepted`, `completed`).
   - `RecommendationEvidence`: Granular factor attributions supporting XAI displays (factor name, weight, SHAP value, human explanation).
   - `StudyPlan` & `StudyPlanItem`: Daily and weekly structured schedules with specific duration allocations per topic.
   - `LearningPath` & `LearningPathNode`: Sequenced curriculum roadmaps showing locked, available, and completed milestones.
4. **LLM Conversational Tutoring**:
   - `LLMConversation`: Chat session entity linking student, topic, conversation type (`tutor`, `explain`, `hint`, `quiz`), and initial learner context snapshot.
   - `LLMMessage`: Individual chat turn storing role (`user`, `assistant`, `system`), text content, token usage, and latency.
5. **RAG Vector Document Store**:
   - `RAGDocument`: Uploaded curriculum reference documents (PDF, Markdown, TXT) with title, content hash, ingestion status, and metadata.
   - `RAGChunk`: Extracted document passages with section headers, chunk text, token counts, and ChromaDB vector IDs.
6. **Curriculum Knowledge Graph**:
   - `KnowledgeGraphNode`: Concept entities storing concept key, title, description, domain, difficulty, and provenance source (`DEMO`, `TEACHER`, `ADMIN`).
   - `KnowledgeGraphEdge`: Directed prerequisite relationships storing source node, target node, relationship type (`PREREQUISITE_FOR`, `PART_OF`, `RELATED_TO`), and weight.
7. **Research Governance & Pilot Operations**:
   - `ResearchConsent`: Explicit participant consent records tracking user ID, consent form version, status (`CONSENT_GRANTED`, `CONSENT_WITHDRAWN`), and timestamp.
   - `ResearchParticipant`: Secure mapping table linking internal `student_id` to an immutable, external pseudonymous string (`participant_id`).
   - `ResearchStudy`: Pilot study configuration entity storing study name, protocol version, status (`DRAFT`, `READY`, `ACTIVE`, `COMPLETED`), and condition mapping.
   - `ResearchStudyAssignment`: Mapping of pseudonymous participants to specific experimental conditions (`CONTROL`, `ADAPTIVE`, `EXPLAINABLE_ADAPTIVE`).
   - `AssessmentOutcome`: Pre-test, post-test, and retention assessment score records.
   - `Assessment` & `AssessmentQuestion`: Version-controlled assessment banks for standardized evaluation.
   - `PilotIncident`: Operational issue tracking logging component outages, LLM rate limits, or data anomalies.

### Key Database Design Decisions

* **UUID Primary Keys**: All entities utilize RFC 4122 UUID primary keys (`UUIDMixin`), preventing sequential ID enumeration attacks.
* **SQLite / PostgreSQL Compatibility**: A custom SQLAlchemy type decorator dynamically serializes UUIDs as native PostgreSQL UUIDs or SQLite strings, ensuring 100% test compatibility across engines without modifying application logic.
* **JSONB Extensibility**: Telemetry payloads, feature snapshots, and LLM context snapshots use JSON/JSONB columns, allowing flexible schema evolution without complex migration locks.
* **Cascading Soft & Hard Deletes**: User accounts cascade deletions safely while research logs preserve pseudonymous auditability.

---

## 18. API Overview

All API endpoints are prefixed with `/api/v1` and fully documented via FastAPI's interactive Swagger UI (`/docs`) and ReDoc (`/redoc`).

### Subsystem API Endpoints

| Subsystem | HTTP Method & Path | Description | Authorized Roles |
|---|---|---|---|
| **Auth** | `POST /api/v1/auth/register` | Register a new user account | Public |
| | `POST /api/v1/auth/login` | Authenticate and obtain JWT bearer token | Public |
| | `GET /api/v1/auth/me` | Fetch authenticated user details and role | Any Authenticated |
| **Events & Sessions** | `POST /api/v1/events` | Record a granular learning interaction event | Student |
| | `GET /api/v1/events` | Retrieve learner event history with pagination | Student |
| | `POST /api/v1/sessions` | Start a new learning session | Student |
| | `PATCH /api/v1/sessions/{id}` | Close or update an active learning session | Student |
| **Student Analytics** | `GET /api/v1/students/me` | Fetch learner profile and summary stats | Student |
| | `GET /api/v1/students/me/profile` | Detailed profile with streak and preferences | Student |
| | `POST /api/v1/students/me/profile/refresh` | Force recalculation of learner aggregates | Student |
| | `GET /api/v1/students/me/mastery` | Retrieve mastery scores across all topics | Student |
| | `GET /api/v1/students/me/mastery/{topic_id}` | Retrieve granular mastery for a specific topic | Student |
| | `GET /api/v1/students/me/performance` | Longitudinal performance analytics and history | Student |
| **Teacher Analytics** | `GET /api/v1/teacher/dashboard` | Cohort-level overview, averages, at-risk count | Teacher, Admin |
| | `GET /api/v1/teacher/students` | Filterable and searchable student roster | Teacher, Admin |
| | `GET /api/v1/teacher/students/{id}` | Detailed individual student profile deep dive | Teacher, Admin |
| **Knowledge Gaps** | `GET /api/v1/students/me/knowledge-gaps` | List active knowledge gaps for current student | Student |
| | `POST /api/v1/students/me/knowledge-gaps/detect` | Trigger immediate gap detection run | Student |
| | `GET /api/v1/teacher/students/{id}/knowledge-gaps`| Inspect active gaps for a specific student | Teacher, Admin |
| **Machine Learning** | `GET /api/v1/ml/models` | List persisted models and performance metrics | Any Authenticated |
| | `POST /api/v1/ml/predict` | Generate real-time struggle and drop-off risks | Student, Teacher |
| | `POST /api/v1/ml/train` | Trigger offline training pipeline execution | Admin |
| **Adaptive Engine** | `GET /api/v1/students/me/recommendations` | Get active prioritized learning recommendations | Student |
| | `POST /api/v1/students/me/recommendations/generate`| Generate fresh multi-factor recommendations | Student |
| | `GET /api/v1/students/me/learning-path` | Get dynamically sequenced learning path | Student |
| | `GET /api/v1/students/me/study-plan` | Retrieve current daily or weekly study plan | Student |
| | `POST /api/v1/students/me/study-plan/generate` | Generate optimized study schedule | Student |
| | `GET /api/v1/teacher/students/{id}/recommendations`| Inspect recommendations for a student | Teacher, Admin |
| **LLM Tutor** | `POST /api/v1/tutor/chat` | Send message to Socratic AI tutor | Student |
| | `POST /api/v1/tutor/explain` | Request targeted concept explanation | Student |
| | `POST /api/v1/tutor/hint` | Request progressive 3-tier hints | Student |
| | `POST /api/v1/tutor/generate-quiz` | Generate customized practice questions | Student |
| **RAG Service** | `POST /api/v1/rag/documents` | Upload and ingest curriculum document (PDF/MD) | Teacher, Admin |
| | `GET /api/v1/rag/documents` | List all ingested curriculum documents | Any Authenticated |
| | `GET /api/v1/rag/documents/{id}` | Get status and chunk count of document | Any Authenticated |
| | `DELETE /api/v1/rag/documents/{id}` | Delete document and remove vector embeddings | Admin |
| | `POST /api/v1/rag/search` | Execute semantic vector search across chunks | Any Authenticated |
| | `POST /api/v1/rag/ask` | Ask question with grounded text synthesis | Any Authenticated |
| | `POST /api/v1/rag/chat` | RAG-grounded conversational turn with citations | Student |
| **Explainability** | `GET /api/v1/explain/students/me/gaps/{topic_id}` | Explanation for why a gap was flagged | Student |
| | `GET /api/v1/explain/students/me/recommendations/{id}` | Plain-English and SHAP rec explanation | Student |
| | `GET /api/v1/explain/students/me/predictions/{model}` | SHAP feature attribution for ML risk score | Student |
| | `GET /api/v1/explain/students/me/learning-path/{topic_id}`| Prerequisite readiness path explanation | Student |
| | `GET /api/v1/explain/students/me/study-plan/{topic_id}` | Time and priority rationale for study plan | Student |
| | `GET /api/v1/explain/teachers/students/{student_id}/gaps/{topic_id}` | Teacher technical gap explanation | Teacher, Admin |
| | `GET /api/v1/explain/teachers/students/{student_id}/recommendations/{rec_id}` | Teacher recommendation audit | Teacher, Admin |
| | `GET /api/v1/explain/teachers/students/{student_id}/predictions/{model_name}` | Teacher ML risk feature weights | Teacher, Admin |
| **Knowledge Graph** | `GET /api/v1/knowledge-graph/concepts` | Retrieve all curriculum concept nodes | Any Authenticated |
| | `GET /api/v1/knowledge-graph/relationships` | Retrieve all prerequisite directed edges | Any Authenticated |
| | `POST /api/v1/knowledge-graph/validate` | Verify DAG properties and detect cycles | Admin |
| | `GET /api/v1/knowledge-graph/readiness/{topic_id}` | Compute prerequisite readiness score | Student, Teacher |
| **Research Ops** | `GET /api/v1/research/studies` | List configured research studies | Research Admin, Admin |
| | `POST /api/v1/research/consent` | Submit or update user research consent | Any Authenticated |
| | `GET /api/v1/research/export` | Download pseudonymous research dataset bundle | Research Admin, Admin |
| | `GET /api/v1/research/incidents` | List pilot operational incidents | Research Admin, Admin |
| **Observability** | `GET /health/live` | Liveness probe (returns 200 OK) | Public |
| | `GET /health/ready` | Readiness probe (verifies DB & ChromaDB) | Public |

---

## 19. Development & Research Phases — Detailed

The platform was constructed across 14 rigorous development and research phases, ensuring complete modularity, verified test coverage, and transparent separation between software implementation and empirical research validation:

```text
Foundation (Phase 1)
   ↓
Learning Analytics (Phase 2)
   ↓
Knowledge Gap Detection (Phase 3)
   ↓
Machine Learning (Phase 4)
   ↓
Adaptive Learning Engine (Phase 5)
   ↓
LLM Tutor (Phase 6)
   ↓
RAG Grounding (Phase 7)
   ↓
Explainable AI (Phase 8)
   ↓
Knowledge Graph (Phase 9)
   ↓
Dashboards & UI (Phase 10)
   ↓
Research Framework (Phase 11)
   ↓
Production & MLOps (Phase 12)
   ↓
Pilot Readiness (Phase 13)
   ↓
Research Operations & Publication Preparation (Phase 14)
```

---

### Phase 1 — Foundation
* **Purpose**: Establish core application architecture, relational persistence layer, security foundation, authentication mechanics, and testing infrastructure.
* **Major Functionality**: JWT authentication, password hashing (Argon2/bcrypt), role-based access control, base declarative models, database session management, and configuration loading.
* **Backend Components**: `app.main`, `app.config`, `app.models`, `app.api.v1.auth`, `tests.api.test_auth`.
* **Frontend Components**: Base React 18 application shell, Vite configuration, Tailwind CSS token setup, API client base.
* **Research Role**: Provides foundational auditability and user role segregation.
* **Integration**: Establishes the database schema and middleware upon which all subsequent phases depend.
* **Status**: **COMPLETE**

---

### Phase 2 — Data & Learning Analytics
* **Purpose**: Provide streaming event ingestion, session tracking, multi-topic mastery estimation, and learner profiling.
* **Major Functionality**:
  - Event ingestion engine (`backend/app/analytics/engine.py`) processing learning events.
  - Multi-topic mastery estimation (`backend/app/analytics/mastery.py`) using Exponential Moving Averages with recency decay.
  - Synthetic data generator (`scripts/generate_data.py`) simulating 5 distinct learner archetypes (Consistent Achiever, Struggling Learner, Erratic Guesser, Crammer, Inactive Dropout) with deterministic seeds.
  - Exploratory Data Analysis script (`scripts/eda_summary.py`) calculating mastery distributions and activity stats.
  - SQLite UUID compatibility layer resolving UUID parsing differences between development SQLite and production PostgreSQL.
* **Key Endpoints**:
  - `POST /api/v1/events`, `GET /api/v1/events`
  - `POST /api/v1/sessions`, `PATCH /api/v1/sessions/{id}`
  - `GET /api/v1/students/me`, `GET /api/v1/students/me/profile`, `POST /api/v1/students/me/profile/refresh`
  - `GET /api/v1/students/me/mastery`, `GET /api/v1/students/me/mastery/{topic_id}`
  - `GET /api/v1/students/me/performance`
  - `GET /api/v1/teacher/dashboard`, `GET /api/v1/teacher/students`
* **Status**: **COMPLETE**

---

### Phase 3 — Knowledge Gap Detection
* **Purpose**: Identify hidden conceptual gaps before cumulative failure occurs.
* **Major Functionality**: Multi-signal detection evaluating mastery deficit ($< 0.60$), consecutive quiz failures ($\ge 2$), time-on-task, and confidence variance. Automatically assigns gap severity (`critical`, `moderate`, `minor`) and priority scores (1–10). Manages duplicate gap prevention and automatic resolution when mastery recovers.
* **Backend Components**: `app.api.v1.knowledge_gaps`, `app.models.models.KnowledgeGap`, `tests.unit.test_gap_detection`.
* **Research Role**: Provides the primary pedagogical signal for remedial intervention studies.
* **Integration**: Ingests Phase 2 mastery calculations; feeds prioritized gaps into Phase 5 adaptive recommendations.
* **Status**: **COMPLETE**

---

### Phase 4 — Machine Learning
* **Purpose**: Build, evaluate, and persist predictive classifiers to forecast student struggle and dropout risks.
* **Major Functionality**:
  - Feature engineering pipeline extracting 15+ student behavioral and performance features (`backend/app/ml/feature_engineering.py`).
  - Model training pipeline (`backend/app/ml/training.py`) evaluating Logistic Regression, Random Forest, and XGBoost.
  - Evaluation harness (`backend/app/ml/evaluation.py`) computing ROC-AUC, Accuracy, Precision, Recall, and F1 scores.
  - Model persistence and versioning (`backend/app/ml/persistence.py`) saving trained model artifacts and feature metadata.
  - Real-time prediction inference service (`backend/app/ml/prediction.py`).
* **Distinction**: Prediction probabilities estimate risk likelihood; they do **not** serve as autonomous pedagogical authority.
* **Status**: **COMPLETE**

---

### Phase 5 — Adaptive Learning Engine
* **Purpose**: Orchestrate personalized learning actions, dynamic difficulty adjustments, learning paths, and study plans.
* **Major Functionality**:
  - Multi-factor hybrid candidate scoring combining mastery deficits, gap priorities, prerequisite readiness, engagement recency, and ML risk probabilities (`backend/app/adaptive/scoring.py`).
  - Dynamic difficulty adaptation scaling challenges across beginner, intermediate, and advanced tiers based on rolling accuracy streaks (`backend/app/adaptive/difficulty.py`).
  - Topological learning path generation sequencing curriculum milestones (`backend/app/adaptive/learning_path.py`).
  - Daily and weekly study plan generator allocating targeted study durations (`backend/app/adaptive/study_plan.py`).
* **Critical Principle**: **LLMs do NOT replace the core adaptive decision engine.** Adaptive logic remains deterministic, auditable, and rule-governed.
* **Status**: **COMPLETE**

---

### Phase 6 — LLM Tutor Service
* **Purpose**: Deliver personalized, conversational Socratic tutoring, progressive hints, and practice quizzes.
* **Major Functionality**:
  - Provider abstraction factory (`backend/app/llm/factory.py`) supporting Google Gemini, OpenAI, and local Ollama.
  - Dynamic learner-context injection embedding topic mastery and active gaps into system prompts (`backend/app/llm/context.py`).
  - Socratic dialogue prompt engineering, 3-tier progressive hint generation, and quiz synthesis (`backend/app/llm/prompts.py`).
  - Safety filters mitigating prompt injection and inappropriate responses (`backend/app/llm/safety.py`).
  - Graceful fallback handler degrading gracefully between hosted APIs, local LLMs, and rule-based responses (`backend/app/llm/fallback.py`).
* **Distinction**: Phase 6 provides LLM generation and tutoring; Phase 7 introduces RAG retrieval grounding.
* **Status**: **COMPLETE**

---

### Phase 7 — Retrieval-Augmented Generation (RAG)
* **Purpose**: Ground AI tutor responses in authoritative curriculum texts, eliminating hallucinations and providing citations.
* **Major Functionality**:
  - Document ingestion parser supporting PDF, TXT, and Markdown files (`backend/app/rag/ingestion.py`).
  - Section-aware semantic text chunker preserving heading context (`backend/app/rag/chunking.py`).
  - Vector embeddings client connecting to ChromaDB (`backend/app/rag/embeddings.py`, `backend/app/rag/vector_store.py`).
  - Top-$K$ semantic similarity retrieval and context assembly (`backend/app/rag/retrieval.py`, `backend/app/rag/context.py`).
  - Strict grounded answer generation enforcing section citations and handling insufficient context (`backend/app/rag/prompts.py`).
  - Document safety verification treating all uploaded documents as untrusted inputs (`backend/app/rag/safety.py`).
* **Key Endpoints**:
  - `POST /api/v1/rag/documents`, `GET /api/v1/rag/documents`, `GET /api/v1/rag/documents/{id}`, `DELETE /api/v1/rag/documents/{id}`
  - `POST /api/v1/rag/search`, `POST /api/v1/rag/ask`, `POST /api/v1/rag/chat`
* **Critical Principle**: RAG does not replace the LLM provider abstraction; it constrains it. Insufficient retrieved context must **never** be treated as license to fabricate an answer.
* **Status**: **COMPLETE**

---

### Phase 8 — Explainability Service
* **Purpose**: Make all recommendations, gap flags, and ML predictions transparent, interpretable, and auditable.
* **Major Functionality**:
  - Dual-tier explanation architecture managed by `ExplanationExplainer` (`backend/app/explainability/service.py`).
  - Deterministic `RuleExplainer` generating student-friendly plain-English rationales from scoring evidence (`backend/app/explainability/explainers/rule_explainer.py`).
  - Model-agnostic `SHAPExplainer` generating mathematical feature contribution vectors and base values (`backend/app/explainability/explainers/shap_explainer.py`).
  - Explanation confidence and evidence strength scoring (`backend/app/explainability/confidence.py`, `backend/app/explainability/evidence.py`).
  - Role-based explanation endpoints for students and teachers.
* **Key Endpoints**:
  - `/api/v1/explain/students/me/gaps/{topic_id}`
  - `/api/v1/explain/students/me/recommendations/{recommendation_id}`
  - `/api/v1/explain/students/me/predictions/{model_name}`
  - `/api/v1/explain/students/me/learning-path/{topic_id}`
  - `/api/v1/explain/students/me/study-plan/{topic_id}`
  - `/api/v1/explain/teachers/students/{student_id}/gaps/{topic_id}`
  - `/api/v1/explain/teachers/students/{student_id}/recommendations/{recommendation_id}`
  - `/api/v1/explain/teachers/students/{student_id}/predictions/{model_name}`
* **Status**: **COMPLETE**

---

### Phase 9 — Knowledge Graph
* **Purpose**: Model curriculum concept dependencies as a Directed Acyclic Graph (DAG) to enforce prerequisite learning constraints.
* **Major Functionality**:
  - NetworkX-backed graph validation engine (`backend/app/knowledge_graph/validation.py`) enforcing DAG properties, rejecting cycles, and preventing self-loops.
  - Provenance tracking classifying nodes by source (`DEMO`, `TEACHER`, `ADMIN`).
  - BFS traversal algorithms extracting ancestors, descendants, and topological learning sequences (`backend/app/knowledge_graph/traversal.py`).
  - Dynamic prerequisite readiness calculation checking whether a learner has mastered upstream parent concepts before unlocking downstream nodes (`backend/app/knowledge_graph/readiness.py`).
  - Canonical CS curriculum seeder (`backend/app/knowledge_graph/seeding.py`) modeling foundational sequences:
    $$\text{Python} \longrightarrow \text{Functions} \longrightarrow \text{Recursion} \longrightarrow \text{Dynamic Programming}$$
* **Status**: **COMPLETE**

---

### Phase 10 — Instructor Dashboards & Student Insights
* **Purpose**: Deliver responsive, accessible, role-based user interfaces for students, teachers, and administrators.
* **Major Components**:
  - **Student Views**: `DashboardPage.tsx` (mastery, gaps, activity), `LearningPathPage.tsx` (sequenced milestones), `StudyPlanPage.tsx` (daily/weekly schedule), `TutorPage.tsx` (Socratic chat, citations).
  - **Teacher Views**: `TeacherDashboardPage.tsx` (cohort overview, at-risk alerts), `TeacherStudentsPage.tsx` (searchable roster), `TeacherStudentProfile.tsx` (individual learner telemetry).
  - **Explainability UI**: `useExplainability.ts` hook, `ExplanationPanel.tsx`, `FeatureContributionChart.tsx`.
  - **Knowledge Graph UI**: `KnowledgeGraphPage.tsx` powered by `@xyflow/react` for interactive prerequisite navigation.
* **Engineering Standards**: Strict TypeScript schemas, responsive Tailwind layouts, dark mode support, accessible ARIA attributes, and zero frontend business logic/math duplication.
* **Status**: **COMPLETE**

---

### Phase 11 — Research Framework & Evaluation
* **Purpose**: Provide reproducible evaluation harnesses to benchmark ML predictions, adaptive recommendations, RAG grounding, graph traversal, and explainability.
* **Major Functionality**:
  - Automated runners covering 5 formal research questions:
    - `prediction_eval.py` (RQ1: Model accuracy, ROC-AUC, F1 against baselines).
    - `recommendation_eval.py` (RQ2: Precision@K, Recall@K, Hit Rate@K against Random, Popularity, and Static baselines).
    - `explainability_eval.py` (RQ4: Feature overlap, rank correlation, consistency).
    - `rag_eval.py` (RQ5: Retrieval Precision/Recall, citation accuracy, answer faithfulness).
    - `graph_eval.py` (RQ6: Cycle counts, self-loops, prerequisite validity).
    - Full system ablation harness measuring multi-factor contributions.
  - Statistical testing library implementing paired Student's t-test, independent t-test, Cohen's d effect sizes, and 95% confidence intervals.
* **Critical Limitation**: Current benchmark datasets are **SYNTHETIC**. Evaluation scripts demonstrate software and statistical correctness, but cannot establish real-world educational efficacy.
* **Status**: **COMPLETE (Software & Infrastructure Layer)**

---

### Phase 12 — Production Deployment, MLOps, Security & Observability
* **Purpose**: Deliver containerized production architecture, deployment runbooks, health observability, and security hardening.
* **Major Functionality**:
  - Multi-container Docker Compose orchestration (`docker-compose.yml`) spanning FastAPI backend, React Nginx frontend, PostgreSQL 16, and ChromaDB.
  - Multi-stage frontend Dockerfile compiling Vite assets and serving via Nginx with custom gzip and security headers.
  - CI/CD automation via GitHub Actions (`.github/workflows/ci.yml`) running backend linting, pytest, frontend ESLint, and Vite build.
  - Production observability: structured JSON logging, `X-Request-ID` correlation tracing, `X-Process-Time-Ms` headers, `/health/live` and `/health/ready` endpoints.
  - Security hardening: HSTS, CORS restrictions, Argon2 password hashing, secret hygiene in `.env.example`, and PostgreSQL backup runbook (`pg_dump`).
* **MLOps Architecture**: Dynamic model loading from versioned artifact directories with fallback envelopes; automated online retraining is deliberately excluded for operational stability.
* **Status**: **COMPLETE (Software & Deployment Layer)**

---

### Phase 13 — Real-World Learner Data, UAT & Pilot Validation
* **Purpose**: Build the privacy-preserving governance infrastructure, assessment engines, and verification protocols required to run future real-world learner pilots safely.
* **Major Functionality**:
  - Explicit, versioned consent tracking (`ResearchConsent` with `CONSENT_GRANTED` / `CONSENT_WITHDRAWN`). User registration does not imply research participation.
  - Privacy-preserving export pipeline: strips direct identifiers, generates SHA-256 pseudonymous participant IDs, and produces immutable manifest bundles with record counts and SHA-256 hashes.
  - Formal assessment data models (`Assessment`, `AssessmentQuestion`, `AssessmentOutcome`) tracking pre-tests, post-tests, and retention scores.
  - Demo assessment bank (`research/demo_assessment_bank.json`) explicitly flagged: `DEMO / DEVELOPMENT ASSESSMENT - NOT VALIDATED FOR HUMAN RESEARCH`.
  - Data collection safety gate: `RESEARCH_DATA_COLLECTION_ENABLED=false` by default.
  - Automated data quality validation checking for orphan records, missing timestamps, and negative durations.
* **Status Distinction**:
  - **Software & Governance Infrastructure**: **COMPLETE & PILOT READY**
  - **Manual Human UAT**: **PENDING / NOT RUN**
  - **Real-World Learner Pilot**: **PENDING / NOT CONDUCTED**
  - **Educational Validation**: **PENDING**

---

### Phase 14 — Research Operations & Publication Preparation
* **Purpose**: Deliver operational management tools for future pilot studies and prepare publication-ready manuscript and thesis templates.
* **Major Functionality**:
  - Research study management models (`ResearchStudy`, `PilotIncident`) tracking study protocols, conditions, and operational anomalies.
  - `ResearchAdminDashboard.tsx` providing real-time telemetry on active participants, data collection status, and incident reports.
  - Publication preparation suite:
    - Comprehensive research report template (`research/templates/research-report.md`).
    - Academic manuscript draft (`research/publication/manuscript-template.md`).
    - Complete academic thesis chapters under `docs/thesis/` (Methodology, Implementation, Experimental Design, Results Template, Limitations, Future Work).
  - Strict integrity standards: All publication templates are prepared with structured empty placeholders; zero fabricated statistics, participant counts, or p-values exist.
* **Status**: **COMPLETE (Software & Operations Layer)**

---

## 20. Phase Completion Matrix

| Phase | Phase Name | Software Status | Pilot / Human Status | Core Architectural Contribution |
|:---:|---|:---:|:---:|---|
| 1 | Foundation | COMPLETE | N/A | Application shell, JWT auth, RBAC, DB session & base models |
| 2 | Data & Learning Analytics | COMPLETE | N/A | Event streaming, EMA mastery, session tracking, synthetic archetypes |
| 3 | Knowledge Gap Detection | COMPLETE | N/A | Multi-signal gap detection, severity scoring & priority assignment |
| 4 | Machine Learning | COMPLETE | N/A | Feature engineering, LogReg/RF/XGBoost training, model persistence |
| 5 | Adaptive Learning Engine | COMPLETE | N/A | Hybrid recommendation scoring, difficulty scaling, paths & study plans |
| 6 | LLM Tutor Service | COMPLETE | N/A | Pluggable providers (Gemini, OpenAI, Ollama), Socratic prompts & hints |
| 7 | RAG Service | COMPLETE | N/A | Ingestion, section chunking, ChromaDB search, cited grounding |
| 8 | Explainability Service | COMPLETE | N/A | RuleExplainer, SHAPExplainer, dual student/teacher explanations |
| 9 | Knowledge Graph | COMPLETE | N/A | NetworkX DAG engine, cycle rejection, prerequisite readiness |
| 10 | Dashboards & Insights | COMPLETE | N/A | Student & Teacher portals, XAI panels, React Flow visualizer |
| 11 | Research Framework | COMPLETE | N/A | Evaluation runners (RQ1–RQ6), baselines, statistical testing harness |
| 12 | Production Deployment & MLOps | COMPLETE | N/A | Docker Compose, Nginx, GitHub Actions, health checks, JSON logs |
| 13 | Real-World Data & Pilot Readiness | SOFTWARE COMPLETE | ⏳ PENDING | Consent lifecycle, SHA-256 export, assessments, pilot protocols |
| 14 | Research Operations & Publication | SOFTWARE COMPLETE | ⏳ PENDING | ResearchStudy manager, incident tracking, Admin UI, thesis chapters |

---

## 21. Research Questions

The research framework is instrumented to evaluate five primary research questions across educational data mining and AI in education:

```text
RQ1: Prediction Accuracy
     Can gradient-boosted models predict student assessment struggle and session drop-off
     more accurately than standard linear baselines from early interaction telemetry?

RQ2: Adaptive Recommendation Quality
     Does multi-factor recommendation (combining mastery deficits, gap priority, and
     prerequisite readiness) achieve higher recommendation precision and hit rates than
     popularity-based or static curriculum baselines?

RQ4: Explainability & Trust
     How consistently do SHAP feature attributions align with deterministic rule rationales,
     and does the provision of dual-level explanations reduce learner rejection rates?

RQ5: RAG Grounding & Hallucination Mitigation
     To what extent does dense vector retrieval from verified curriculum documents eliminate
     unsupported factual claims compared to ungrounded LLM responses?

RQ6: Prerequisite Graph Reasoning
     Does graph-enforced prerequisite readiness prevent premature student exposure to advanced
     concepts, and does DAG topological sequencing preserve curriculum validity without cycles?
```

---

## 22. Research Evaluation Framework

### Experiment Conditions

The research harness supports four controlled study conditions:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ Condition A: CONTROL (Static / Linear)                                      │
│ • Linear curriculum order, static difficulty, standard search (No AI)       │
├─────────────────────────────────────────────────────────────────────────────┤
│ Condition B: ADAPTIVE-ONLY                                                  │
│ • Multi-factor adaptive recommendations, dynamic difficulty, no XAI         │
├─────────────────────────────────────────────────────────────────────────────┤
│ Condition C: ADAPTIVE + EXPLAINABLE                                         │
│ • Adaptive recommendations paired with plain-English & SHAP explanations     │
├─────────────────────────────────────────────────────────────────────────────┤
│ Condition D: FULL PLATFORM (Adaptive + Explainable + RAG Tutor)              │
│ • Full adaptive engine, dual XAI, and RAG-grounded Socratic tutoring         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Baselines & Evaluation Metrics

| Research Area | Experimental Baselines | Evaluation Metrics | Statistical Tests |
|---|---|---|---|
| **Prediction (RQ1)** | Dummy Most-Frequent, Logistic Regression, Random Forest | Accuracy, Precision, Recall, F1-Score, ROC-AUC | Paired t-test, Cohen's d |
| **Recommendation (RQ2)** | Random Selection, Global Popularity, Static Linear Curriculum | Precision@K, Recall@K, Hit Rate@K, Mean Reciprocal Rank (MRR) | Independent t-test, 95% CI |
| **Explainability (RQ4)** | Top-1 Rule Heuristic, Random Factor Assignment | Feature Overlap Ratio, Spearman Rank Correlation, Consistency | Wilcoxon signed-rank |
| **RAG Grounding (RQ5)** | Zero-Shot Ungrounded LLM, Standard Keyword Search | Retrieval Precision@K, Retrieval Recall@K, Citation Completeness | Paired t-test |
| **Knowledge Graph (RQ6)** | Unconstrained Flat Curriculum, Manually Hardcoded Graph | Cycle Count ($= 0$), Self-Loop Rejections, Prerequisite Validity | Graph Invariant Checks |

---

## 23. Security & Privacy

### Authentication & Authorization
* **JWT Bearer Tokens**: Stateless JSON Web Tokens signed with HS256 and configurable expiration (`ACCESS_TOKEN_EXPIRE_MINUTES`).
* **Password Hashing**: Cryptographic hashing via Passlib using Argon2 and bcrypt with salt rounds.
* **Role-Based Access Control (RBAC)**: Enforced via FastAPI dependency injection (`require_role(["teacher", "admin"])`).
* **Resource Ownership**: Students can only access their own events, sessions, mastery, recommendations, and explanations (`current_user.id == resource.student_id`).

### Network & Data Security
* **Reverse Proxy Hardening**: Nginx terminates external HTTP connections, blocks unauthorized paths, and applies security headers.
* **Security Headers**: HSTS (`Strict-Transport-Security`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and restrictive `Content-Security-Policy`.
* **CORS Restrictions**: Configurable via `CORS_ORIGINS` in `.env`, restricting browser cross-origin requests to trusted domains.
* **Structured JSON Logging**: Logs format events in JSON without recording sensitive authentication tokens, passwords, or raw user queries.

### Research Data Governance & Privacy
* **Explicit Research Consent**: User registration does not grant research consent. Participation requires an active `ResearchConsent` record (`CONSENT_GRANTED`).
* **Consent Revocation**: Students may withdraw consent at any time (`CONSENT_WITHDRAWN`). Withdrawn participants are automatically excluded from subsequent exports.
* **SHA-256 Pseudonymization**: Research exports map internal database IDs to irreversible SHA-256 pseudonyms (`PARTICIPANT_<hash[:8]>`).
* **Direct Identifier Stripping**: First names, last names, email addresses, and IP addresses are completely excluded from research exports.
* **Safety Switch**: `RESEARCH_DATA_COLLECTION_ENABLED=false` is enforced by default in `.env.example`.

### LLM Safety & Prompt Guardrails
* **Prompt Injection Mitigations**: System prompts enforce delimiter boundaries (`'''User Query'''`) to prevent prompt hijacking.
* **Grounding Constraints**: RAG prompts strictly instruct the model to declare insufficient context rather than hallucinating answers.
* **Rate Limiting**: Pluggable provider throttling protects hosted API quota from runaway conversational loops.

---

## 24. Data Governance

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ DATA GOVERNANCE LIFECYCLE                                                   │
│                                                                             │
│ 1. User Registration ───[ Does NOT Grant Research Consent ]                 │
│                                                                             │
│ 2. Informed Consent Form ───[ Explicit Digital Signature ]                  │
│       │                                                                     │
│       ├── If GRANTED: Mapped to Pseudonymous ID (PARTICIPANT_xxxx)          │
│       └── If WITHDRAWN: Excluded from all research exports                  │
│                                                                             │
│ 3. Data Collection ───[ Controlled Assessments & Learning Events ]          │
│                                                                             │
│ 4. Quality Validation ───[ Automated Checks: No Orphans, Valid Timestamps ] │
│                                                                             │
│ 5. Export Packaging ───[ Stripped Identifiers + SHA-256 Manifest ]          │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Data Modes

| Mode | Environment | Description | Governance Policy |
|---|---|---|---|
| **Synthetic Data** | Development & Test | 30+ synthetic learner archetypes generated via `scripts/generate_data.py`. | Unrestricted development use; explicitly labeled **SYNTHETIC**; never used for research claims. |
| **Demo Assessment** | Development | 10 multiple-choice CS questions in `research/demo_assessment_bank.json`. | Development testing only; flagged `NOT VALIDATED FOR HUMAN RESEARCH`. |
| **Live Pilot Data** | Future Pilot Study | Real learner interactions collected under formal institutional ethics approval. | Strict consent gating, SHA-256 pseudonymization, restricted to research admins. |

---

## 25. Testing & Quality Assurance

### Automated Test Suite Execution

The repository maintains an extensive automated testing suite establishing software correctness across unit logic, database migrations, API contracts, and security boundaries.

```bash
# ─── Backend Tests (from backend/ directory) ─────────────────────────────────
pytest                          # Run all 695 test cases
pytest -v                       # Verbose test execution
pytest --cov=app                # Run with coverage reporting

# Run specific test suites
pytest tests/api/test_auth.py
pytest tests/api/test_events.py
pytest tests/api/test_sessions.py
pytest tests/unit/test_analytics.py
pytest tests/unit/test_gap_detection.py
pytest tests/api/test_ml.py
pytest tests/api/test_adaptive.py
pytest tests/api/test_tutor.py
pytest tests/api/test_rag.py
pytest tests/api/test_explainability.py
pytest tests/api/test_knowledge_graph.py
pytest tests/unit/test_synthetic.py

# ─── Frontend Quality Checks (from frontend/ directory) ──────────────────────
npm run lint                    # ESLint verification (0 errors required)
npm run type-check              # TypeScript verification (tsc --noEmit)
npm test                        # Run Vitest component unit tests
npm run build                   # Verify production Vite build compilation
```

### Verified Audit Results

| Test Category | Suite / Tool | Result | Status |
|---|---|---|:---:|
| **Backend API & Unit** | Pytest 8.3+ | **694 passed, 0 failed, 1 skipped** | ✅ **PASS** |
| **Frontend Linting** | ESLint 9 | **0 errors, 0 warnings** | ✅ **PASS** |
| **Frontend Typing** | TypeScript 5.6 (`tsc --noEmit`) | **0 type errors** | ✅ **PASS** |
| **Frontend Unit Tests** | Vitest 2.1 | **2 passed, 0 failed** | ✅ **PASS** |
| **Frontend Production Build** | Vite 5.4 | **Successfully compiled bundle** | ✅ **PASS** |
| **Database Migrations** | Alembic | **Clean upgrade head execution** | ✅ **PASS** |
| **Security Secrets Scan** | Regex Scan | **0 hardcoded production secrets detected** | ✅ **PASS** |
| **RBAC Authorization** | Pytest Auth Suite | **All unauthorized access tests rejected (401/403)** | ✅ **PASS** |

### Software Correctness vs. Educational Validation

> [!WARNING]
> **CRITICAL DISTINCTION**:
> Passing 694 backend tests and completing flawless frontend builds establishes that the **software executes as designed**, APIs honor schemas, mathematical calculations execute without division-by-zero errors, and security barriers function properly.
>
> **Automated tests do NOT prove that students learn faster, retain knowledge longer, or achieve higher test scores.** Empirical educational effectiveness can only be established through live human trials following formal ethics approval.

---

## 26. Deployment & MLOps

### Docker Compose Multi-Container Architecture

The platform runs as a coordinated multi-container topology orchestrated by [`docker-compose.yml`](docker-compose.yml):

```yaml
services:
  db:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-postgres}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-postgres}
      POSTGRES_DB: ${POSTGRES_DB:-adaptive_learning}
    ports: ["5432:5432"]
    volumes: [postgres_data:/var/lib/postgresql/data]

  chromadb:
    image: chromadb/chroma:0.5.5
    ports: ["8000:8000"]
    volumes: [chroma_data:/chroma/chroma]

  backend:
    build: { context: ./backend, dockerfile: Dockerfile }
    ports: ["8001:8000"]
    depends_on: [db, chromadb]
    environment:
      DATABASE_URL: postgresql://postgres:postgres@db:5432/adaptive_learning
      CHROMA_SERVER_HOST: chromadb
      CHROMA_SERVER_HTTP_PORT: 8000

  frontend:
    build: { context: ./frontend, dockerfile: Dockerfile }
    ports: ["80:80"]
    depends_on: [backend]
```

### Health Probes & Telemetry
* **Liveness Probe**: `GET /health/live` returns HTTP 200 indicating the ASGI event loop is responsive.
* **Readiness Probe**: `GET /health/ready` validates active database connectivity and ChromaDB vector store reachability.
* **Request Tracing**: Middleware automatically assigns unique `X-Request-ID` UUIDs to all inbound requests and logs processing duration in `X-Process-Time-Ms`.

### MLOps & Backup Policies
* **Model Versioning**: Serialized models are tagged with version timestamps (`models_v1.0.0.joblib`) and metadata envelopes documenting training feature columns and normalization scales.
* **Model Hot-Loading**: The prediction service dynamically loads model artifacts from disk upon startup without requiring container rebuilds.
* **Database Backup Runbook**:
  ```bash
  # Execute production database dump
  docker compose exec db pg_dump -U postgres adaptive_learning > backup_$(date +%Y%m%d).sql
  
  # Restore from backup dump
  cat backup_20261012.sql | docker compose exec -T db psql -U postgres adaptive_learning
  ```

---

## 27. Research Operations

### ResearchStudy Management
Research administrators configure formal studies via the `ResearchStudy` entity:
* `name`: Descriptive study identifier (e.g., *"Fall 2026 CS1 Adaptive Pilot"*).
* `protocol_version`: Version string matching formal ethics submission (e.g., `v1.2.0`).
* `status`: Controlled lifecycle (`DRAFT`, `READY`, `ACTIVE`, `PAUSED`, `COMPLETED`, `CLOSED`).
* `conditions`: JSON array defining valid experimental groups (`["CONTROL", "ADAPTIVE", "FULL_PLATFORM"]`).
* `assessment_versions`: Mapped pre-test, post-test, and retention assessment identifiers.

### Pilot Incident Tracking
To ensure total experimental transparency during live trials, operational anomalies are tracked in `PilotIncident`:
* `severity`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
* `component`: Affected subsystem (`LLM_API`, `CHROMA_DB`, `POSTGRES`, `AUTH`).
* `description`: Detailed technical explanation of the anomaly.
* `resolution`: Remediating actions taken to restore experimental validity.
* `status`: `OPEN`, `INVESTIGATING`, `RESOLVED`.

---

## 28. Pilot Readiness

The software has satisfied all 10 criteria on the formal **Pilot Readiness Checklist**:

- [x] **Criterion 1**: Core authentication and strict role-based access control verified.
- [x] **Criterion 2**: Learning event ingestion and EMA mastery updates operating reliably.
- [x] **Criterion 3**: Multi-signal knowledge gap detection and auto-resolution functioning.
- [x] **Criterion 4**: ML risk prediction models persisted and generating valid probabilities.
- [x] **Criterion 5**: Multi-factor adaptive recommendation and study planning operational.
- [x] **Criterion 6**: Socratic LLM tutor provider abstraction and safety guardrails verified.
- [x] **Criterion 7**: ChromaDB vector retrieval, section chunking, and citations verified.
- [x] **Criterion 8**: Dual-level rule and SHAP explainability endpoints verified.
- [x] **Criterion 9**: NetworkX DAG prerequisite validation and cycle rejection verified.
- [x] **Criterion 10**: Privacy-preserving consent lifecycle and pseudonymous export verified.

---

## 29. Current Completion Status

| Operational Dimension | Status | Notes |
|---|:---:|---|
| **Software Architecture** | ✅ **COMPLETE** | All 14 engineering phases fully implemented in code. |
| **Backend Test Suite** | ✅ **694 PASSING** | 694 passed, 0 failed, 1 skipped. |
| **Frontend Code Quality** | ✅ **PASSING** | ESLint 0 errors, TypeScript 0 errors, Vite build successful. |
| **Pilot Infrastructure** | ✅ **READY** | Consent, pseudonymization, incident tracking, and export operational. |
| **Manual Human UAT** | ⏳ **PENDING** | Live user acceptance testing has not yet been executed. |
| **Institutional Ethics (IRB)** | ⏳ **PENDING** | Formal ethics protocol drafted; institutional approval pending. |
| **Participant Recruitment** | ⏳ **PENDING** | No real students currently enrolled in a live study. |
| **Real-World Pilot Study** | ⏳ **PENDING** | No educational pilot has been conducted. |
| **Real Learner Outcomes** | ⏳ **PENDING** | All repository data is synthetic; zero real outcomes exist. |
| **Educational Validation** | ⏳ **PENDING** | Pedagogical efficacy cannot be claimed until real trials complete. |
| **Publication Preparation** | ✅ **PREPARED** | Templates and chapters drafted with structured placeholders. |

---

## 30. Software Complete vs Research Complete

```text
Software Engineering
        ✅ Complete

Automated QA
        ✅ Complete / Passing

Research Infrastructure
        ✅ Complete

Pilot Readiness
        ✅ Ready

Manual Human UAT
        ⏳ Pending

Ethical / Institutional Approval
        ⏳ Pending

Real Participant Recruitment
        ⏳ Pending

Real Pilot
        ⏳ Pending

Real Learning Outcomes
        ⏳ Pending

Educational Effectiveness Validation
        ⏳ Pending
```

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ DETAILED STATUS BREAKDOWN                                                   │
│                                                                             │
│ SOFTWARE ENGINEERING STATUS                                                 │
│ • Architecture, Database, APIs, Algorithms, UI      ✅ 100% COMPLETE         │
│ • Automated Unit & Integration Tests (694 passed)   ✅ PASSING               │
│ • Production Docker & MLOps Infrastructure          ✅ OPERATIONAL           │
│ • Pilot Data Governance & Pseudonymization Export   ✅ PILOT READY           │
├─────────────────────────────────────────────────────────────────────────────┤
│ EMPIRICAL HUMAN RESEARCH STATUS                                             │
│ • Manual Human User Acceptance Testing (UAT)        ⏳ PENDING / NOT RUN     │
│ • Institutional Ethics Approval (IRB Clearance)     ⏳ PENDING               │
│ • Real Human Participant Recruitment                ⏳ PENDING               │
│ • Conducting Real-World Educational Pilot Study     ⏳ NOT CONDUCTED         │
│ • Collection of Authentic Student Learning Data     ⏳ NONE COLLECTED        │
│ • Empirical Educational Validation & Effect Sizes   ⏳ NOT YET VALIDATED     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 31. Limitations

### Data & Empirical Limitations
* **Synthetic Data Reliance**: All current benchmark datasets, student interactions, and test scores in this repository are **SYNTHETIC**. They validate software logic and algorithmic mechanics, not human learning behavior.
* **Zero Real Learner Outcomes**: No real-world learning gains, grade improvements, or drop-off reductions can be claimed.
* **Unvalidated Assessment Bank**: The demo assessment bank (`research/demo_assessment_bank.json`) is designed solely for developer testing and has not been psychometrically validated.

### Research & Methodological Limitations
* **No Completed Human UAT**: While automated UI component tests pass, manual human usability testing across diverse student and teacher cohorts has not yet been conducted.
* **No Formal Ethics Clearance**: The platform includes comprehensive protocol templates, but has not yet received formal Institutional Review Board (IRB) clearance.
* **Non-Causal Observations**: Any statistical evaluations generated on synthetic data reflect mathematical properties of the generators, not causal educational truths.

### Technical & System Limitations
* **Cold-Start Problem**: New learners with fewer than 3 recorded events receive default baseline recommendations until sufficient mastery telemetry is accumulated.
* **Static Model Artifacts**: Machine learning models require periodic manual retraining scripts; online streaming gradient updates are not implemented.
* **Local Embedding Latency**: High-volume document ingestion on machines lacking GPU acceleration may experience temporary latency during vector embedding generation.

---

## 32. Future Work

### Immediate External Research Work (Non-Software Dependencies)
1. **Institutional Ethics Approval**: Submit formal protocol documentation (`docs/research-protocol-template.md`) to university Institutional Review Boards.
2. **Participant Recruitment**: Recruit undergraduate cohorts in computer science introductory courses (CS1).
3. **Manual Human UAT**: Conduct formal, recorded user acceptance testing sessions with 10 students and 5 instructors.
4. **Conduct Real-World Pilot**: Execute a multi-week controlled trial comparing Control, Adaptive, and Explainable study conditions.
5. **Authentic Data Collection**: Collect genuine pre-test, post-test, and retention outcomes via `assessment_outcomes`.
6. **Empirical Statistical Analysis**: Compute true p-values, Cohen's d effect sizes, and confidence intervals to populate publication templates.

### Long-Term Research Extensions
* **Multi-Institution Studies**: Expand pilots across diverse demographic, geographic, and institutional cohorts.
* **Longitudinal Retention Tracking**: Measure whether adaptive mastery interventions yield durable conceptual retention 3–6 months post-course.
* **Eye-Tracking & Cognitive Load Studies**: Investigate how students interact visually with SHAP explanation panels versus plain-English text.

### Future Engineering Extensions
* **LTI 1.3 / Canvas / Blackboard Integration**: Implement Learning Tools Interoperability (LTI) standards for seamless LMS integration.
* **Multi-Modal Document Parsing**: Support diagram, chart, and equation extraction from complex academic PDF papers.
* **Speech-to-Text Socratic Interface**: Add accessible voice interactions for on-the-go conversational tutoring.

---

## 33. Installation & Setup

### Prerequisites
* **Python**: Version 3.11 or higher
* **Node.js**: Version 18 or higher (LTS recommended) and `npm`
* **PostgreSQL**: Version 16 (if running locally without Docker)
* **Docker & Docker Compose**: (Optional, for containerized execution)
* **API Keys**: Google Gemini API key (recommended) or OpenAI API key (if using cloud LLMs)

### Clone Repository
```bash
git clone https://github.com/anandd46/Adaptive_learning.git
cd Adaptive_learning
```

### Environment Configuration
Copy the provided `.env.example` file to `.env`:
```bash
cp .env.example .env
```
Edit `.env` and configure real secret values:
```ini
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/adaptive_learning
JWT_SECRET_KEY=generate_a_secure_random_64_character_hex_string
SECRET_KEY=generate_another_secure_random_64_character_hex_string
GOOGLE_API_KEY=your_gemini_api_key_here
# OPENAI_API_KEY=your_openai_api_key_here  # Optional if using OpenAI
```

### Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (CMD):
.\venv\Scripts\activate.bat
# macOS / Linux:
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Database Setup
Ensure PostgreSQL is running locally, then initialize the database and run migrations:
```bash
# Create database (if not exists)
psql -U postgres -c "CREATE DATABASE adaptive_learning;"

# Run Alembic migrations to create tables
alembic upgrade head
```

### Frontend Setup
```bash
cd ../frontend

# Install dependencies
npm install
```

---

## 34. Running the Application

### Option A — Manual Development (Recommended for Development)

Open two separate terminal windows:

**Terminal 1 — Backend API Server:**
```bash
cd backend
# Ensure virtual environment is active
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
The FastAPI backend will start at `http://localhost:8000`.
Interactive API docs are available at `http://localhost:8000/docs`.

**Terminal 2 — Frontend Development Server:**
```bash
cd frontend
npm run dev
```
The React frontend will start at `http://localhost:5173`.

---

### Option B — Docker Compose (Full Stack Deployment)

To start the entire multi-container topology (PostgreSQL, ChromaDB, FastAPI backend, and Nginx frontend):

```bash
# Start all services in the background
docker compose up -d --build

# Run database migrations inside the backend container
docker compose exec backend alembic upgrade head

# Inspect running container logs
docker compose logs -f backend

# Stop all services
docker compose down
```
Access the application at `http://localhost` (Port 80).

---

### Synthetic Data Generation & Exploratory Analysis

To populate the development database with synthetic learner archetypes and run exploratory analysis:

```bash
# 1. Generate 30 synthetic students with deterministic seed 42
python scripts/generate_data.py --count 30 --seed 42

# Custom count and output settings
python scripts/generate_data.py --count 50 --seed 123

# Dry run (verify generation without writing database records)
python scripts/generate_data.py --dry-run

# 2. Run Exploratory Data Analysis (EDA) on the generated dataset
python scripts/eda_summary.py
```

---

## 35. Testing

```bash
# ─── Run All Backend Tests ───────────────────────────────────────────────────
cd backend
pytest

# Run with verbose output
pytest -v

# Run specific test suites
pytest tests/api/test_auth.py
pytest tests/api/test_events.py
pytest tests/api/test_sessions.py
pytest tests/unit/test_analytics.py
pytest tests/unit/test_gap_detection.py
pytest tests/unit/test_synthetic.py

# Run with coverage report
pytest --cov=app --cov-report=term-missing

# ─── Run All Frontend Quality Checks ─────────────────────────────────────────
cd ../frontend
npm run lint
npm run type-check
npm test
npm run build
```

---

## 36. Configuration Reference

The platform is configured via environment variables defined in `.env`:

| Variable | Default Value | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql://...` | SQLAlchemy connection URI for PostgreSQL |
| `JWT_SECRET_KEY` | *(Required in prod)* | Cryptographic secret for signing JWT bearer tokens |
| `JWT_ALGORITHM` | `HS256` | Cryptographic algorithm for JWT signature |
| `ACCESS_TOKEN_EXPIRE_MINUTES`| `1440` (24h) | JWT session token validity duration |
| `SECRET_KEY` | *(Required in prod)* | General application cryptographic key |
| `ENVIRONMENT` | `development` | Runtime mode (`development`, `staging`, `production`) |
| `CORS_ORIGINS` | `http://localhost:5173`| Comma-separated list of allowed browser origins |
| `DEFAULT_LLM_PROVIDER` | `gemini` | Primary LLM provider (`gemini`, `openai`, `ollama`) |
| `GOOGLE_API_KEY` | `""` | Google Generative AI API authentication key |
| `OPENAI_API_KEY` | `""` | OpenAI API authentication key (optional) |
| `OLLAMA_BASE_URL` | `http://localhost:11434`| Local Ollama service host |
| `CHROMA_PERSIST_DIRECTORY` | `./chroma_db` | Persistent filesystem path for vector embeddings |
| `RESEARCH_DATA_COLLECTION_ENABLED` | `false` | **Master safety switch** for research data collection |

---

## 37. Research Artifacts

The repository includes a comprehensive library of research governance, study design, and publication assets:

* **Protocol & Ethics**:
  - [`docs/research-protocol-template.md`](docs/research-protocol-template.md): Formal IRB-compliant study protocol template.
  - [`docs/consent-form-template.md`](docs/consent-form-template.md): Participant informed consent document.
  - [`docs/participant-information-template.md`](docs/participant-information-template.md): Participant information sheet.
  - [`docs/consent-and-privacy.md`](docs/consent-and-privacy.md): Technical architecture of consent and pseudonymization.
* **Pilot Readiness Verification**:
  - [`docs/pilot-readiness-checklist.md`](docs/pilot-readiness-checklist.md): 10-point operational pre-flight checklist.
  - [`docs/pilot-readiness-report.md`](docs/pilot-readiness-report.md): Formal audit report establishing software readiness.
* **Academic Thesis Chapters**:
  - [`docs/thesis/methodology.md`](docs/thesis/methodology.md): Research methodology and theoretical framework.
  - [`docs/thesis/implementation.md`](docs/thesis/implementation.md): Complete architectural implementation chapter.
  - [`docs/thesis/experimental-design.md`](docs/thesis/experimental-design.md): Controlled study conditions and hypothesis definitions.
  - [`docs/thesis/results-template.md`](docs/thesis/results-template.md): Unpopulated results reporting template.
  - [`docs/thesis/limitations.md`](docs/thesis/limitations.md): Methodological and technological limitations chapter.
  - [`docs/thesis/future-work.md`](docs/thesis/future-work.md): Empirical and engineering future work roadmap.
* **Publication Manuscripts**:
  - [`research/publication/manuscript-template.md`](research/publication/manuscript-template.md): ACM/IEEE conference paper manuscript.
  - [`research/templates/research-report.md`](research/templates/research-report.md): Institutional research technical report.

---

## 38. Who Can Use This Platform?

### Student / Learner
* Access self-directed personalized study paths.
* Identify hidden knowledge gaps before exams.
* Receive targeted daily study plans.
* Converse with a Socratic AI tutor backed by verified textbook citations.
* Understand *why* learning recommendations are made.

### Teacher / Instructor
* Monitor cohort mastery trends across topics in real time.
* Rapidly identify at-risk students struggling with prerequisite concepts.
* Inspect individual student event histories and active knowledge gaps.
* Understand the algorithmic factors behind student interventions.

### Researcher / Research Administrator
* Configure controlled A/B study conditions (`Control` vs. `Adaptive` vs. `Explainable`).
* Manage participant consent lifecycles with strict GDPR/FERPA-aligned controls.
* Export pseudonymous, validated datasets for statistical analysis.
* Run reproducible algorithmic benchmark evaluations across standard metrics.

### System Administrator
* Deploy containerized environments via Docker Compose.
* Monitor service liveness and readiness via automated health checks.
* Execute database migrations and backup runbooks.

---

## 39. Key Contributions of the Platform

1. **Holistic Architectural Integration**: Unifies Learning Analytics, Machine Learning, Knowledge Graphs, and Large Language Models into a single, coherent, production-ready system rather than disconnected prototypes.
2. **Pedagogical Primacy Over LLMs**: Demonstrates an architecture where deterministic learning analytics and graph reasoning retain pedagogical authority, preventing unconstrained LLM hallucinations from dictating educational paths.
3. **Dual-Level Explainable AI**: Connects machine learning risk predictions and rule-based recommendations with both plain-English rationales and SHAP feature attributions, bridging the gap between student trust and teacher auditability.
4. **Research-First Data Governance**: Embeds explicit consent management, SHA-256 pseudonymization, data quality validation, and reproducible evaluation harnesses directly into the software foundation.

---

## 40. FAQ

### Is this an AI tutor?
Yes, but it is far more than a standalone LLM chatbot. It is a complete educational intelligence platform that combines learning analytics, knowledge gap detection, predictive machine learning, adaptive study planning, and knowledge graphs. The LLM tutor is simply the conversational interface of a much larger pedagogical system.

### Does the system personalize learning?
Yes. Personalization occurs across multiple layers: mastery tracking adapts to individual performance, knowledge gaps are identified per student, candidate recommendations are scored based on personalized deficits, difficulty scales dynamically to individual streaks, and study plans are tailored to individual schedules.

### Does the LLM decide everything?
**No.** The LLM does **not** calculate mastery, flag knowledge gaps, or determine curriculum sequences. All pedagogical decisions are governed by deterministic, auditable scoring engines and graph constraints. The LLM is restricted to conversational instruction, progressive hints, and explanations.

### What makes it adaptive?
The platform continuously recalculates topic mastery using exponential moving averages, identifies specific conceptual gaps, checks prerequisite readiness via a curriculum DAG, predicts struggle risks with machine learning, and dynamically re-ranks candidate activities based on a composite multi-factor scoring function.

### Why RAG?
Standard LLMs hallucinate facts. In education, factual errors can severely misinform students. Retrieval-Augmented Generation (RAG) bounds the model to authoritative curriculum textbooks stored in ChromaDB, requiring section citations and explicitly prohibiting answers when retrieved context is insufficient.

### Why explainability?
Students comply with recommendations when they understand *why* an activity was chosen. Instructors require transparent feature weights to design effective human interventions. Dual-level explainability provides intuitive rationales to learners and mathematical SHAP values to educators.

### Why a knowledge graph?
Learning is hierarchical. A student cannot master Dynamic Programming without understanding Recursion. The Knowledge Graph enforces prerequisite relationships as a Directed Acyclic Graph, ensuring students are not prematurely exposed to advanced concepts before foundational prerequisites are mastered.

### Is the system scientifically validated?
**No real-world educational effectiveness has yet been established.** The software engineering and test infrastructure are complete, but live empirical trials with human learners have not yet been conducted.

### Has the pilot study been conducted?
**No.** The pilot infrastructure is fully implemented and pilot-ready, but the real-world human pilot has not yet been executed.

### Is human UAT complete?
**No.** Automated component and integration tests pass, but manual human User Acceptance Testing with live students and educators is pending.

### Is real learner data available in the repository?
**No.** All current data in the repository is 100% **SYNTHETIC** or developer test data.

### Is the software complete?
**Yes.** All 14 software engineering, deployment, and research infrastructure phases are 100% implemented, passing 694 backend tests and clean frontend compilation.

### Can current evaluation results be used for scientific conclusions today?
**No.** Evaluations run on synthetic data demonstrate that algorithms and evaluation scripts function correctly, but cannot establish claims about human learning gains.

### Is research data collection enabled by default?
**No.** `RESEARCH_DATA_COLLECTION_ENABLED=false` is enforced by default in `.env.example`. Data collection requires explicit configuration and participant consent.

### Are the publication results templates pre-populated with data?
**No.** All manuscript and thesis templates contain structured placeholders waiting for genuine data from future empirical trials. Zero fabricated statistics exist.

---

## 41. Glossary

* **Adaptive Learning**: An educational method that uses algorithmic systems to orchestrate the interaction with the learner and deliver customized resources and learning activities to address individual needs.
* **Learning Analytics**: The measurement, collection, analysis, and reporting of data about learners and their contexts, for purposes of understanding and optimizing learning and the environments in which it occurs.
* **Mastery**: A normalized quantitative estimate ($0.0 \le M \le 1.0$) representing a learner's current understanding and competence in a specific curriculum topic.
* **Knowledge Gap**: An identified conceptual deficit where a student's mastery is below threshold or where repeated assessment failures have occurred.
* **Recommendation**: A prioritized pedagogical action (review, practice, quiz, tutor) selected by the adaptive engine to optimize learner progress.
* **Machine Learning (ML)**: Statistical algorithms trained on learner behavioral telemetry to predict binary or continuous outcomes such as assessment struggle or drop-off risk.
* **Large Language Model (LLM)**: Transformer-based deep learning models capable of synthesizing human-like natural language for conversational tutoring.
* **Retrieval-Augmented Generation (RAG)**: An architectural pattern that retrieves authoritative text passages from an external vector store to ground LLM responses in verifiable facts.
* **Embedding**: A dense, continuous mathematical vector representation of text capturing semantic conceptual meaning.
* **Vector Store**: A specialized database (ChromaDB) optimized for storing and executing fast nearest-neighbor similarity searches over dense vector embeddings.
* **Explainability (XAI)**: Methods and techniques in artificial intelligence that allow human users to comprehend and trust the results and output created by machine learning algorithms.
* **SHAP (SHapley Additive exPlanations)**: A game-theoretic approach to explain the output of any machine learning model by connecting optimal credit allocation with local explanations.
* **Evidence Strength**: A metric reflecting the quantity, recency, and consistency of learner interaction data supporting an algorithmic decision.
* **Knowledge Graph**: A structured representation of curriculum concepts (nodes) and their pedagogical prerequisite relationships (directed edges).
* **Prerequisite**: A foundational concept that must be understood before a learner can successfully acquire competence in a subsequent concept.
* **User Acceptance Testing (UAT)**: The final phase of software testing in which intended end-users (students, teachers) evaluate usability and operational suitability.
* **Pilot Study**: A small-scale preliminary study conducted to evaluate feasibility, duration, cost, adverse events, and effect sizes prior to a full-scale research trial.
* **Synthetic Data**: Artificially generated interaction data manufactured by mathematical algorithms mimicking real-world statistical distributions.
* **Pseudonymization**: A data management procedure by which personally identifiable information fields within a data record are replaced by one or more artificial identifiers (pseudonyms).
* **Research Consent**: Explicit, legally documented agreement by an individual to participate in research following disclosure of risks, benefits, and procedures.
* **Research Study**: A formal investigation protocol defining experimental conditions, target populations, hypotheses, and assessment schedules.
* **Dataset Manifest**: An immutable cryptographic metadata record documenting dataset record counts, collection dates, and SHA-256 verification hashes.
* **Ablation Study**: An experimental procedure that systematically removes specific components from an AI system to isolate their individual contributions to performance.
* **Precision@K**: The proportion of recommended items in the top-$K$ list that are relevant to the user.
* **Recall@K**: The proportion of all relevant items that are successfully retrieved in the top-$K$ recommendations.
* **Hit Rate@K**: The percentage of users for whom at least one relevant recommendation appears within the top-$K$ positions.
* **ROC-AUC**: The Area Under the Receiver Operating Characteristic curve, measuring a classifier's ability to discriminate between classes across all thresholds.
* **Cohen's d**: An effect size metric representing the standardized difference between two means, indicating practical educational significance.
* **Confidence Interval (CI)**: A range of values likely to contain the true population parameter with a specified degree of confidence (typically 95%).

---

## 42. Research Integrity Statement

The author and contributors affirm that:
* **Zero Fabricated Participants**: No fictitious participants, survey responses, or student cohorts have been invented.
* **Zero Fabricated UAT Results**: User acceptance testing is honestly reported as **PENDING / NOT RUN**.
* **Zero Fabricated Learning Gains**: No empirical grade improvements, retention gains, or effect sizes are claimed.
* **Zero Fabricated p-Values**: No statistical significance claims are made on non-existent human trials.
* **Transparent Synthetic Labeling**: All development and test datasets are explicitly labeled as **SYNTHETIC**.
* **Unpopulated Research Templates**: Publication and thesis templates contain structured placeholders, deliberately awaiting genuine data.

---

## 43. Final Audit Results

The final end-to-end completion audit verified the following exact metrics across the repository:

### Backend Test Suite
* **Total Tests Executed**: 699 (695 original + 4 EdNet baseline/tuned API tests)
* **Passed**: **698**
* **Failed**: **0**
* **Skipped**: **1** (Optional external GPU acceleration test)
* **Execution Status**: Passing

### Frontend Code Quality
* **ESLint**: 0 errors, 0 warnings
* **TypeScript Compiler (`tsc --noEmit`)**: 0 type errors
* **Vitest Component Tests**: 21 passed, 0 failed (2 test files)
* **Vite Production Build**: Compiled successfully

### EdNet-KT1 ML Pipeline Tests (`ml_pipeline/tests/`)
* **Pytest Suite**: 13 passed, 0 failed (9 baseline pipeline tests + 4 hyperparameter tuning, calibration, threshold & SHAP tests)

### Security & Governance
* **Secrets Scan**: 0 committed production credentials
* **RBAC Enforcement**: Verified across student, teacher, and admin routes
* **Data Segregation**: Multi-tenant isolation verified
* **Data Collection Switch**: Enforced as `RESEARCH_DATA_COLLECTION_ENABLED=false`

### Human & Educational Status
* **Manual Human UAT**: **PENDING / NOT RUN**
* **Real-World Pilot Study**: **NOT CONDUCTED**
* **Real Learner Research Data**: **SYNTHETIC ONLY**
* **Educational Efficacy Claims**: **NOT VALIDATED**

---

## 44. Final Conclusion

The **Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models for Personalized Education** is operationally secure, structurally complete, and **fully pilot-ready at the software and governance levels**. 

All 14 planned software and research infrastructure phases have been successfully engineered, unified, typed, and verified by 694 passing automated tests. The architecture successfully demonstrates the technical feasibility of harmonizing streaming learning analytics, gradient-boosted risk prediction, graph-enforced prerequisite reasoning, RAG-grounded Socratic tutoring, and dual-level explainability within a single platform.

**Execution of the real-world human pilot study, collection of authentic learner outcomes, and formal scientific validation of educational effectiveness remain pending future institutional review board clearance.**

---

## 45. Documentation

Additional detailed architectural, operational, and research documents are available in the repository:
* **[Project Setup and Run Guide](docs/PROJECT_SETUP_AND_RUN_GUIDE.md)** — Complete beginner-friendly guide: prerequisites, environment configuration, local and Docker setup, running tests, and troubleshooting
* [Deployment Runbook](docs/deployment.md)
* [Security Architecture & Threat Model](docs/security.md)
* [Pilot Readiness Checklist](docs/pilot-readiness-checklist.md)
* [Pilot Readiness Audit Report](docs/pilot-readiness-report.md)
* [Consent & Privacy Architecture](docs/consent-and-privacy.md)
* [Research Protocol Template](docs/research-protocol-template.md)
* [Publication Manuscript Draft](research/publication/manuscript-template.md)
* [Academic Thesis Methodology](docs/thesis/methodology.md)
* [Academic Thesis Implementation](docs/thesis/implementation.md)

---

## 46. Contributing

Contributions are welcomed under our open-source research and engineering framework.
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/enhancement-name`).
3. Ensure all backend tests pass (`pytest`).
4. Ensure frontend checks pass (`npm run lint && npm run type-check && npm test`).
5. Commit changes with clear, descriptive messages.
6. Submit a Pull Request.

---

## 47. License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

# EdNet-KT1 Dataset Integration, ML Training and Evaluation

This section documents the programmatic inspection, official metadata acquisition, causal feature engineering, supervised model training and evaluation, SHAP explainability, behavioral learning analytics, testing, and strict domain isolation of the **EdNet-KT1** dataset within AdaptLearn (updated **2026-12-10**).

## A. Dataset overview

- **Dataset:** EdNet-KT1 (Santa AI / Riiid Labs large-scale TOEIC English problem-solving interaction benchmark).
- **Local Directory:** `KT1/` (`E:/ANTIGRAVITY/Adaptive_Learning_LLMs/KT1`, configured portably via `ml_pipeline/config/config.json` and excluded from Git via `.gitignore`).
- **Verified Corpus Audit (`ml_pipeline/results/kt1_audit_summary.json`):**
  - **Student CSV Files:** **784,309** (`u1.csv` through `u840473.csv`; `0` zero-byte/empty/header-only/corrupted files)
  - **Total Interaction Records:** **95,293,926**
  - **Unique Questions (`question_id`):** **12,284**
  - **Unique `(user_id, solving_id)` Pairs:** **73,615,669** (`33,132` unique global `solving_id` values)
  - **Dataset Size on Disk:** **3,072,366,053 bytes** (**2.8614 GB**)
  - **Timestamp Range (UTC):** `2017-04-18T02:58:45.665000+00:00` to `2019-12-02T17:01:36.437000+00:00`
  - **Observed Quality Metrics:** `0` malformed rows, `4,983` exact within-file duplicate rows (`0.0052%`), `27,646` missing `user_answer` values (`0.029%`), `0` non-`a/b/c/d` answers, `0` negative `elapsed_time` values (`258,232` zero-ms records; max `285,924,000` ms).
- **Metadata Acquisition & Validation (`contents/questions.csv`):** Acquired directly from the official Riiid EdNet GitHub repository (`github.com/riiid/ednet` -> `bit.ly/ednet-content` -> Google Drive archive `ednet_contents.zip`, 173,976 bytes, stored under `contents/` outside `KT1/`). Verified **`13,169`** rows (`question_id, bundle_id, explanation_id, correct_answer, part, tags, deployed_at`), `0` missing/invalid answer keys (`a: 3,499`, `b: 3,624`, `c: 3,415`, `d: 2,631`), and **`12,284 / 12,284` (`100.0%`) match** against every unique `question_id` in the 784,309 KT1 files (`ml_pipeline/artifacts/ednet_kt1/metadata_validation.json`).

## B. Data preparation

- **Pipeline Directory (`ml_pipeline/`):**
  - `src/inspect_dataset.py` — Threaded full-corpus validator over all 784,309 CSVs.
  - `src/eda_kt1.py` — Whole-dataset non-target visualization generator.
  - `src/behavioral_analysis.py` — Streaming deterministic student sampler + label-free behavioral summarization, K-Means engagement clustering, and `IsolationForest` response-time anomaly detection.
  - `src/feature_engineering.py` — Causal historical feature builders strictly separating **label-free raw features** (`elapsed_time`, `total_attempts`, `average_response_time`, `rolling_recent_response_time`, `inter_attempt_gap_seconds`, `question_attempt_number`, `session_question_index`) from **supervised history features** (`previous_accuracy`, `recent_accuracy`, `consecutive_wrong` — derived strictly from verified prior interactions).
  - `src/preprocess.py` — Metadata validation (`validate_metadata`), chronological sorting (`timestamp`, `solving_id`, row index), range validation (`0 <= elapsed_time <= 3,600,000` ms), Apache Parquet export, and 80/10/10 Protocol A (global chronological) + Protocol B (disjoint student-wise) splitting.
  - **Representative Supervised Cohort Executed (`--max-students 10000`, `seed=42`):** Processed `10,000` uniformly sampled real students -> `1,144,377` raw rows -> `285` invalid & `44` duplicate dropped -> **`1,144,048` kept interactions** (`746,653` correct [`65.26%`] / `397,395` incorrect [`34.74%`]).
    - Protocol A (`chrono` 80/10/10): Train `915,238` (`8,630` students) / Val `114,405` (`1,014` students) / Test `114,405` (`946` students).
    - Protocol B (`student` 80/10/10): Train `925,220` (`8,000` students) / Val `104,727` (`1,000` students) / Test `114,101` (`1,000` students, zero user overlap).

```powershell
# Full audit (all 784,309 CSVs)
python ml_pipeline/src/run_all.py --audit-only

# Validate EdNet Contents metadata readiness
python ml_pipeline/src/run_all.py --validate-metadata

# Full supervised pipeline (10,000-student deterministic sample)
python ml_pipeline/src/run_all.py --skip-audit --skip-behavioral --questions-csv "contents/questions.csv" --max-students 10000
```

## C. Training

- **Dependencies:** Pinned in [`ml_pipeline/requirements.txt`](ml_pipeline/requirements.txt) (`pandas 3.0.5`, `numpy 2.2.6`, `scikit-learn 1.5.1`, `xgboost 3.4.0`, `lightgbm 4.7.0`, `shap 0.52.0`, `pyarrow 25.0.1`, `matplotlib 3.11.1`, `joblib 1.5.3`, `pytest 8.2.2`; `torch` is not installed).
- **Models & Validation Tuning (`src/train.py`):** Compares `DummyClassifier` (majority baseline), Logistic Regression (`StandardScaler + LogisticRegression`), Random Forest (`RandomForestClassifier`), XGBoost (`XGBClassifier`, `tree_method="hist"`), and LightGBM (`LGBMClassifier`). Hyperparameters and `class_weight` / `scale_pos_weight` are selected exclusively on the validation split (`roc_auc + 0.25 * f1_macro`, `random_seed=42`). All leaky/identifier columns (`user_answer`, `correct_answer`, `is_correct`, `user_id`, `solving_id`, `question_id`, `timestamp`) are strictly excluded and verified by automated checks.

```powershell
# Smoke run (1,000 students) and 50,000-student scaling command
python ml_pipeline/src/run_all.py --skip-audit --skip-behavioral --questions-csv "contents/questions.csv" --max-students 1000
python ml_pipeline/src/run_all.py --skip-audit --skip-behavioral --questions-csv "contents/questions.csv" --max-students 50000
```

## D. Testing

```powershell
# EdNet ML pipeline tests
pytest ml_pipeline/tests -v

# Backend regression suite (includes /api/v1/ml/ednet/* tests)
cd backend
pytest -v --tb=short

# Frontend checks
cd frontend
npx tsc --noEmit
npm run lint
npm test -- --run
npm run build
```

- **Verified Current Outcomes (2026-12-10):**
  - `ml_pipeline/tests/`: **13 passed, 0 failed** (`83.51s`; covers baseline schema/blocker/leakage + HPO search spaces, train-only encoder, calibration, threshold optimization, SHAP, and artifact preservation).
  - Backend regression suite: **698 passed, 1 skipped, 0 failed** (`117.27s`; includes 4 isolated `/api/v1/ml/ednet/*` baseline + tuned endpoint tests).
  - Frontend verification: `tsc --noEmit` (**0 errors**), ESLint (**0 warnings**), Vitest (**21 passed across 2 test files**), Vite build (**succeeded**).
  - Docker: Unavailable in the current native Windows environment (`docker` command not found).

## E. Evaluation

### Supervised Next-Question Correctness Results (10,000-Student Representative Cohort, 1,144,048 Kept Rows)

| Protocol | Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | PR-AUC | Gen Gap (Acc) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chronological (`test` N=114,405) | Dummy Baseline | 0.6346 | 0.6346 | 1.0000 | 0.0000 | 0.7764 | 0.5000 | 0.6346 | +0.0210 | 0.03 |
| Chronological (`test` N=114,405) | Logistic Regression | 0.6177 | 0.7024 | 0.6901 | 0.4922 | 0.6962 | 0.6268 | 0.7256 | +0.0093 | 1.88 |
| Chronological (`test` N=114,405) | Random Forest | 0.6121 | 0.7225 | 0.6310 | 0.5792 | 0.6737 | 0.6475 | 0.7509 | +0.0771 | 67.90 |
| Chronological (`test` N=114,405) | **XGBoost (Selected)** | **0.6053** | **0.7314** | **0.5975** | **0.6190** | **0.6577** | **0.6515** | **0.7559** | **+0.0312** | **11.61** |
| Chronological (`test` N=114,405) | LightGBM | 0.6028 | 0.7323 | 0.5897 | 0.6256 | 0.6533 | 0.6502 | 0.7556 | +0.0324 | 5.43 |
| Student-Wise (`test` N=114,101) | Dummy Baseline | 0.6494 | 0.6494 | 1.0000 | 0.0000 | 0.7874 | 0.5000 | 0.6494 | +0.0027 | 0.08 |
| Student-Wise (`test` N=114,101) | Logistic Regression | 0.6253 | 0.7218 | 0.6885 | 0.5083 | 0.7048 | 0.6329 | 0.7375 | -0.0015 | 2.11 |
| Student-Wise (`test` N=114,101) | Random Forest | 0.6378 | 0.7381 | 0.6854 | 0.5495 | 0.7108 | 0.6638 | 0.7707 | +0.0530 | 59.81 |
| Student-Wise (`test` N=114,101) | **XGBoost (Best)** | **0.6299** | **0.7440** | **0.6557** | **0.5820** | **0.6970** | **0.6661** | **0.7728** | **+0.0051** | **11.21** |
| Student-Wise (`test` N=114,101) | LightGBM | 0.6301 | 0.7433 | 0.6575 | 0.5794 | 0.6978 | 0.6654 | 0.7725 | +0.0056 | 4.62 |

- **Best Model Selection & Bootstrap 95% CIs (`xgboost` on `student_test`):** Selected on validation ROC-AUC (`0.6792`) with near-zero generalization gap (`+0.0051` accuracy), **`0.97 MB`** compact footprint (vs. `162 MB` Random Forest), test ROC-AUC **`0.6661`** (95% CI `[0.6538, 0.6674]`), F1 **`0.6970`** (`[0.6895, 0.7001]`), Accuracy **`0.6299`** (`[0.6196, 0.6310]`), and PR-AUC **`0.7728`**.
- **Research-Quality Validation (`research_validation_report.json`):**
  - **Repeated-Seed Disjoint Student Stability (`seeds 42, 123, 2024`, LightGBM):** Mean ROC-AUC **`0.6688 ± 0.0038`**, Mean F1 **`0.7841 ± 0.0015`**, Mean Accuracy **`0.6756 ± 0.0006`**.
  - **Feature Ablation (`student_test`):** Label-Free Raw 7 features (`0.6271` ROC-AUC) -> Core 7 Historical (`0.6578`) -> Full 10 Causal (`0.6643`) -> Full 10 + `toeic_part` (`0.6759` ROC-AUC, `0.7844` PR-AUC).
  - **SHAP Global Importance (`student_test` top 5 mean `$|\text{SHAP}|$`):** `elapsed_time` (`0.2682`), `previous_accuracy` (`0.2582`), `recent_accuracy` (`0.1643`), `total_attempts` (`0.0760`), `session_question_index` (`0.0698`).
  - **Calibration Note:** Class-weighted XGBoost (`scale_pos_weight=0.5306`) prioritizes minority-class specificity (`0.5820`) over raw base-rate calibration (mean predicted `0.5191` vs. empirical `0.6494`, Brier `0.2269`, ECE `0.1303`), documented directly in calibration plots and API metadata.

### Label-Free Behavioral & Unsupervised Profiling (Real EdNet Sample — $N = 10,000$ Students, $1,144,377$ Interactions)

- **Student Engagement K-Means Clustering ($N = 8,767$ students with $\ge 5$ interactions):** Optimal $k = 5$ achieved **Silhouette Score = `0.5091`**, **Calinski-Harabasz Index = `5035.43`**, **Davies-Bouldin Index = `0.6745`**.
- **Response-Time Anomalies:** `2,707` zero-ms rows (`0.237%`), `16` idle `> 1h` rows (`0.001%`); `IsolationForest` (`N = 50,000`, `contamination = 0.05`) flagged `2,500` pacing anomalies.
- **Generated Real-Data Figures (`ml_pipeline/results/figures/`):** 30 PNG figures covering raw corpus distributions, behavioral clusters, anomaly histograms, target balance, accuracy by TOEIC Part (`1`–`7`), historical accuracy densities, feature correlations, ROC/PR/confusion matrices, model comparison, calibration curve, learning curve, global SHAP summary/bar plots, and local SHAP explanations.

## F. Artifacts

All EdNet artifacts are strictly isolated under `ml_pipeline/artifacts/ednet_kt1/` and detailed in [`docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md`](docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md), [`docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md`](docs/EDNET_KT1_MACHINE_LEARNING_TRAINING_AND_EVALUATION_REPORT.md), and [`ml_pipeline/README.md`](ml_pipeline/README.md):
- `best_ednet_kt1_model.pkl` & per-protocol versioned `.pkl` checkpoints
- `model_metadata.json`, `training_metrics.json`, `evaluation_metrics.json`, `model_comparison.json`
- `research_validation_report.json`, `preprocessing_config.json`, `feature_schema.json`
- `dataset_audit_summary.json`, `metadata_validation.json`, `behavioral_analysis_report.json`, `manifest.json`

## G. AdaptLearn integration

- **Domain Boundary:** AdaptLearn's production curriculum in `backend/` teaches **Introduction to Python Programming** using a 14-feature PostgreSQL schema ([`backend/app/ml/feature_engineering.py`](backend/app/ml/feature_engineering.py)) with synthetic/demo models in `backend/models/` served by `/api/v1/ml/students/me/predict`.
- **Isolated FastAPI EdNet Interface ([`backend/app/ml/ednet_prediction.py`](backend/app/ml/ednet_prediction.py), [`backend/app/api/v1/ml.py`](backend/app/api/v1/ml.py)):** Exposes `GET /api/v1/ml/ednet/status` and `POST /api/v1/ml/ednet/predict` using `EdNetPredictionRequest` (`extra="forbid"`, rejecting leaky keys or Python curriculum IDs with HTTP `422`), loading only `ml_pipeline/artifacts/ednet_kt1/best_ednet_kt1_model.pkl`, returning domain & calibration metadata, and leaving all Python mastery/adaptive logic completely untouched.

## H. Research integrity

1. **Real EdNet-KT1 Interaction Corpus & Supervised Evaluation:** Computed from authentic student CSV files in `KT1/` joined against official `contents/questions.csv` (`10,000`-student uniform sample, `1,144,048` rows — never misrepresented as full 95.3M-row supervised training).
2. **Real EdNet Unsupervised Profiling:** Evaluated strictly with internal clustering/anomaly metrics (`Silhouette`, `CH`, `DB`), never supervised accuracy/F1.
3. **Synthetic Unit-Test Fixtures (`ml_pipeline/tests/`):** Used solely to verify code mechanics, leakage guards, and split invariants.
4. **AdaptLearn Synthetic Demo Data (`data/synthetic/`, `backend/models/`):** Pre-existing `N=20` Python demo records (`SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS`).
5. **Real Human Pilot Data:** **NONE COLLECTED** (`RESEARCH_DATA_COLLECTION_ENABLED=false`). Using EdNet-KT1 proves technical predictive modeling on historical TOEIC logs, **not** educational effectiveness on live AdaptLearn learners.

## I. Current project status & Advanced Tuning Link

- **EdNet-KT1 Execution Status:** **`SUPERVISED TRAINING, HYPERPARAMETER OPTIMIZATION, CALIBRATION & EVALUATION COMPLETED`** (`10,000`-student representative cohort with official `contents/questions.csv`; `ml_pipeline/tests`: `13 passed`).
- **Advanced HPO & Optimization Report:** [`docs/EDNET_KT1_ADVANCED_HYPERPARAMETER_TUNING_REPORT.md`](docs/EDNET_KT1_ADVANCED_HYPERPARAMETER_TUNING_REPORT.md) (Platt-calibrated XGBoost `best_tuned_ednet_model.pkl` lifted Protocol B ROC-AUC **`0.6661 -> 0.7632`**, PR-AUC **`0.7728 -> 0.8504`**, and reduced ECE **`0.1303 -> 0.0076`**, with isolated `model_variant="tuned" | "baseline"` support on `POST /api/v1/ml/ednet/predict`).
- **Continuation Execution Report:** [`docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md`](docs/EDNET_KT1_CONTINUATION_EXECUTION_REPORT.md)

---

## Summary

```text
Software / Infrastructure: COMPLETE
Phase 14: SOFTWARE COMPLETE
Pilot Readiness: READY
Human UAT: PENDING
Real-World Pilot: PENDING
Educational Validation: PENDING
Real Learner Outcomes: PENDING
```

**Created and Built by Anand D**
