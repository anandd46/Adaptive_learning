"""
Main API v1 router — aggregates all sub-routers.
Phase 1: auth
Phase 2: events, sessions, students, teacher
Phase 3: knowledge_gaps
Phase 4: ml
Phase 5: adaptive
Phase 6: tutor (LLM)
Phase 7: rag (RAG Service)
"""
from fastapi import APIRouter

from app.api.v1 import auth, events, students, teachers, knowledge_gaps, ml, adaptive, tutor, rag, explainability, knowledge_graph

router = APIRouter(prefix="/api/v1")

# ─── Phase 1 ─────────────────────────────────────────────────────────────────
router.include_router(auth.router)

# ─── Phase 2 & 3 — Data, Learning Analytics & Knowledge Gaps ────────────────
router.include_router(events.router)          # /events
router.include_router(events.session_router)  # /sessions
router.include_router(students.router)        # /students/me, /students/me/mastery, etc.
router.include_router(knowledge_gaps.student_router) # /students/me/knowledge-gaps
router.include_router(teachers.router)        # /teacher/dashboard, /teacher/students
router.include_router(knowledge_gaps.teacher_router) # /teacher/students/{id}/knowledge-gaps
router.include_router(ml.router)              # /ml/models, /ml/students/me/predict, etc.

# ─── Phase 5 — Adaptive Engine ───────────────────────────────────────────────
router.include_router(adaptive.student_router)   # /students/me/recommendations, /learning-path, /study-plan
router.include_router(adaptive.teacher_router)   # /teacher/students/{id}/recommendations, /study-plan

# ─── Phase 6 — LLM Tutor ─────────────────────────────────────────────────────
router.include_router(tutor.router)              # /tutor/chat, /explain, /hint, /generate-quiz, etc.

# ─── Phase 7 — RAG Service ───────────────────────────────────────────────────
router.include_router(rag.router)                # /rag/documents, /rag/search, /rag/ask, /rag/chat

# ─── Phase 8 — Explainability Service ───────────────────────────────────
router.include_router(explainability.router)     # /explain/students/me/..., /explain/teacher/...

# ─── Phase 9 — Knowledge Graph Service ───────────────────────────────
router.include_router(knowledge_graph.router)    # /knowledge-graph/concepts, /relationships, ...

# Future phases:
# from app.api.v1 import experiments
