"""
Static fallback responses — Phase 6 LLM Tutor Service.

When the LLM provider is unavailable, these deterministic fallbacks
are returned so the API remains operational.

IMPORTANT:
  - Fallback responses are clearly marked as fallbacks (is_fallback=True).
  - They never claim to be AI-generated.
  - They are educational stubs, not fabricated expert content.
"""
from __future__ import annotations

from app.llm.base import LLMResponse


# ─── Generic Fallback Templates ───────────────────────────────────────────────

_FALLBACK_CHAT = (
    "I'm sorry, the AI tutor is temporarily unavailable. "
    "Please try again in a few moments, or consult your course materials and teacher."
)

_FALLBACK_EXPLAIN = (
    "The AI explanation service is temporarily unavailable. "
    "Please review your course notes or textbook for an explanation of this topic. "
    "Try again shortly."
)

_FALLBACK_HINT = (
    "Hint service is temporarily unavailable. "
    "Try breaking the problem into smaller steps. "
    "Review relevant examples from your course materials."
)

_FALLBACK_FEEDBACK = (
    "Answer feedback is temporarily unavailable. "
    "Please review the correct answer in your course materials."
)

_FALLBACK_SUMMARY = """{
  "title": "Revision Notes (Unavailable)",
  "key_points": ["AI summary service is temporarily unavailable. Please review your course materials."],
  "important_terms": [],
  "common_mistakes": [],
  "quick_review": "The AI summary service is temporarily unavailable. Please try again shortly."
}"""

_FALLBACK_STUDY_PLAN = (
    "Study plan guidance is temporarily unavailable. "
    "Your study plan items are still visible in your dashboard. "
    "Focus on the first activity listed and work through them in order."
)

_FALLBACK_QUIZ = """{
  "title": "Quiz (Unavailable)",
  "topic": "Unknown",
  "questions": []
}"""


# ─── Public API ───────────────────────────────────────────────────────────────

def get_fallback_response(request_type: str) -> LLMResponse:
    """
    Return a deterministic fallback LLMResponse for the given request type.

    Parameters
    ----------
    request_type : One of: chat, explain, hint, feedback, summarize,
                   study_plan_assistance, generate_quiz.

    Returns
    -------
    LLMResponse with is_fallback=True and appropriate fallback text.
    """
    _map = {
        "chat": _FALLBACK_CHAT,
        "explain": _FALLBACK_EXPLAIN,
        "hint": _FALLBACK_HINT,
        "feedback": _FALLBACK_FEEDBACK,
        "summarize": _FALLBACK_SUMMARY,
        "study_plan_assistance": _FALLBACK_STUDY_PLAN,
        "generate_quiz": _FALLBACK_QUIZ,
    }
    text = _map.get(request_type, _FALLBACK_CHAT)
    return LLMResponse(
        text=text,
        provider="fallback",
        model="static",
        is_fallback=True,
    )
