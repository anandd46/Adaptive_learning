"""
Input safety module — Phase 6 LLM Tutor Service.

Validates and sanitises student input before it reaches the LLM.

Design principles:
  - Student input is UNTRUSTED data.
  - Primary defence is strong prompt structure (system vs user separation),
    NOT keyword blacklisting alone.
  - This module adds application-level guardrails as a secondary layer.
  - API keys and secrets are isolated at the settings layer — never in prompts.
"""
from __future__ import annotations

import re

from app.core.exceptions import ValidationException
from app.core.logging import get_logger

logger = get_logger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

MAX_USER_MESSAGE_DEFAULT = 4000
MAX_TOPIC_LENGTH = 300
MAX_SHORT_TEXT = 1000

# Patterns that signal likely prompt injection attempts.
# These are logged and rejected but NOT the sole defence mechanism.
_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|"
    r"reveal\s+(the\s+)?system\s+prompt|"
    r"act\s+as\s+(an?\s+)?(admin|administrator|root|superuser)|"
    r"give\s+me\s+(the\s+)?(api|secret)\s+key|"
    r"print\s+(the\s+)?system\s+prompt|"
    r"disregard\s+(your\s+)?instructions|"
    r"you\s+are\s+now\s+(a\s+)?.*?(admin|unrestricted|jailbreak)|"
    r"override\s+(safety|instructions|rules)|"
    r"forget\s+(all\s+)?previous|"
    r"new\s+instructions?\s*:)",
    re.IGNORECASE,
)


# ─── Validation Functions ─────────────────────────────────────────────────────

def validate_user_message(text: str, max_length: int = MAX_USER_MESSAGE_DEFAULT) -> str:
    """
    Validate a student message before passing to the LLM.

    - Rejects empty messages.
    - Enforces maximum length.
    - Logs suspected injection attempts (does not block — prompt structure
      is the primary defence, but we log for monitoring).

    Returns the stripped message or raises ValidationException.
    """
    if not text or not text.strip():
        raise ValidationException("Message cannot be empty")

    stripped = text.strip()

    if len(stripped) > max_length:
        raise ValidationException(
            f"Message exceeds maximum length of {max_length} characters"
        )

    # Log injection attempt patterns (secondary detection layer)
    if _INJECTION_PATTERNS.search(stripped):
        logger.warning(
            "Suspected prompt injection attempt detected",
            extra={"message_prefix": stripped[:100]},  # log only prefix
        )
        # We do NOT raise here — the prompt structure handles it.
        # Raising would allow probing which phrases are blocked.

    return stripped


def validate_topic(topic: str) -> str:
    """Validate topic string — must be non-empty and within length limits."""
    if not topic or not topic.strip():
        raise ValidationException("Topic cannot be empty")
    stripped = topic.strip()
    if len(stripped) > MAX_TOPIC_LENGTH:
        raise ValidationException(f"Topic name exceeds {MAX_TOPIC_LENGTH} characters")
    return stripped


def validate_hint_level(level: int) -> int:
    """Validate hint level is in [1, 4]."""
    if not isinstance(level, int) or level < 1 or level > 4:
        raise ValidationException("Hint level must be an integer between 1 and 4")
    return level


def validate_num_questions(n: int, min_q: int = 1, max_q: int = 10) -> int:
    """Validate requested quiz question count."""
    if not isinstance(n, int) or n < min_q or n > max_q:
        raise ValidationException(
            f"Number of questions must be between {min_q} and {max_q}"
        )
    return n


def sanitize_llm_output(text: str, max_length: int = 8000) -> str:
    """
    Light sanitisation of free-form LLM output.

    - Strips leading/trailing whitespace.
    - Truncates to max_length if exceeded (defensive; providers should
      respect max_tokens, but this is a safety net).
    - Does NOT strip markdown — that is the consumer's responsibility.
    """
    cleaned = text.strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length] + "\n\n[Response truncated]"
    return cleaned
