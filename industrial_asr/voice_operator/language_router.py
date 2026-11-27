"""Safe full-utterance language fallback policy for the Qt voice operator."""

from __future__ import annotations

from typing import Any


def select_language_fallback(
    primary_result: Any,
    primary_intent: dict[str, Any],
    fallback_result: Any | None,
    fallback_intent: dict[str, Any] | None,
) -> tuple[Any, dict[str, Any]]:
    """Select a complete-utterance fallback without overriding a real command.

    ``zh`` is the production primary path. A second language candidate may
    replace it only when the primary utterance produced no command. An
    already recognized but invalid command such as ``ApplySpeed(6)`` must stay
    primary and be rejected by parameter validation; silently replacing it
    with another candidate could turn an invalid spoken value into unintended
    motion.
    """
    if primary_intent.get("command") is not None:
        return primary_result, primary_intent
    if fallback_result is not None and (fallback_intent or {}).get("command") is not None:
        return fallback_result, fallback_intent or {}
    return primary_result, primary_intent
