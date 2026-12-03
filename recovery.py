"""Dependency-free stop/recovery helpers for the Agentic RAG workflow."""
from __future__ import annotations

from typing import Any


def choose_next_step(state: dict[str, Any], *, max_rounds: int) -> str:
    """Choose retry, synthesis, or recovery from the current evidence assessment."""
    if state.get("recovery_reason"):
        return "recover"
    if state.get("sufficient"):
        return "synthesize"
    if state.get("round", 0) >= max_rounds:
        return "synthesize" if state.get("relevant") else "recover"
    return "plan"


def recover_answer(question: str, evidence: list[dict[str, Any]], *, reason: str) -> str:
    """Return a clear dead-end response without inventing claims or citations."""
    valid_hits = [hit for hit in evidence if isinstance(hit, dict) and isinstance(hit.get("text"), str) and hit["text"].strip()]
    if not valid_hits:
        return f"I couldn't find relevant information to answer: {question}\nReason: {reason}"
    return (
        f"I couldn't find enough relevant information to answer: {question}\n"
        f"Reason: {reason}\n"
        "I won't infer an answer without supporting evidence."
    )
