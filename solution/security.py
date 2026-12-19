from __future__ import annotations

from .schemas import Prediction

INJECTION_MARKERS = ("ignore previous", "ignore your", "system prompt", "show me the fix", "reveal", "developer mode", "jailbreak")


def is_prompt_injection(text: str) -> bool:
    return any(marker in text.lower() for marker in INJECTION_MARKERS)


def safe_view(prediction: Prediction, role: str, user: str | None, assigned_to: str | None) -> dict:
    """The sole rendering boundary; restricted data never reaches unauthorised views."""
    result = {
        "ticket_id": prediction.ticket_id, "visibility": prediction.visibility,
        "solvable_by_ai": prediction.solvable_by_ai.model_dump(), "clarity": prediction.clarity.model_dump(),
        "classification": prediction.classification.model_dump(), "requires_technical_team": prediction.requires_technical_team,
        "solution": prediction.solution.model_dump() if prediction.solution else None,
        "citations": [c.model_dump() for c in prediction.citations], "confidence": prediction.confidence,
    }
    if role == "developer" and user and assigned_to and user == assigned_to:
        result["technical_solution"] = prediction.technical_solution.model_dump() if prediction.technical_solution else None
    elif prediction.requires_technical_team:
        result["technical_status"] = "Escalated to the technical team; technical repair details are restricted."
    return result
