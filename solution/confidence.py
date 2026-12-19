from __future__ import annotations

def calculate_confidence(relevance: float, clear: bool, agreement: float, exact_error_match: bool, conflict: bool) -> float:
    value = 0.15 + 0.40 * relevance + 0.15 * float(clear) + 0.20 * agreement + 0.15 * float(exact_error_match) - 0.20 * float(conflict)
    return round(max(0.0, min(1.0, value)), 4)
