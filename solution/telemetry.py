from __future__ import annotations

def estimate_tokens(text: str) -> int:
    return max(0, round(len(text) / 4))

def api_cost(input_tokens: int, output_tokens: int, input_price: float, output_price: float) -> float:
    return round((input_tokens * input_price + output_tokens * output_price) / 1_000_000, 8)
