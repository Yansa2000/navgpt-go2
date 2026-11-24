"""User-supplied comparison rates; estimates are not SDK-reported charges.

Usage fields are disjoint: input_tokens excludes cached reads and any separately
reported cache creation. The current Codex SDK does not report cache creation.
"""
from decimal import Decimal


CODEX_USD_PER_MILLION = {
    "input_tokens": "2.00",
    "cache_read_input_tokens": "0.10",
    "cache_creation_input_tokens": "2.50",
    "output_tokens": "10.00",
}


def estimate_codex_cost(usage: dict) -> dict:
    """Price available normalized token counts; absent usage stays unknown."""
    decimal_costs = {
        key: Decimal(str(usage[key])) * Decimal(rate) / Decimal(1_000_000)
        for key, rate in CODEX_USD_PER_MILLION.items()
        if usage.get(key) is not None
    }
    total = sum(decimal_costs.values(), Decimal(0))
    costs = {key: float(value) for key, value in decimal_costs.items()}
    return {
        "source": "user_supplied_rates",
        "currency": "USD",
        "usd_per_million_tokens": dict(CODEX_USD_PER_MILLION),
        "cost_by_token_type_usd": costs,
        "total_usd": float(total) if costs else None,
        "missing_usage_fields": [key for key in CODEX_USD_PER_MILLION if usage.get(key) is None],
        "note": "Estimate from reported tokens; unreported categories are excluded, not assumed zero. Not an actual charged amount.",
    }
