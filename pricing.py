"""Dated price table: turns real token counts into real cost.

Why a dated table (not a constant): prices change. Each logged call stores the
`price_version` it was costed with, so the dashboard shows ACTUAL cost as it was
at the time, and updating a price never rewrites history.

To change a price: add a NEW row with a later `effective_from`; never edit old rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Price:
    model: str
    effective_from: date
    input_per_m: float         # USD per 1M normal input tokens
    cached_input_per_m: float  # USD per 1M cached input tokens
    output_per_m: float        # USD per 1M output tokens (thinking tokens are billed at this rate too)
    source: str                # where the number came from, so it is auditable


# Rupee conversion. The design doc's own figures imply ~85 ($0.00096 ~= Rs 0.08).
USD_TO_INR = 85.0

PRICE_TABLE: tuple[Price, ...] = (
    Price(
        model="gemini-3.1-flash-lite",
        effective_from=date(2026, 12, 30),
        input_per_m=0.25,
        cached_input_per_m=0.025,  # ASSUMPTION: 10% of input. We do not use caching, so it is never hit.
        output_per_m=1.50,
        source="Design doc section 7 (published paid-tier price)",
    ),
    Price(
        model="gemini-embedding-001",
        effective_from=date(2026, 12, 30),
        input_per_m=0.15,  # ASSUMPTION: confirm on Google's pricing page; cost is negligible either way.
        cached_input_per_m=0.15,
        output_per_m=0.0,
        source="Assumed - verify",
    ),
)


@dataclass(frozen=True)
class Cost:
    usd: float
    inr: float
    price_version: str  # e.g. "2026-12-30" - which table row was used


def price_for(model: str, on: date | None = None) -> Price:
    """Pick the newest price row for `model` that was already effective on `on` (default: today)."""
    on = on or date.today()
    rows = [p for p in PRICE_TABLE if p.model == model and p.effective_from <= on]
    if not rows:
        raise KeyError(f"No price configured for model '{model}' on {on}. Add a row to PRICE_TABLE.")
    return max(rows, key=lambda p: p.effective_from)


def compute_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    thinking_tokens: int = 0,
    on: date | None = None,
) -> Cost:
    """Cost of one call.

    `input_tokens` is Gemini's prompt_token_count, which already INCLUDES cached tokens,
    so we bill (input - cached) at the normal rate and the cached part at the cached rate.
    """
    p = price_for(model, on)
    fresh_input = max(input_tokens - cached_tokens, 0)
    usd = (
        fresh_input * p.input_per_m
        + cached_tokens * p.cached_input_per_m
        + (output_tokens + thinking_tokens) * p.output_per_m
    ) / 1_000_000
    return Cost(usd=usd, inr=usd * USD_TO_INR, price_version=p.effective_from.isoformat())
