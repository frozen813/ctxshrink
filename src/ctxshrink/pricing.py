"""Static USD price presets.

Figures are standard (non-batch, non-cached) list prices copied from the
OpenAI pricing page on 2026-12-04. They are estimates for comparing a shrink,
not a bill. Cached-input discounts are not applied. Prices change.
"""

from __future__ import annotations

from dataclasses import dataclass

from ctxshrink.errors import UsageError

SNAPSHOT_DATE = "2026-12-04"
SNAPSHOT_SOURCE = "OpenAI API pricing page, standard tier, read 2026-12-04"

DISCLAIMER = (
    "Cost figures are estimates only. They multiply token counts by a static "
    f"USD-per-million snapshot ({SNAPSHOT_DATE}, {SNAPSHOT_SOURCE}). "
    "Providers change prices, cached-input discounts are not applied, and the "
    "token count is cl100k_base (or the regex fallback), not a provider invoice. "
    "Savings use the input price only. The output price is shown for reference."
)


@dataclass(frozen=True)
class PricePreset:
    """USD per 1,000,000 tokens."""

    input_per_million: float
    output_per_million: float
    note: str


# Keys are the names accepted by --model.
PRESETS: dict[str, PricePreset] = {
    "gpt-4o-mini": PricePreset(
        0.15,
        0.60,
        "OpenAI gpt-4o-mini standard input/output list price.",
    ),
    "gpt-4o": PricePreset(
        2.50,
        10.00,
        "OpenAI gpt-4o standard input/output list price.",
    ),
    "gpt-4.1-mini": PricePreset(
        0.40,
        1.60,
        "OpenAI gpt-4.1-mini standard input/output list price.",
    ),
    "gpt-4.1": PricePreset(
        2.00,
        8.00,
        "OpenAI gpt-4.1 standard input/output list price.",
    ),
    "gpt-5-mini": PricePreset(
        0.25,
        2.00,
        "OpenAI gpt-5-mini standard input/output list price.",
    ),
    "gpt-5": PricePreset(
        1.25,
        10.00,
        "OpenAI gpt-5 standard input/output list price.",
    ),
    "o3": PricePreset(
        2.00,
        8.00,
        "OpenAI o3 standard input/output list price.",
    ),
}


def list_preset_lines() -> list[str]:
    lines = [
        f"Price snapshot {SNAPSHOT_DATE} ({SNAPSHOT_SOURCE}).",
        "USD per 1,000,000 tokens. Estimates only; prices change.",
        f"{'preset':<16} {'input':>10} {'output':>10}",
    ]
    for name in sorted(PRESETS):
        preset = PRESETS[name]
        lines.append(
            f"{name:<16} {preset.input_per_million:>10.4f} {preset.output_per_million:>10.4f}"
        )
    return lines


def input_cost_usd(tokens: int, usd_per_million: float) -> float:
    return (tokens / 1_000_000) * usd_per_million


@dataclass(frozen=True)
class ResolvedPrice:
    preset: str
    input_per_million: float
    output_per_million: float
    used_named_preset: bool


def resolve_price(
    model: str,
    price_in: float | None,
    price_out: float | None,
) -> ResolvedPrice:
    """Resolve a preset name and optional per-million overrides.

    An unknown name is accepted when both overrides are provided, so a local
    price can be attached to any label without editing the preset table.
    """
    if price_in is not None and price_in < 0:
        raise UsageError("price-in must be >= 0")
    if price_out is not None and price_out < 0:
        raise UsageError("price-out must be >= 0")
    preset = PRESETS.get(model)
    if preset is None:
        if price_in is None or price_out is None:
            known = ", ".join(sorted(PRESETS))
            raise UsageError(
                f"unknown price preset {model!r}. "
                f"Pass both --price-in and --price-out, or choose one of: {known}"
            )
        return ResolvedPrice(model, float(price_in), float(price_out), False)
    return ResolvedPrice(
        model,
        float(price_in) if price_in is not None else preset.input_per_million,
        float(price_out) if price_out is not None else preset.output_per_million,
        True,
    )
