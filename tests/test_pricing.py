import pytest

from ctxshrink.errors import UsageError
from ctxshrink.pricing import PRESETS, SNAPSHOT_DATE, input_cost_usd, resolve_price


def test_snapshot_presets_are_labeled_and_positive():
    assert SNAPSHOT_DATE == "2026-12-04"
    assert "gpt-4o-mini" in PRESETS
    assert PRESETS["gpt-4o-mini"].input_per_million == 0.15
    assert PRESETS["gpt-4o"].output_per_million == 10.0
    for preset in PRESETS.values():
        assert preset.input_per_million >= 0
        assert preset.output_per_million >= 0


def test_cost_math_and_overrides():
    assert input_cost_usd(1_000_000, 0.15) == pytest.approx(0.15)
    assert input_cost_usd(500, 2.5) == pytest.approx(0.00125)
    custom = resolve_price("gpt-4o-mini", 3.0, None)
    assert custom.input_per_million == 3.0
    assert custom.output_per_million == PRESETS["gpt-4o-mini"].output_per_million
    named = resolve_price("desk-model", 1.25, 4.0)
    assert named.preset == "desk-model"
    assert named.used_named_preset is False
    with pytest.raises(UsageError):
        resolve_price("missing-model", None, None)
    with pytest.raises(UsageError):
        resolve_price("gpt-4o", -1, None)
