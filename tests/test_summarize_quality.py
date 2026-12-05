from ctxshrink.quality import measure
from ctxshrink.summarize import extractive_summary
from ctxshrink.tokens import get_counter


def test_extractive_summary_is_deterministic_and_prefers_specific_facts():
    counter = get_counter()
    salient = "The config file is deploy/portal.toml and the error code is E_PORTAL_441."
    filler = [
        "I like sunny weather at the beach with a long walk.",
        "Bananas are yellow and people often pack them for lunch.",
        "The museum opens late on a quiet afternoon in town.",
        "Someone mentioned a picnic but not a service incident.",
    ]
    text = "\n".join([filler[0], salient, filler[1], filler[2], salient, filler[3]])
    budget = counter.count(salient) + 4
    first = extractive_summary(text, counter, budget)
    second = extractive_summary(text, counter, budget)
    assert first.text == second.text
    assert counter.count(first.text) <= budget
    assert "E_PORTAL_441" in first.text
    assert "deploy/portal.toml" in first.text
    assert first.units_seen > first.units_kept


def test_extractive_summary_preserves_order():
    counter = get_counter()
    text = (
        "Alpha identifier ALPHA_KEEP_1 is the first fact in the note. "
        "Bananas are yellow and people often pack them for lunch today. "
        "Omega identifier OMEGA_KEEP_2 is the later fact in the note."
    )
    # Large enough to keep both specific sentences, small enough to drop filler.
    budget = counter.count(text) - 5
    summary = extractive_summary(text, counter, budget)
    alpha = summary.text.find("ALPHA_KEEP_1")
    omega = summary.text.find("OMEGA_KEEP_2")
    assert alpha != -1 and omega != -1
    assert alpha < omega
    assert counter.count(summary.text) <= budget


def test_hard_truncate_when_one_unit_exceeds_budget():
    counter = get_counter()
    text = "E_PORTAL_441 " * 40
    result = extractive_summary(text, counter, 6)
    assert counter.count(result.text) <= 6
    assert result.hard_truncated


def test_quality_metrics_for_identical_and_disjoint_text():
    same = measure("E_PORTAL_441 lives in deploy/portal.toml.", "E_PORTAL_441 lives in deploy/portal.toml.", original_tokens=10, output_tokens=10)
    assert same.keyword_coverage == 1
    assert same.entity_coverage == 1
    assert same.rouge1_recall == 1
    assert same.rouge2_recall == 1
    assert same.compression_ratio == 1
    assert same.missing_keywords == []

    disjoint = measure(
        "The error code is E_PORTAL_441 in deploy/portal.toml for Northwind Analytics.",
        "Bananas are yellow.",
        original_tokens=20,
        output_tokens=4,
    )
    assert disjoint.keyword_coverage < 0.5
    assert disjoint.rouge1_recall < 0.5
    assert 0.0 <= disjoint.entity_coverage <= 1.0
    assert disjoint.compression_ratio == 0.2
    assert "e_portal_441" in disjoint.missing_keywords or "portal.toml" in disjoint.missing_keywords
