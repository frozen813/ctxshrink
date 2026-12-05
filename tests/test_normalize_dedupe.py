from ctxshrink.dedupe import dedupe_indexed, dedupe_text
from ctxshrink.lexical import jaccard, shingles
from ctxshrink.normalize import normalize_whitespace, remove_boilerplate


def test_whitespace_collapses_prose_and_keeps_code_fence():
    raw = "Hello   world.   \r\n\r\n\r\n\r\nNext.\n\n```python\nx  =  1\n```\n"
    cleaned, removed = normalize_whitespace(raw)
    assert removed > 0
    assert "Hello world." in cleaned
    assert "x  =  1" in cleaned
    assert "\n\n\n" not in cleaned
    again, removed_again = normalize_whitespace(cleaned)
    assert again == cleaned
    assert removed_again == 0


def test_boilerplate_removes_filler_and_keeps_concrete_lines():
    text = "\n".join(
        [
            "Sure, I'll look into that.",
            "Happy to help!",
            "Let me think step by step.",
            "Thinking...",
            "----",
            "As an AI language model, I cannot share hidden notes.",
            "The port is 8741 and the file is deploy/portal.toml.",
            "<!-- draft note: remove before publish -->",
            "Sure, the port is 8741.",
        ]
    )
    cleaned, removed = remove_boilerplate(text)
    assert removed >= 5
    assert "I'll look into that" not in cleaned
    assert "Happy to help" not in cleaned
    assert "Thinking" not in cleaned
    assert "hidden notes" not in cleaned
    assert "draft note" not in cleaned
    assert "deploy/portal.toml" in cleaned
    assert "Sure, the port is 8741." in cleaned


def test_exact_and_near_paragraph_dedupe():
    repeated = (
        "DUPLICATE_POLICY_BLOCK: generated patches must pass the linter and must name "
        "the owner before they are published to the audit log."
    )
    near_a = (
        "The portal sync worker retries three times before it opens a ticket for the "
        "oncall channel and records the build id in the audit log."
    )
    near_b = (
        "The portal sync worker retries three times before it opens a ticket for the "
        "oncall channel and records the build id in the audit log file."
    )
    assert jaccard(shingles(near_a), shingles(near_b)) >= 0.82
    text = "\n\n".join([repeated, "A unique sentence about bananas stays.", repeated, near_a, near_b])
    shrunk, stats = dedupe_text(text, threshold=0.82, keep="first")
    assert stats.exact_removed == 1
    assert stats.near_removed == 1
    assert shrunk.count(repeated) == 1
    assert "bananas" in shrunk
    assert near_a in shrunk
    assert near_b not in shrunk


def test_message_dedupe_is_role_sensitive_and_keeps_short_replies():
    texts = [
        "ok",
        "ok",
        "yes",
        "yeah",
        "The export failed with code E_NOTES_19 after the update.",
        "The export failed with code E_NOTES_19 after the update.",
    ]
    roles = ["user", "user", "user", "user", "user", "assistant"]
    indexes, stats = dedupe_indexed(texts, roles, threshold=0.82, keep="first")
    kept = [texts[index] for index in indexes]
    assert stats.exact_removed == 1
    assert "yes" in kept and "yeah" in kept
    assert kept.count("The export failed with code E_NOTES_19 after the update.") == 2


def test_dedupe_keep_last():
    texts = ["first copy of the same long incident note", "first copy of the same long incident note"]
    # too short for paragraph rules; message rule uses min_exact_chars 0
    indexes, stats = dedupe_indexed(texts, ["user", "user"], threshold=0.82, keep="last")
    assert stats.exact_removed == 1
    assert indexes == [1]
