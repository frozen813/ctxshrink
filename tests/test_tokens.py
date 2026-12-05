import hashlib
from importlib.resources import as_file, files

import tiktoken.load as tiktoken_load

from ctxshrink.tokens import (
    CL100K_SHA256,
    FallbackCounter,
    _load_tiktoken_counter,
    count_tokens,
    get_counter,
    reset_counter_cache,
)


def test_bundled_rank_table_hash():
    resource = files("ctxshrink").joinpath("data/cl100k_base.tiktoken")
    with as_file(resource) as path:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == CL100K_SHA256


def test_hello_world_matches_cl100k():
    counter = get_counter()
    assert counter.name == "tiktoken:cl100k_base"
    assert counter.count("") == 0
    assert counter.count("hello world") == 2
    assert counter.count("Hello, world!") == 4
    assert counter.count("The rollback code is E_PORTAL_441.") == 10
    assert count_tokens("hello world") == 2


def test_truncate_stays_within_budget():
    counter = get_counter()
    text = "The rollback code is E_PORTAL_441 and the config path is deploy/portal.toml."
    clipped = counter.truncate(text, 4)
    assert counter.count(clipped) <= 4
    assert clipped != text
    assert counter.truncate("", 3) == ""
    assert counter.truncate(text, 0) == ""
    assert counter.truncate(text, counter.count(text)) == text


def test_encoder_is_built_from_the_local_file(monkeypatch):
    original = tiktoken_load.read_file

    def guarded(blobpath):
        if "://" in str(blobpath):
            raise AssertionError(blobpath)
        return original(blobpath)

    monkeypatch.setattr(tiktoken_load, "read_file", guarded)
    reset_counter_cache()
    counter = _load_tiktoken_counter()
    assert counter.count("hello world") == 2
    reset_counter_cache()
    assert get_counter().count("a\nb\n\n\nc") == 5


def test_fallback_counter_is_reversible_and_bounded():
    counter = FallbackCounter()
    samples = ["Hello, world!", "naïve 世界 — 42.\n", "hi 😀", "a\tb  c"]
    for sample in samples:
        assert "".join(counter.pieces(sample)) == sample
        assert counter.count(sample) == len(counter.pieces(sample))
    long = "alpha beta gamma delta " * 10
    clipped = counter.truncate(long, 3)
    assert counter.count(clipped) <= 3
