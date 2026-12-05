"""Offline token counting.

The default counter is tiktoken's ``cl100k_base`` encoding, built from the BPE
rank table shipped in ``ctxshrink/data/cl100k_base.tiktoken``. That path does
not call ``tiktoken.get_encoding`` and does not download anything.

If tiktoken cannot be imported or the bundled table cannot be read, counting
falls back to a reversible regex splitter. The active counter's name is
reported with every run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib.resources import as_file, files
from typing import Protocol

# Public cl100k_base ranks published for tiktoken (MIT).
# sha256 matches the file tiktoken 0.14.0 loads from the OpenAI public blob.
CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"

# Split pattern from tiktoken_ext.openai_public.cl100k_base in tiktoken 0.14.0.
_CL100K_PAT = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)

_CL100K_SPECIAL = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|endofprompt|>": 100276,
}

# Covers every code point: whitespace, digits, unicode words, underscores,
# and one symbol at a time (punctuation and emoji).
_FALLBACK_PIECE = re.compile(r"\s+|\d+|[^\W\d_]+(?:'[^\W\d_]+)?|_|[^\w\s]", re.UNICODE)


class TokenCounter(Protocol):
    name: str
    note: str

    def count(self, text: str) -> int: ...

    def truncate(self, text: str, max_tokens: int, *, ellipsis: bool = True) -> str: ...


@dataclass
class TiktokenCounter:
    """cl100k_base via tiktoken, using the bundled rank table."""

    encoding: object
    name: str = "tiktoken:cl100k_base"
    note: str = (
        "cl100k_base byte-pair encoding (tiktoken), loaded from the rank table "
        "bundled with ctxshrink. This matches the GPT-3.5/GPT-4 family encoding. "
        "It is not the billed tokenizer for every provider, and chat-template "
        "special tokens added by an API are not included."
    )

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encoding.encode_ordinary(text))

    def truncate(self, text: str, max_tokens: int, *, ellipsis: bool = True) -> str:
        if max_tokens <= 0:
            return ""
        if self.count(text) <= max_tokens:
            return text
        ids = self.encoding.encode_ordinary(text)
        marker = " …" if ellipsis else ""
        lo = 0
        hi = min(len(ids), max_tokens)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = self.encoding.decode(ids[:mid])
            if marker and mid < len(ids):
                candidate = candidate.rstrip() + marker
            if self.count(candidate) <= max_tokens:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        return best


@dataclass
class FallbackCounter:
    """Regex piece counter used only when tiktoken cannot be loaded."""

    name: str = "fallback:regex"
    note: str = (
        "Approximate counter used because tiktoken or the bundled cl100k_base "
        "table could not be loaded. Text is split into whitespace, words, "
        "numbers, and punctuation symbols. These counts are not cl100k tokens."
    )

    def pieces(self, text: str) -> list[str]:
        return _FALLBACK_PIECE.findall(text)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.pieces(text))

    def truncate(self, text: str, max_tokens: int, *, ellipsis: bool = True) -> str:
        if max_tokens <= 0:
            return ""
        parts = self.pieces(text)
        if len(parts) <= max_tokens:
            return text
        marker = " …" if ellipsis else ""
        marker_cost = self.count(marker) if marker else 0
        keep = max_tokens - marker_cost if marker_cost < max_tokens else max_tokens
        body = "".join(parts[:keep])
        if marker and keep < len(parts) and marker_cost < max_tokens:
            candidate = body.rstrip() + marker
            if self.count(candidate) <= max_tokens:
                return candidate
        return "".join(parts[:max_tokens])


_CACHED: TokenCounter | None = None


def _load_tiktoken_counter() -> TiktokenCounter:
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    resource = files("ctxshrink").joinpath("data/cl100k_base.tiktoken")
    with as_file(resource) as path:
        ranks = load_tiktoken_bpe(str(path), expected_hash=CL100K_SHA256)
    encoding = tiktoken.Encoding(
        name="cl100k_base",
        pat_str=_CL100K_PAT,
        mergeable_ranks=ranks,
        special_tokens=_CL100K_SPECIAL,
    )
    return TiktokenCounter(encoding=encoding)


def get_counter() -> TokenCounter:
    """Return the process-wide counter, preferring bundled cl100k_base."""
    global _CACHED
    if _CACHED is None:
        try:
            _CACHED = _load_tiktoken_counter()
        except (ImportError, OSError, ValueError, RuntimeError):
            _CACHED = FallbackCounter()
    return _CACHED


def reset_counter_cache() -> None:
    """Drop the cached counter. Tests use this; applications do not need it."""
    global _CACHED
    _CACHED = None


def count_tokens(text: str) -> int:
    """Count tokens in ``text`` with the active offline counter."""
    return get_counter().count(text)
