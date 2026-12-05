"""Shared lexical helpers for dedupe, extraction, and quality metrics."""

from __future__ import annotations

import re

# Function words. Salience scoring and ROUGE ignore these so repeated
# glue does not look like important content.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can can't cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's i i'd i'll i'm i've
    if in into is isn't it it's its itself let's me more most my myself no nor
    not of off on once only or other ought our ours ourselves out over own same
    she she'd she'll she's should shouldn't so some such than that that's the
    their theirs them themselves then there there's these they they'd they'll
    they're they've this those through to too under until up very was wasn't we
    we'd we'll we're we've were weren't what what's when when's where where's
    which while who who's whom why why's with won't would wouldn't you you'd
    you'll you're you've your yours yourself yourselves
    """.split()
)

_TERM_RE = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_SPACE_RE = re.compile(r"\s+")


def terms(text: str) -> list[str]:
    """Content terms in order, with English stopwords and 1-character words removed.

    Digit-only tokens are kept. Identifiers such as ``e_portal_441`` stay whole.
    """
    found: list[str] = []
    for match in _TERM_RE.findall(text):
        token = match.lower()
        if token in STOPWORDS:
            continue
        if len(token) <= 1 and not token.isdigit():
            continue
        found.append(token)
    return found


def normalize_key(text: str) -> str:
    """Case-folded, whitespace-collapsed key for exact duplicate checks."""
    return _SPACE_RE.sub(" ", text.strip().lower())


def shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    """Word shingles. Empty when the text is shorter than ``size`` words."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < size:
        return set()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(left: set, right: set) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    union = len(left | right)
    if union == 0:
        return 0.0
    return len(left & right) / union
