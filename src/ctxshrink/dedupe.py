"""Exact and near-duplicate removal for paragraphs and chat messages.

Near-duplicates are Jaccard similarity over word shingles of size 3. Texts
with fewer than three words are not near-duplicate candidates, so short
replies stay. Message comparison is limited to the same role.

Paragraph exact-dedupe ignores very short chunks (under 40 characters and
fewer than three words) so repeated ack lines in a prompt are not collapsed.
Message exact-dedupe applies at any length, including a repeated "ok".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ctxshrink.lexical import jaccard, normalize_key, shingles
from ctxshrink.normalize import split_by_fences

_PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass
class DedupeStats:
    exact_removed: int = 0
    near_removed: int = 0


def _paragraphs(text: str) -> list[str]:
    return [part.strip("\n") for part in _PARAGRAPH_RE.split(text) if part.strip()]


def split_chunks(text: str) -> list[str]:
    """Blank-line paragraphs, with each fenced code block kept whole."""
    chunks: list[str] = []
    for kind, segment in split_by_fences(text):
        if kind == "code":
            stripped = segment.strip()
            if stripped:
                chunks.append(stripped)
            continue
        chunks.extend(_paragraphs(segment))
    return chunks


def _dedupe_strings(
    items: list[str],
    *,
    roles: list[str] | None,
    threshold: float,
    keep: str,
    min_exact_chars: int,
) -> tuple[list[int], DedupeStats]:
    stats = DedupeStats()
    order = list(range(len(items)))
    if keep == "last":
        order.reverse()
    kept_positions: list[int] = []
    kept_records: list[tuple[str, str, set[tuple[str, ...]]]] = []
    for position in order:
        text = items[position]
        role = roles[position] if roles is not None else ""
        key = normalize_key(text)
        grams = shingles(text)
        exact = False
        near = False
        for kept_role, kept_key, kept_grams in kept_records:
            if kept_role != role:
                continue
            long_enough = min_exact_chars == 0 or len(key) >= min_exact_chars or bool(grams)
            if key == kept_key and long_enough:
                exact = True
                break
            if grams and kept_grams and jaccard(grams, kept_grams) >= threshold:
                near = True
                break
        if exact:
            stats.exact_removed += 1
            continue
        if near:
            stats.near_removed += 1
            continue
        kept_positions.append(position)
        kept_records.append((role, key, grams))
    kept_positions.sort()
    return kept_positions, stats


def dedupe_text(text: str, *, threshold: float, keep: str) -> tuple[str, DedupeStats]:
    chunks = split_chunks(text)
    if not chunks:
        return text, DedupeStats()
    indexes, stats = _dedupe_strings(
        chunks,
        roles=None,
        threshold=threshold,
        keep=keep,
        min_exact_chars=40,
    )
    if len(indexes) == len(chunks):
        return text, stats
    return "\n\n".join(chunks[index] for index in indexes), stats


def dedupe_indexed(
    texts: list[str],
    roles: list[str],
    *,
    threshold: float,
    keep: str,
) -> tuple[list[int], DedupeStats]:
    return _dedupe_strings(
        texts,
        roles=roles,
        threshold=threshold,
        keep=keep,
        min_exact_chars=0,
    )
