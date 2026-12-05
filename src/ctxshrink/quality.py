"""Offline overlap metrics between an original text and a shrunk text.

These measure whether salient surface forms survived. They are not a judgment
of factual correctness or of how a model would answer.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ctxshrink.lexical import terms

_ENTITY_PHRASE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b")
_ENTITY_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
_ENTITY_NUMBER = re.compile(r"\b\d[\d,./:_-]{1,}\b")
_ENTITY_FILE = re.compile(
    r"\b[\w./\\-]+\.(?:py|json|jsonl|md|txt|ts|js|yml|yaml|toml|rs|go|java|rb|sh)\b"
)
_ENTITY_CODE = re.compile(r"`([^`\n]+)`")


@dataclass
class Quality:
    keyword_coverage: float
    entity_coverage: float
    rouge1_recall: float
    rouge2_recall: float
    compression_ratio: float
    missing_keywords: list[str]

    def as_dict(self) -> dict:
        return {
            "keyword_coverage": self.keyword_coverage,
            "entity_coverage": self.entity_coverage,
            "rouge1_recall": self.rouge1_recall,
            "rouge2_recall": self.rouge2_recall,
            "compression_ratio": self.compression_ratio,
            "missing_keywords": list(self.missing_keywords),
            "notes": (
                "keyword_coverage is the fraction of salient original terms still "
                "present. entity_coverage uses a deterministic extractor "
                "(capitalized phrases, acronyms, numbers, filenames, inline code). "
                "rouge1_recall and rouge2_recall are clipped recall over salient "
                "content tokens with English stopwords removed. compression_ratio "
                "is optimized tokens divided by original tokens. These are overlap "
                "proxies, not human quality ratings."
            ),
        }


def salient_keywords(text: str, limit: int = 40) -> list[str]:
    """High-signal terms: repeated, long, numeric, or identifier-like."""
    tokens = terms(text)
    counts = Counter(tokens)
    ranked: list[tuple[int, int, str]] = []
    for token, count in counts.items():
        has_digit = any(character.isdigit() for character in token)
        has_alpha = any(character.isalpha() for character in token)
        # Bare 1- and 2-digit pieces (date fragments such as "08") are not salient.
        if has_digit and not has_alpha and len(token) < 3:
            continue
        # Timestamp fragments such as "02t03" or "53z" from an ISO clock.
        if re.fullmatch(r"\d+[a-z]+\d*", token):
            continue
        interesting = count >= 2 or "_" in token or len(token) >= 10 or (has_digit and has_alpha)
        if interesting:
            ranked.append((count, len(token), token))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    if not ranked:
        # Short prompts may have no repeated term. Use the most frequent leftovers.
        for token, count in counts.most_common(limit):
            ranked.append((count, len(token), token))
    seen: set[str] = set()
    chosen: list[str] = []
    for _, _, token in ranked:
        if token in seen:
            continue
        seen.add(token)
        chosen.append(token)
        if len(chosen) >= limit:
            break
    return chosen


def extract_entities(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        key = value.strip().lower()
        if len(key) < 2 or key in seen:
            return
        seen.add(key)
        found.append(key)

    for match in _ENTITY_PHRASE.finditer(text):
        add(match.group(0))
    for match in _ENTITY_ACRONYM.finditer(text):
        add(match.group(0))
    for match in _ENTITY_NUMBER.finditer(text):
        add(match.group(0))
    for match in _ENTITY_FILE.finditer(text):
        add(match.group(0))
    for match in _ENTITY_CODE.finditer(text):
        add(match.group(1))
    return found


def _ngrams(tokens: list[str], size: int) -> Counter:
    if len(tokens) < size:
        return Counter()
    return Counter(tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1))


def rouge_n_recall(reference: list[str], hypothesis: list[str], size: int) -> float:
    """Clipped n-gram recall. Empty references score 1.0 (nothing was lost)."""
    ref_counts = _ngrams(reference, size)
    if not ref_counts:
        return 1.0
    hyp_counts = _ngrams(hypothesis, size)
    overlap = sum(min(count, hyp_counts[gram]) for gram, count in ref_counts.items())
    return overlap / sum(ref_counts.values())


def _present(item: str, output_terms: set[str], output_text_lower: str) -> bool:
    if item in output_terms:
        return True
    return item in output_text_lower


def measure(original: str, optimized: str, *, original_tokens: int, output_tokens: int) -> Quality:
    keywords = salient_keywords(original)
    entities = extract_entities(original)
    output_terms = set(terms(optimized))
    output_lower = optimized.lower()
    if keywords:
        keyword_hits = sum(1 for item in keywords if _present(item, output_terms, output_lower))
        keyword_coverage = keyword_hits / len(keywords)
        missing = [item for item in keywords if not _present(item, output_terms, output_lower)][:8]
    else:
        keyword_coverage = 1.0
        missing = []
    if entities:
        entity_hits = sum(1 for item in entities if _present(item, output_terms, output_lower))
        entity_coverage = entity_hits / len(entities)
    else:
        entity_coverage = 1.0
    ref_terms = terms(original)
    hyp_terms = terms(optimized)
    if original_tokens == 0:
        ratio = 1.0
    else:
        ratio = output_tokens / original_tokens
    return Quality(
        keyword_coverage=keyword_coverage,
        entity_coverage=entity_coverage,
        rouge1_recall=rouge_n_recall(ref_terms, hyp_terms, 1),
        rouge2_recall=rouge_n_recall(ref_terms, hyp_terms, 2),
        compression_ratio=ratio,
        missing_keywords=missing,
    )
