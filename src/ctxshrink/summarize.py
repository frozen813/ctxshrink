"""Deterministic extractive summarizer.

Sentences and fenced code blocks are scored with a mix of TF-IDF (against the
document itself), a short TextRank iteration, and a specificity prior that
prefers numbers, paths, identifiers, and headings over generic filler. A
maximal-marginal-relevance pass then picks units that fit a token budget,
preserving their original order. There is no randomness and no model call.

Log-shaped text and tool output use head/tail line compaction instead of
sentence ranking, because those blocks often have no sentences.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ctxshrink.lexical import jaccard, terms
from ctxshrink.normalize import split_by_fences
from ctxshrink.tokens import TokenCounter

_ABBREVIATIONS = (
    "Mr",
    "Mrs",
    "Ms",
    "Dr",
    "Prof",
    "Sr",
    "Jr",
    "vs",
    "etc",
    "Fig",
    "Eq",
    "Inc",
    "Ltd",
    "St",
    "No",
)

_MMR_LAMBDA = 0.72


@dataclass
class Unit:
    kind: str
    text: str


@dataclass
class SummaryResult:
    text: str
    units_seen: int
    units_kept: int
    hard_truncated: bool


def is_log_like(text: str) -> bool:
    """True when a block is mostly non-sentence lines (traces, listings, logs)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 6:
        return False
    sentence_lines = sum(1 for line in lines if line.endswith((".", "!", "?")))
    return sentence_lines < len(lines) * 0.35


def specificity(text: str) -> float:
    """Multiplier above 1 for concrete lines, below 1 for short generic ones."""
    bonus = 1.0
    if re.search(r"\d", text):
        bonus += 0.18
    if re.search(
        r"`[^`]+`|[\w./\\-]+\.\w{1,5}\b|\b[A-Z][A-Z0-9_]{2,}\b|\b[a-z]+_[a-z0-9_]+\b",
        text,
    ):
        bonus += 0.40
    if re.search(r"\b(error|exception|failed|failure|traceback|warning|bug)\b", text, re.I):
        bonus += 0.22
    if re.match(r"^#{1,6}\s+\S", text.strip()):
        bonus += 0.30
    if len(terms(text)) <= 5 and bonus == 1.0:
        bonus -= 0.45
    return max(0.15, bonus)


def split_sentences(text: str) -> list[str]:
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = re.sub(rf"\b{re.escape(abbr)}\.", abbr + "∯", protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1∯\2", protected)
    protected = re.sub(r"\b([EeIi])\.([GgEe])\.", r"\1∯\2∯", protected)
    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences: list[str] = []
    for part in parts:
        sentence = part.replace("∯", ".").strip()
        if not sentence:
            continue
        if len(sentence.split()) > 45 and "; " in sentence:
            for clause in sentence.split("; "):
                clause = clause.strip()
                if clause:
                    sentences.append(clause)
        else:
            sentences.append(sentence)
    return sentences


def split_units(text: str) -> list[Unit]:
    units: list[Unit] = []
    for kind, segment in split_by_fences(text):
        if kind == "code":
            stripped = segment.strip()
            if stripped:
                units.append(Unit("code", stripped))
            continue
        paragraphs = re.split(r"\n\s*\n", segment)
        for paragraph in paragraphs:
            lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
            if not lines:
                continue
            sentence_lines = sum(1 for line in lines if line.endswith((".", "!", "?")))
            if len(lines) >= 4 and sentence_lines < len(lines) * 0.4:
                for line in lines:
                    units.append(Unit("prose", line))
                continue
            for sentence in split_sentences(" ".join(lines)):
                units.append(Unit("prose", sentence))
    return units


def score_units(units: list[Unit]) -> list[float]:
    count = len(units)
    if count == 0:
        return []
    documents = [terms(unit.text) for unit in units]
    document_frequency: dict[str, int] = {}
    for document in documents:
        for token in set(document):
            document_frequency[token] = document_frequency.get(token, 0) + 1
    raw: list[float] = []
    for index, document in enumerate(documents):
        if document:
            frequencies: dict[str, int] = {}
            for token in document:
                frequencies[token] = frequencies.get(token, 0) + 1
            score = 0.0
            for token, frequency in frequencies.items():
                idf = math.log((1 + count) / (1 + document_frequency[token])) + 1.0
                score += (1.0 + math.log(frequency)) * idf
            score /= math.sqrt(len(document))
        else:
            score = 0.0
        score *= specificity(units[index].text)
        if count > 1:
            position = index / (count - 1)
            score *= 1.0 + 0.10 * (1.0 - position) + 0.05 * position
        raw.append(score)

    sets = [set(document) for document in documents]
    similarity = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            overlap = jaccard(sets[i], sets[j])
            if overlap >= 0.12:
                similarity[i][j] = overlap
                similarity[j][i] = overlap
    row_sum = [sum(row) for row in similarity]
    rank = [1.0 / count] * count
    damping = 0.85
    for _ in range(25):
        updated: list[float] = []
        for i in range(count):
            accumulated = (1.0 - damping) / count
            for j in range(count):
                weight = similarity[j][i]
                if weight <= 0.0 or row_sum[j] <= 0.0:
                    continue
                accumulated += damping * rank[j] * weight / row_sum[j]
            updated.append(accumulated)
        rank = updated

    def _normalize(values: list[float]) -> list[float]:
        peak = max(values) if values else 0.0
        if peak <= 0.0:
            return [0.0] * len(values)
        return [value / peak for value in values]

    raw_n = _normalize(raw)
    rank_n = _normalize(rank)
    return [0.64 * raw_n[i] + 0.36 * rank_n[i] for i in range(count)]


def head_tail_compact(text: str, counter: TokenCounter, budget: int) -> str:
    """Keep a deterministic head and tail of ``text`` within ``budget`` tokens."""
    if budget <= 0:
        return ""
    if counter.count(text) <= budget:
        return text
    lines = text.split("\n")
    if len(lines) <= 2:
        return counter.truncate(text, budget)

    def candidate(head: int, tail: int) -> str:
        head = max(0, min(head, len(lines)))
        tail = max(0, min(tail, len(lines) - head))
        if head + tail >= len(lines):
            return "\n".join(lines)
        omitted = len(lines) - head - tail
        marker = f"… [{omitted} lines omitted]"
        middle = [marker]
        tail_lines = lines[-tail:] if tail else []
        return "\n".join(lines[:head] + middle + tail_lines)

    best = counter.truncate(text, budget)
    lo = 0
    hi = len(lines)
    while lo <= hi:
        keep = (lo + hi) // 2
        head = max(1, (keep * 2) // 3) if keep else 0
        tail = max(0, keep - head)
        trial = candidate(head, tail)
        if counter.count(trial) <= budget:
            best = trial
            lo = keep + 1
        else:
            hi = keep - 1
    if counter.count(best) > budget:
        return counter.truncate(best, budget)
    return best


def _join(units: list[Unit], indexes: list[int]) -> str:
    return "\n".join(units[index].text.strip() for index in sorted(indexes))


def _select(units: list[Unit], scores: list[float], counter: TokenCounter, max_tokens: int) -> list[int]:
    lengths = [counter.count(unit.text.strip()) for unit in units]
    term_sets = [set(terms(unit.text)) for unit in units]
    remaining = set(range(len(units)))
    selected: list[int] = []
    unfit: set[int] = set()
    used_estimate = 0
    while remaining - unfit:
        best_index = None
        best_key = None
        for index in remaining:
            if index in unfit:
                continue
            extra = lengths[index] + (1 if selected else 0)
            if used_estimate + extra > max_tokens:
                continue
            if selected:
                redundancy = max(jaccard(term_sets[index], term_sets[chosen]) for chosen in selected)
            else:
                redundancy = 0.0
            mmr = _MMR_LAMBDA * scores[index] - (1.0 - _MMR_LAMBDA) * redundancy
            key = (mmr, scores[index], -index)
            if best_key is None or key > best_key:
                best_key = key
                best_index = index
        if best_index is None:
            break
        trial = selected + [best_index]
        if counter.count(_join(units, trial)) <= max_tokens:
            selected.append(best_index)
            remaining.remove(best_index)
            used_estimate += lengths[best_index] + (1 if len(selected) > 1 else 0)
        else:
            unfit.add(best_index)

    # Fill leftover budget with the highest-scoring units the estimate skipped.
    for index in sorted(remaining, key=lambda item: (scores[item], -item), reverse=True):
        trial = selected + [index]
        if counter.count(_join(units, trial)) <= max_tokens:
            selected.append(index)
    return selected


def shrink_oversized(unit: Unit, counter: TokenCounter, budget: int) -> str:
    if budget <= 0:
        return ""
    if counter.count(unit.text) <= budget:
        return unit.text
    if unit.kind == "code" or is_log_like(unit.text):
        return head_tail_compact(unit.text, counter, budget)
    return counter.truncate(unit.text, budget)


def extractive_summary(text: str, counter: TokenCounter, max_tokens: int) -> SummaryResult:
    """Select original sentences and code blocks so the result fits ``max_tokens``.

    The result is a substring assembly of the input (plus an omission marker or
    a final token cut when a single unit cannot fit). It does not paraphrase.
    """
    if max_tokens <= 0:
        return SummaryResult("", 0, 0, True)
    if counter.count(text) <= max_tokens:
        return SummaryResult(text, 0, 0, False)
    if is_log_like(text) and "```" not in text:
        compacted = head_tail_compact(text, counter, max_tokens)
        return SummaryResult(
            compacted,
            units_seen=max(1, len(text.splitlines())),
            units_kept=max(1, len(compacted.splitlines())) if compacted else 0,
            hard_truncated=(
                counter.count(compacted) < counter.count(text) and "lines omitted]" not in compacted
            ),
        )

    units = split_units(text)
    if not units:
        truncated = counter.truncate(text, max_tokens)
        return SummaryResult(truncated, 0, 0, True)
    scores = score_units(units)
    selected = _select(units, scores, counter, max_tokens)
    hard = False
    if not selected:
        best = max(range(len(units)), key=lambda index: (scores[index], -index))
        piece = shrink_oversized(units[best], counter, max_tokens)
        return SummaryResult(piece, len(units), 1 if piece else 0, True)
    joined = _join(units, selected)
    if counter.count(joined) > max_tokens:
        joined = counter.truncate(joined, max_tokens)
        hard = True
    return SummaryResult(joined, len(units), len(selected), hard)
