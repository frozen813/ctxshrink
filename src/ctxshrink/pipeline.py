"""Shrink a prompt or a conversation and build the comparison report.

Stages, in order:

1. Whitespace normalization (prose only; fenced code is kept).
2. Boilerplate removal (filler lines, UI chrome, HTML comments, repeated long lines).
3. Exact and near-duplicate removal.
4. If a token budget is set and the text is still over it, lossy compression:
   plain prompts go through the extractive summarizer; conversations keep a
   trailing window verbatim, summarize older turns, then drop and hard-truncate
   until the rendered transcript fits.

Without a budget, step 4 does not run. Nothing in this module calls the network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ctxshrink.dedupe import dedupe_indexed, dedupe_text
from ctxshrink.errors import UsageError
from ctxshrink.loaders import LoadedInput, parse_messages
from ctxshrink.model import Message, render_messages
from ctxshrink.normalize import normalize_whitespace, remove_boilerplate
from ctxshrink.pricing import input_cost_usd, resolve_price
from ctxshrink.quality import measure
from ctxshrink.report import Actions, CostEstimate, Report
from ctxshrink.summarize import (
    SummaryResult,
    extractive_summary,
    head_tail_compact,
    is_log_like,
)
from ctxshrink.tokens import TokenCounter, get_counter
from ctxshrink.version import __version__

_COMPACT_MARKER = "[compacted] "


@dataclass
class ShrinkConfig:
    budget: int | None = None
    keep_recent: int = 4
    dedupe: bool = True
    dedupe_threshold: float = 0.82
    dedupe_keep: str = "first"
    normalize: bool = True
    boilerplate: bool = True
    model: str = "gpt-4o-mini"
    price_in: float | None = None
    price_out: float | None = None

    def validated_price(self):
        if self.budget is not None and (isinstance(self.budget, bool) or not isinstance(self.budget, int) or self.budget < 1):
            raise UsageError("budget must be a positive integer")
        if isinstance(self.keep_recent, bool) or not isinstance(self.keep_recent, int) or self.keep_recent < 0:
            raise UsageError("keep_recent must be an integer >= 0")
        if self.dedupe_keep not in {"first", "last"}:
            raise UsageError("dedupe_keep must be 'first' or 'last'")
        if isinstance(self.dedupe_threshold, bool) or not isinstance(self.dedupe_threshold, (int, float)):
            raise UsageError("dedupe_threshold must be a number between 0 and 1")
        if not 0.0 <= float(self.dedupe_threshold) <= 1.0:
            raise UsageError("dedupe_threshold must be between 0 and 1")
        return resolve_price(self.model, self.price_in, self.price_out)


@dataclass
class ShrinkResult:
    kind: str
    style: str
    source: str
    optimized_document: str
    output_payload: str
    messages: list[dict[str, Any]] | None
    report: Report

    def machine_payload(self) -> dict[str, Any]:
        if self.kind == "text":
            optimized: Any = self.output_payload
        elif self.style == "json-messages":
            optimized = {"messages": self.messages}
        else:
            optimized = self.messages
        return {
            "version": __version__,
            "report": self.report.to_dict(),
            "optimized": optimized,
        }


@dataclass
class _Slot:
    message: Message
    protected: bool
    cap: int | None = None
    alive: bool = True


def _dump_messages(messages: list[Message], style: str) -> str:
    rows = [message.to_dict() for message in messages]
    if style == "json-messages":
        return json.dumps({"messages": rows}, indent=2, ensure_ascii=False) + "\n"
    if style == "jsonl":
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return json.dumps(rows, indent=2, ensure_ascii=False) + "\n"


def _shrink_message(message: Message, cap: int, counter: TokenCounter) -> Message:
    source = message.counted_content()
    if cap <= 0:
        return message.with_content("", compacted=True, hard_truncated=True)
    if counter.count(source) <= cap:
        return message
    marker_tokens = counter.count(_COMPACT_MARKER)
    use_marker = cap > marker_tokens + 4
    body_cap = cap - marker_tokens if use_marker else cap
    body_cap = max(body_cap, 1)
    hard = False
    seen = 0
    kept = 0
    if message.role in {"tool", "function"} or is_log_like(source):
        body = head_tail_compact(source, counter, body_cap)
        seen = max(1, len(source.splitlines()))
        kept = len([line for line in body.splitlines() if line.strip()]) if body else 0
        if "lines omitted" not in body and counter.count(body) < counter.count(source):
            hard = True
    else:
        summary: SummaryResult = extractive_summary(source, counter, body_cap)
        body = summary.text
        seen = summary.units_seen
        kept = summary.units_kept
        hard = summary.hard_truncated
    if use_marker:
        marked = _COMPACT_MARKER + body
        if counter.count(marked) <= cap:
            body = marked
    if counter.count(body) > cap:
        body = counter.truncate(body, cap)
        hard = True
    return message.with_content(
        body,
        compacted=True,
        hard_truncated=hard,
        units_seen=seen,
        units_kept=kept,
    )


def _fit_single(message: Message, budget: int, counter: TokenCounter) -> Message | None:
    prefix = f"[{message.role}]\n"
    if counter.count(prefix) > budget:
        return None
    source = message.counted_content()
    if counter.count(prefix + source) <= budget:
        return message
    lo = 0
    hi = counter.count(source)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        body = counter.truncate(source, mid, ellipsis=False)
        if counter.count(prefix + body) <= budget:
            best = body
            lo = mid + 1
        else:
            hi = mid - 1
    if best and counter.count(best) < counter.count(source):
        marked = best.rstrip() + " …"
        if counter.count(prefix + marked) <= budget:
            best = marked
    return message.with_content(
        best,
        compacted=True,
        hard_truncated=True,
        units_seen=message.units_seen,
        units_kept=message.units_kept,
    )


def _fit_messages(
    messages: list[Message],
    budget: int,
    counter: TokenCounter,
    keep_recent: int,
) -> list[Message]:
    """Shrink a conversation until the rendered transcript fits ``budget``.

    Long older turns are reduced first. A leading system message and the
    trailing ``keep_recent`` messages are left verbatim until the older turns
    cannot give up any more tokens. The final message is hard-truncated only
    when nothing else can be removed.
    """
    if not messages:
        return []
    if counter.count(render_messages(messages)) <= budget:
        return list(messages)

    count = len(messages)
    lead = 0
    while lead < count and messages[lead].role == "system":
        lead += 1
    recent_start = count if keep_recent <= 0 else max(lead, count - keep_recent)
    slots = [
        _Slot(message, protected=(index < lead or index >= recent_start))
        for index, message in enumerate(messages)
    ]
    shrink_cache: dict[tuple[int, int], Message] = {}

    def content_len(index: int) -> int:
        slot = slots[index]
        if slot.cap is None:
            return counter.count(slot.message.counted_content())
        return slot.cap

    def priority(index: int) -> int:
        # Lower is sacrificed sooner: older turns, then the system prompt,
        # then the recent window except the last message, then the last message.
        if index == count - 1:
            return 3
        if index >= recent_start:
            return 2
        if index < lead:
            return 1
        return 0

    def materialize() -> list[Message]:
        produced: list[Message] = []
        for index, slot in enumerate(slots):
            if not slot.alive:
                continue
            if slot.cap is None:
                produced.append(slot.message)
                continue
            key = (index, slot.cap)
            cached = shrink_cache.get(key)
            if cached is None:
                cached = _shrink_message(slot.message, slot.cap, counter)
                shrink_cache[key] = cached
            produced.append(cached)
        return produced

    def rendered_too_big() -> bool:
        return counter.count(render_messages(materialize())) > budget

    steps = 0
    while rendered_too_big() and steps < 500:
        steps += 1
        alive = [index for index, slot in enumerate(slots) if slot.alive]
        if not alive:
            break
        if len(alive) == 1 and content_len(alive[0]) <= 16:
            break
        lowest = min(priority(index) for index in alive)
        pool = [index for index in alive if priority(index) == lowest]
        target = max(pool, key=lambda index: (content_len(index), -index))
        current = content_len(target)
        if current <= 16:
            # This priority class is already short. Drop its earliest turn.
            slots[min(pool)].alive = False
            continue
        new_cap = max(16, int(current * 0.65))
        if new_cap >= current:
            new_cap = current - 1
        slots[target].cap = new_cap

    produced = materialize()
    if counter.count(render_messages(produced)) <= budget:
        return produced
    # Drop oldest survivors, then cut the last remaining message to the budget.
    while len(produced) > 1 and counter.count(render_messages(produced)) > budget:
        produced = produced[1:]
    if not produced:
        return []
    if counter.count(render_messages(produced)) <= budget:
        return produced
    fitted = _fit_single(produced[0], budget, counter)
    if fitted is None:
        return []
    return [fitted]


def _prepare_messages(messages: list[Message], config: ShrinkConfig, actions: Actions) -> list[Message]:
    prepared = list(messages)
    if config.normalize:
        normalized: list[Message] = []
        for message in prepared:
            content, removed = normalize_whitespace(message.content)
            actions.whitespace_characters_removed += removed
            if content == message.content:
                normalized.append(message)
            else:
                normalized.append(message.with_content(content))
        prepared = normalized
    if config.boilerplate:
        cleaned: list[Message] = []
        for message in prepared:
            content, removed = remove_boilerplate(message.content)
            actions.boilerplate_segments_removed += removed
            updated = message if content == message.content else message.with_content(content)
            # Drop a turn whose visible text was only boilerplate. Keep it when
            # tool-call arguments are still attached to a verbatim message.
            if not updated.counted_content().strip() and message.counted_content().strip():
                actions.boilerplate_segments_removed += 1
                continue
            cleaned.append(updated)
        prepared = cleaned
    if config.dedupe and prepared:
        indexes, stats = dedupe_indexed(
            [message.counted_content() for message in prepared],
            [message.role for message in prepared],
            threshold=float(config.dedupe_threshold),
            keep=config.dedupe_keep,
        )
        actions.exact_duplicates_removed += stats.exact_removed
        actions.near_duplicates_removed += stats.near_removed
        prepared = [prepared[index] for index in indexes]
    return prepared


def _apply_message_actions(before: int, messages: list[Message], actions: Actions) -> None:
    actions.turns_dropped += max(0, before - len(messages))
    actions.turns_compacted += sum(1 for message in messages if message.compacted)
    actions.extractive_units_seen += sum(message.units_seen for message in messages)
    actions.extractive_units_kept += sum(message.units_kept for message in messages)
    if any(message.hard_truncated for message in messages):
        actions.hard_truncated = True


def _build_report(
    *,
    config: ShrinkConfig,
    counter: TokenCounter,
    price,
    actions: Actions,
    source: str,
    kind: str,
    original: str,
    optimized: str,
    input_messages: int | None,
    output_messages: int | None,
) -> Report:
    input_tokens = counter.count(original)
    output_tokens = counter.count(optimized)
    budget_met = config.budget is None or output_tokens <= config.budget
    original_usd = input_cost_usd(input_tokens, price.input_per_million)
    optimized_usd = input_cost_usd(output_tokens, price.input_per_million)
    return Report(
        tokenizer=counter.name,
        tokenizer_note=counter.note,
        source=source,
        kind=kind,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_characters=len(original),
        output_characters=len(optimized),
        input_messages=input_messages,
        output_messages=output_messages,
        budget=config.budget,
        budget_met=budget_met,
        cost=CostEstimate(
            preset=price.preset,
            input_per_million=price.input_per_million,
            output_per_million=price.output_per_million,
            original_input_usd=original_usd,
            optimized_input_usd=optimized_usd,
            estimated_savings_usd=original_usd - optimized_usd,
        ),
        quality=measure(
            original,
            optimized,
            original_tokens=input_tokens,
            output_tokens=output_tokens,
        ),
        actions=actions,
        version=__version__,
    )


def shrink_loaded(loaded: LoadedInput, config: ShrinkConfig | None = None) -> ShrinkResult:
    """Shrink a loaded prompt or conversation."""
    config = config or ShrinkConfig()
    price = config.validated_price()
    counter = get_counter()
    actions = Actions()

    if loaded.kind == "text":
        original = loaded.text or ""
        text = original
        if config.normalize:
            text, removed = normalize_whitespace(text)
            actions.whitespace_characters_removed += removed
        if config.boilerplate:
            text, removed = remove_boilerplate(text)
            actions.boilerplate_segments_removed += removed
        if config.dedupe:
            text, stats = dedupe_text(
                text,
                threshold=float(config.dedupe_threshold),
                keep=config.dedupe_keep,
            )
            actions.exact_duplicates_removed += stats.exact_removed
            actions.near_duplicates_removed += stats.near_removed
        if config.budget is not None and counter.count(text) > config.budget:
            summary = extractive_summary(text, counter, config.budget)
            actions.extractive_units_seen += summary.units_seen
            actions.extractive_units_kept += summary.units_kept
            if summary.hard_truncated:
                actions.hard_truncated = True
            text = summary.text
            if counter.count(text) > config.budget:
                text = counter.truncate(text, config.budget)
                actions.hard_truncated = True
        report = _build_report(
            config=config,
            counter=counter,
            price=price,
            actions=actions,
            source=loaded.label,
            kind="text",
            original=original,
            optimized=text,
            input_messages=None,
            output_messages=None,
        )
        return ShrinkResult(
            kind="text",
            style=loaded.style,
            source=loaded.label,
            optimized_document=text,
            output_payload=text,
            messages=None,
            report=report,
        )

    original_messages = list(loaded.messages or [])
    original_render = render_messages(original_messages)
    prepared = _prepare_messages(original_messages, config, actions)
    before_fit = len(prepared)
    if config.budget is not None and counter.count(render_messages(prepared)) > config.budget:
        prepared = _fit_messages(prepared, config.budget, counter, config.keep_recent)
        _apply_message_actions(before_fit, prepared, actions)
    optimized_render = render_messages(prepared)
    report = _build_report(
        config=config,
        counter=counter,
        price=price,
        actions=actions,
        source=loaded.label,
        kind="messages",
        original=original_render,
        optimized=optimized_render,
        input_messages=len(original_messages),
        output_messages=len(prepared),
    )
    return ShrinkResult(
        kind="messages",
        style=loaded.style,
        source=loaded.label,
        optimized_document=optimized_render,
        output_payload=_dump_messages(prepared, loaded.style),
        messages=[message.to_dict() for message in prepared],
        report=report,
    )


def shrink(
    source: str | Sequence[Mapping[str, Any]],
    config: ShrinkConfig | None = None,
) -> ShrinkResult:
    """Shrink a prompt string or a sequence of ``{role, content}`` messages.

    Strings are prompts, not file paths. Use :func:`ctxshrink.load_path` for files.
    """
    if isinstance(source, str):
        loaded = LoadedInput("text", source, None, "text", "")
    else:
        loaded = LoadedInput("messages", None, parse_messages(list(source)), "json-list", "")
    return shrink_loaded(loaded, config)
