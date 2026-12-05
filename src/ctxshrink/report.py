"""Human, Markdown, and JSON comparison reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ctxshrink.pricing import DISCLAIMER, SNAPSHOT_DATE
from ctxshrink.quality import Quality


@dataclass
class Actions:
    whitespace_characters_removed: int = 0
    boilerplate_segments_removed: int = 0
    exact_duplicates_removed: int = 0
    near_duplicates_removed: int = 0
    extractive_units_seen: int = 0
    extractive_units_kept: int = 0
    turns_compacted: int = 0
    turns_dropped: int = 0
    hard_truncated: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class CostEstimate:
    preset: str
    input_per_million: float
    output_per_million: float
    original_input_usd: float
    optimized_input_usd: float
    estimated_savings_usd: float
    snapshot_date: str = SNAPSHOT_DATE
    disclaimer: str = DISCLAIMER

    def as_dict(self) -> dict:
        return {
            "preset": self.preset,
            "currency": "USD",
            "input_usd_per_million": self.input_per_million,
            "output_usd_per_million": self.output_per_million,
            "original_input_usd": self.original_input_usd,
            "optimized_input_usd": self.optimized_input_usd,
            "estimated_savings_usd": self.estimated_savings_usd,
            "snapshot_date": self.snapshot_date,
            "savings_basis": "input price only; output price is reference and is not applied",
            "disclaimer": self.disclaimer,
        }


@dataclass
class Report:
    tokenizer: str
    tokenizer_note: str
    source: str
    kind: str
    input_tokens: int
    output_tokens: int
    input_characters: int
    output_characters: int
    input_messages: int | None
    output_messages: int | None
    budget: int | None
    budget_met: bool
    cost: CostEstimate
    quality: Quality
    actions: Actions = field(default_factory=Actions)
    version: str = ""

    @property
    def tokens_saved(self) -> int:
        return self.input_tokens - self.output_tokens

    @property
    def compression_ratio(self) -> float:
        if self.input_tokens == 0:
            return 1.0
        return self.output_tokens / self.input_tokens

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "source": self.source,
            "kind": self.kind,
            "tokenizer": self.tokenizer,
            "tokenizer_note": self.tokenizer_note,
            "count_basis": (
                "Tokens and characters are counted on a rendered transcript. "
                "Plain prompts are counted as-is. Conversations are rendered as "
                "'[role]\\ncontent' blocks separated by a blank line, including "
                "tool-call arguments until a turn is compacted. This is not a "
                "provider invoice and does not add API chat-template special tokens."
            ),
            "input": {
                "tokens": self.input_tokens,
                "characters": self.input_characters,
                "messages": self.input_messages,
            },
            "output": {
                "tokens": self.output_tokens,
                "characters": self.output_characters,
                "messages": self.output_messages,
            },
            "tokens_saved": self.tokens_saved,
            "compression_ratio": self.compression_ratio,
            "budget": self.budget,
            "budget_met": self.budget_met,
            "cost_estimate": self.cost.as_dict(),
            "quality": self.quality.as_dict(),
            "actions": self.actions.as_dict(),
        }


def _int(value: int) -> str:
    return f"{value:,}"


def _usd(value: float) -> str:
    if value == 0:
        return "$0"
    if abs(value) >= 0.01:
        return f"${value:,.4f}"
    return f"${value:,.6f}"


def _message_cell(value: int | None) -> str:
    if value is None:
        return "-"
    return _int(value)


def _align_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    def format_row(cells: list[str]) -> str:
        padded = []
        for index, cell in enumerate(cells):
            if index == 0:
                padded.append(cell.ljust(widths[index]))
            else:
                padded.append(cell.rjust(widths[index]))
        return "  ".join(padded)
    lines = [format_row(headers), format_row(["-" * width for width in widths])]
    lines.extend(format_row(row) for row in rows)
    return "\n".join(lines)


def format_table(report: Report) -> str:
    budget = "none" if report.budget is None else _int(report.budget)
    if report.budget is None:
        budget_met = "n/a (no budget set)"
    else:
        budget_met = "yes" if report.budget_met else "no"
    actions = report.actions
    quality = report.quality
    lines = [
        "ctxshrink report",
        f"tokenizer: {report.tokenizer}",
        f"price preset: {report.cost.preset}",
        (
            f"input price: ${report.cost.input_per_million:.4f} per 1M tokens; "
            f"output price: ${report.cost.output_per_million:.4f} per 1M tokens "
            "(reference only; savings use the input price)"
        ),
        f"snapshot: {report.cost.snapshot_date}",
        report.cost.disclaimer,
        "",
        _align_table(
            ["metric", "original", "optimized"],
            [
                ["tokens", _int(report.input_tokens), _int(report.output_tokens)],
                ["characters", _int(report.input_characters), _int(report.output_characters)],
                [
                    "messages",
                    _message_cell(report.input_messages),
                    _message_cell(report.output_messages),
                ],
                [
                    "est. input USD",
                    _usd(report.cost.original_input_usd),
                    _usd(report.cost.optimized_input_usd),
                ],
            ],
        ),
        "",
        f"tokens saved: {_int(report.tokens_saved)}",
        f"estimated savings USD: {_usd(report.cost.estimated_savings_usd)}",
        f"compression ratio (out/in tokens): {report.compression_ratio:.3f}",
        f"budget: {budget}",
        f"budget met: {budget_met}",
        "",
        "quality (overlap of salient surface forms, not a human rating)",
        f"keyword coverage: {quality.keyword_coverage:.3f}",
        f"entity coverage: {quality.entity_coverage:.3f}",
        f"ROUGE-1 recall (salient): {quality.rouge1_recall:.3f}",
        f"ROUGE-2 recall (salient): {quality.rouge2_recall:.3f}",
    ]
    if quality.missing_keywords:
        lines.append("missing keywords: " + ", ".join(quality.missing_keywords))
    lines.extend(
        [
            "",
            "actions",
            f"whitespace characters removed: {_int(actions.whitespace_characters_removed)}",
            f"boilerplate segments removed: {_int(actions.boilerplate_segments_removed)}",
            f"exact duplicates removed: {_int(actions.exact_duplicates_removed)}",
            f"near duplicates removed: {_int(actions.near_duplicates_removed)}",
            f"extractive units seen: {_int(actions.extractive_units_seen)}",
            f"extractive units kept: {_int(actions.extractive_units_kept)}",
            f"turns compacted: {_int(actions.turns_compacted)}",
            f"turns dropped: {_int(actions.turns_dropped)}",
            f"hard truncated: {'yes' if actions.hard_truncated else 'no'}",
            "",
        ]
    )
    return "\n".join(lines)


def _md_cell(value: str) -> str:
    return value.replace("|", "\\|")


def format_markdown(report: Report) -> str:
    budget = "none" if report.budget is None else f"{report.budget:,}"
    if report.budget is None:
        budget_met = "n/a (no budget set)"
    else:
        budget_met = "yes" if report.budget_met else "no"
    quality = report.quality
    actions = report.actions
    missing = ", ".join(quality.missing_keywords) if quality.missing_keywords else "(none)"
    rows = [
        ("tokens", f"{report.input_tokens:,}", f"{report.output_tokens:,}"),
        ("characters", f"{report.input_characters:,}", f"{report.output_characters:,}"),
        (
            "messages",
            "-" if report.input_messages is None else f"{report.input_messages:,}",
            "-" if report.output_messages is None else f"{report.output_messages:,}",
        ),
        (
            "est. input USD",
            _usd(report.cost.original_input_usd),
            _usd(report.cost.optimized_input_usd),
        ),
    ]
    table = ["| metric | original | optimized |", "| --- | ---: | ---: |"]
    for name, original, optimized in rows:
        table.append(f"| {_md_cell(name)} | {_md_cell(original)} | {_md_cell(optimized)} |")
    quality_rows = [
        ("keyword coverage", f"{quality.keyword_coverage:.3f}"),
        ("entity coverage", f"{quality.entity_coverage:.3f}"),
        ("ROUGE-1 recall (salient)", f"{quality.rouge1_recall:.3f}"),
        ("ROUGE-2 recall (salient)", f"{quality.rouge2_recall:.3f}"),
        ("compression ratio (out/in tokens)", f"{report.compression_ratio:.3f}"),
    ]
    quality_table = ["| metric | value |", "| --- | ---: |"]
    for name, value in quality_rows:
        quality_table.append(f"| {_md_cell(name)} | {_md_cell(value)} |")
    action_rows = [
        ("whitespace characters removed", f"{actions.whitespace_characters_removed:,}"),
        ("boilerplate segments removed", f"{actions.boilerplate_segments_removed:,}"),
        ("exact duplicates removed", f"{actions.exact_duplicates_removed:,}"),
        ("near duplicates removed", f"{actions.near_duplicates_removed:,}"),
        ("extractive units seen", f"{actions.extractive_units_seen:,}"),
        ("extractive units kept", f"{actions.extractive_units_kept:,}"),
        ("turns compacted", f"{actions.turns_compacted:,}"),
        ("turns dropped", f"{actions.turns_dropped:,}"),
        ("hard truncated", "yes" if actions.hard_truncated else "no"),
    ]
    action_table = ["| action | count |", "| --- | ---: |"]
    for name, value in action_rows:
        action_table.append(f"| {_md_cell(name)} | {_md_cell(value)} |")
    source = report.source or "(stdin or string)"
    parts = [
        "# ctxshrink report",
        "",
        f"- Source: `{source}`",
        f"- Tokenizer: `{report.tokenizer}`",
        f"- Price preset: `{report.cost.preset}`",
        (
            f"- Input price: ${report.cost.input_per_million:.4f} per 1M tokens; "
            f"output price: ${report.cost.output_per_million:.4f} per 1M tokens "
            "(reference only; savings use the input price)"
        ),
        f"- Snapshot: {report.cost.snapshot_date}",
        "",
        report.cost.disclaimer,
        "",
        "## Comparison",
        "",
        *table,
        "",
        f"- Tokens saved: {report.tokens_saved:,}",
        f"- Estimated savings: {_usd(report.cost.estimated_savings_usd)}",
        f"- Budget: {budget}",
        f"- Budget met: {budget_met}",
        "",
        "## Quality",
        "",
        "Overlap of salient surface forms. This is not a human rating of the shrunk prompt.",
        "",
        *quality_table,
        "",
        f"Missing keywords (up to 8): {missing}",
        "",
        "## Actions",
        "",
        *action_table,
        "",
        "## Counting",
        "",
        report.tokenizer_note,
        "",
        (
            "Token and character counts use the rendered transcript. Conversations "
            "are rendered as `[role]` plus the message text, with tool-call arguments "
            "included until that turn is compacted. The JSON written by `-o` is the "
            "message list, not the string that was counted."
        ),
        "",
    ]
    return "\n".join(parts) + "\n"
