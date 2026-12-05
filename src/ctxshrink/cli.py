"""Command-line interface for ctxshrink."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ctxshrink.errors import InputError, UsageError
from ctxshrink.loaders import load_path, load_string
from ctxshrink.pipeline import ShrinkConfig, shrink_loaded
from ctxshrink.pricing import list_preset_lines
from ctxshrink.report import format_markdown, format_table
from ctxshrink.version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctxshrink",
        description=(
            "Shrink an LLM prompt or conversation log and report tokens, "
            "an estimated input cost, and offline overlap metrics. "
            "The default path runs entirely offline."
        ),
        epilog=(
            "examples:\n"
            "  ctxshrink examples/long_prompt.txt --budget 400 \\\n"
            "      -o /tmp/ctxshrink-prompt.txt \\\n"
            "      --md-report /tmp/ctxshrink-prompt.md \\\n"
            "      --json-report /tmp/ctxshrink-prompt.json\n"
            "  ctxshrink examples/agent_log.json --budget 700 --model gpt-4o-mini \\\n"
            "      -o /tmp/ctxshrink-agent.json \\\n"
            "      --md-report /tmp/ctxshrink-agent.md \\\n"
            "      --json-report /tmp/ctxshrink-agent.json\n"
            "  ctxshrink examples/chat.jsonl --budget 250 -o /tmp/ctxshrink-chat.json\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="Input file, or - for stdin. Omit to read stdin when it is not a terminal.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Write the optimized prompt (text) or messages (JSON) to this path.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Maximum tokens for the rendered optimized context. Omit to only dedupe, normalize, and strip boilerplate.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="Price preset name (default: gpt-4o-mini). See --list-presets.",
    )
    parser.add_argument(
        "--price-in",
        type=float,
        default=None,
        help="Override the input price in USD per 1,000,000 tokens.",
    )
    parser.add_argument(
        "--price-out",
        type=float,
        default=None,
        help="Override the output price in USD per 1,000,000 tokens (shown for reference; savings use the input price).",
    )
    parser.add_argument(
        "--keep-recent",
        type=int,
        default=4,
        help="Trailing messages kept verbatim while a conversation is compacted (default: 4).",
    )
    parser.add_argument(
        "--dedupe-threshold",
        type=float,
        default=0.82,
        help="Jaccard threshold for near-duplicate messages or paragraphs (default: 0.82).",
    )
    parser.add_argument(
        "--dedupe-keep",
        choices=("first", "last"),
        default="first",
        help="Which copy to keep when duplicates are collapsed (default: first).",
    )
    parser.add_argument("--no-dedupe", action="store_true", help="Skip exact and near-duplicate removal.")
    parser.add_argument("--no-boilerplate", action="store_true", help="Skip filler, chrome, and repeated-line removal.")
    parser.add_argument("--no-normalize", action="store_true", help="Skip whitespace normalization.")
    parser.add_argument(
        "--format",
        choices=("auto", "text", "json", "jsonl"),
        default="auto",
        help="Input format. auto uses the suffix and, if that is ambiguous, the contents (default: auto).",
    )
    parser.add_argument("--json-report", help="Write the machine-readable report to this path.")
    parser.add_argument("--md-report", help="Write the Markdown report to this path.")
    parser.add_argument(
        "--report-dir",
        help="Write report.json and report.md into this directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON object with the report and the optimized content to stdout.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the human report. The optimized content still goes to --output or stdout.",
    )
    parser.add_argument("--list-presets", action="store_true", help="List price presets and exit.")
    parser.add_argument("--version", action="version", version=f"ctxshrink {__version__}")
    return parser


def _write(path: Path, content: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise InputError(f"could not write {path}: {exc}") from exc


def _read_stdin() -> str:
    try:
        return sys.stdin.read()
    except UnicodeDecodeError as exc:
        raise InputError(f"stdin is not valid UTF-8: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 2

    if args.list_presets:
        sys.stdout.write("\n".join(list_preset_lines()) + "\n")
        return 0

    try:
        config = ShrinkConfig(
            budget=args.budget,
            keep_recent=args.keep_recent,
            dedupe=not args.no_dedupe,
            dedupe_threshold=args.dedupe_threshold,
            dedupe_keep=args.dedupe_keep,
            normalize=not args.no_normalize,
            boilerplate=not args.no_boilerplate,
            model=args.model,
            price_in=args.price_in,
            price_out=args.price_out,
        )
        # Validate flags before reading a large stdin.
        config.validated_price()
        if args.path is None:
            if sys.stdin.isatty():
                parser.print_help(sys.stderr)
                return 2
            loaded = load_string(_read_stdin(), fmt=args.format, label="(stdin)")
        elif args.path == "-":
            loaded = load_string(_read_stdin(), fmt=args.format, label="(stdin)")
        else:
            loaded = load_path(args.path, fmt=args.format)
        result = shrink_loaded(loaded, config)
    except UsageError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    except InputError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    except OSError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    report_json = json.dumps(result.report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    report_md = format_markdown(result.report)
    try:
        if args.report_dir:
            directory = Path(args.report_dir)
            _write(directory / "report.json", report_json)
            _write(directory / "report.md", report_md)
        if args.json_report:
            _write(Path(args.json_report), report_json)
        if args.md_report:
            _write(Path(args.md_report), report_md)
        if args.output:
            _write(Path(args.output), result.output_payload)
    except InputError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    if args.json:
        sys.stdout.write(json.dumps(result.machine_payload(), indent=2, ensure_ascii=False) + "\n")
    elif not args.quiet:
        sys.stdout.write(format_table(result.report))
        if not args.output:
            sys.stdout.write("\n----- optimized -----\n")
            sys.stdout.write(result.output_payload)
            if result.output_payload and not result.output_payload.endswith("\n"):
                sys.stdout.write("\n")
    elif not args.output:
        sys.stdout.write(result.output_payload)
        if result.output_payload and not result.output_payload.endswith("\n"):
            sys.stdout.write("\n")
    return 0


def cli_entry() -> None:
    """Setuptools entry point. ``main``'s return code becomes the process status."""
    sys.exit(main())
