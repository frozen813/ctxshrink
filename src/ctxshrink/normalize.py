"""Whitespace normalization and obvious boilerplate removal.

Closed Markdown fences stay intact, including internal spacing. A fence is
only recognized when the opening ``` line is closed by a later ``` line.
Unclosed fences are treated as prose.
"""

from __future__ import annotations

import re

from ctxshrink.lexical import normalize_key

_FENCE_RE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
_INLINE_SPACE_RE = re.compile(r"[ \t]{2,}")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_CHROME_RE = re.compile(
    r"^(?:thinking|processing|working)\.{0,3}$"
    r"|^(?:thought for \d+(?:\.\d+)? ?(?:s|sec|secs|seconds))$",
    re.IGNORECASE,
)

# Full-line matches only. A line that continues into concrete content does not match.
_FILLER_LINES = tuple(
    re.compile(r"^(?:" + pattern + r")$", re.IGNORECASE)
    for pattern in (
        r"(?:sure|certainly|of course|absolutely)[.!]?",
        r"(?:sure|certainly|of course|absolutely)[,.]?\s+(?:thing|i can help(?: you)?(?: with that)?"
        r"|i['’]d be happy to help(?: you)?(?: with that)?|let me help(?: you)?(?: with that)?)[.!]?",
        r"(?:sure|certainly|of course|absolutely)[,.]?\s+i['’]ll "
        r"(?:help you with that|look into (?:that|this)|check (?:that|this))[.!]?",
        r"happy to help[.!]?",
        r"i['’]d be happy to help(?: you)?(?: with that)?[.!]?",
        r"i['’]ll (?:help you with that|look into (?:that|this)|check (?:that|this))[.!]?",
        r"let me (?:look into (?:that|this)|check (?:that|this)|think(?: about (?:that|this))?|think step by step)[.!]?",
        r"as an ai(?: language model)?(?:,|\s)+i (?:cannot|can't|can not|don't|do not|am unable|must decline)\b.*",
        r"note: this (?:response|message) (?:is|was) (?:automatically )?generated\b.*",
    )
)
_CONCRETE_RE = re.compile(r"\d|`|_|/|\\")


def split_by_fences(text: str) -> list[tuple[str, str]]:
    """Split text into prose and code segments that concatenate back to ``text``."""
    parts: list[tuple[str, str]] = []
    position = 0
    for match in _FENCE_RE.finditer(text):
        if match.start() > position:
            parts.append(("prose", text[position : match.start()]))
        parts.append(("code", match.group(0)))
        position = match.end()
    if position < len(text) or not parts:
        parts.append(("prose", text[position:]))
    return parts


def _collapse_prose_line(line: str) -> str:
    stripped = line.rstrip()
    indent_match = re.match(r"[ \t]*", stripped)
    indent = indent_match.group(0) if indent_match else ""
    body = _INLINE_SPACE_RE.sub(" ", stripped[len(indent) :])
    return indent + body


def _collapse_blank_runs(text: str) -> str:
    lines = text.split("\n")
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if line.strip() == "":
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)
    return "\n".join(collapsed).strip("\n")


def _render(kinds: list[str], pieces: list[str]) -> str:
    if not pieces:
        return ""
    if len(pieces) == 1:
        return pieces[0]
    glued: list[str] = []
    for piece in pieces:
        if piece == "":
            continue
        if glued and not glued[-1].endswith("\n") and not piece.startswith("\n"):
            glued.append("\n")
        glued.append(piece)
    return "".join(glued).strip("\n")


def normalize_whitespace(text: str) -> tuple[str, int]:
    """Normalize newlines and repeated whitespace in prose.

    Returns ``(text, characters_removed)``. Fenced code, including runs of
    spaces inside it, is unchanged aside from ``\\r\\n`` becoming ``\\n``
    before the split (those newlines are outside the fence body only if they
    were line endings of the whole file; the fence body keeps its newlines).
    """
    original_length = len(text)
    normalized_newlines = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = split_by_fences(normalized_newlines)
    kinds: list[str] = []
    pieces: list[str] = []
    for kind, segment in parts:
        kinds.append(kind)
        if kind == "code":
            pieces.append(segment)
            continue
        lines = [_collapse_prose_line(line) for line in segment.split("\n")]
        pieces.append(_collapse_blank_runs("\n".join(lines)))
    rendered = _render(kinds, pieces)
    return rendered, max(0, original_length - len(rendered))


def _is_separator_line(line: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= 3 and len(set(stripped)) == 1 and stripped[0] in "=-*_~"


def _is_filler_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _is_separator_line(stripped) or _CHROME_RE.match(stripped):
        return True
    if any(pattern.match(stripped) for pattern in _FILLER_LINES):
        if _CONCRETE_RE.search(stripped):
            return False
        return True
    return False


def _clean_prose(text: str) -> tuple[str, int]:
    removed = 0
    without_comments, comment_count = _COMMENT_RE.subn("", text)
    removed += comment_count
    lines = without_comments.split("\n")
    drop: set[int] = set()
    seen_long: set[str] = set()
    for index, line in enumerate(lines):
        key = normalize_key(line)
        if _is_filler_line(line):
            drop.add(index)
            continue
        if len(key) >= 40:
            if key in seen_long:
                drop.add(index)
            else:
                seen_long.add(key)
    removed += len(drop)
    kept = [line for index, line in enumerate(lines) if index not in drop]
    return _collapse_blank_runs("\n".join(kept)), removed


def remove_boilerplate(text: str) -> tuple[str, int]:
    """Remove filler lines, UI chrome, HTML comments, and repeated long lines.

    A repeated long line is a later exact copy of a line whose collapsed form
    is at least 40 characters. Fenced code is not edited. The integer counts
    comments plus dropped lines.
    """
    normalized_newlines = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = split_by_fences(normalized_newlines)
    kinds: list[str] = []
    pieces: list[str] = []
    removed = 0
    for kind, segment in parts:
        kinds.append(kind)
        if kind == "code":
            pieces.append(segment)
            continue
        cleaned, count = _clean_prose(segment)
        removed += count
        pieces.append(cleaned)
    return _render(kinds, pieces), removed
