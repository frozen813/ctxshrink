"""Load a prompt or a conversation from text, JSON, JSONL, or stdin."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ctxshrink.errors import InputError
from ctxshrink.model import Message

_TEXT_SUFFIXES = {".txt", ".md", ".text", ".prompt"}


@dataclass
class LoadedInput:
    kind: str  # "text" or "messages"
    text: str | None
    messages: list[Message] | None
    style: str  # text, json-list, json-messages, json-single, jsonl
    label: str


def coerce_content(content: Any) -> str:
    """Turn message content into text.

    OpenAI-style content parts that carry a ``text`` field are joined. Other
    parts (images, for example) become a compact JSON snippet. They are not
    interpreted.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if "text" in part and part["text"] is not None:
                    parts.append(str(part["text"]))
                else:
                    parts.append(json.dumps(part, ensure_ascii=False, sort_keys=True))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    return str(content)


def parse_message(obj: Any, index: int) -> Message:
    if not isinstance(obj, dict):
        raise InputError(f"message {index} is not a JSON object")
    role = obj.get("role")
    if not isinstance(role, str) or not role.strip():
        raise InputError(f"message {index} is missing a string role")
    return Message(role=role.strip(), content=coerce_content(obj.get("content", "")), original=dict(obj))


def parse_messages(items: list[Any], start: int = 1) -> list[Message]:
    return [parse_message(item, start + offset) for offset, item in enumerate(items)]


def detect_format(data: str, filename: str, explicit: str) -> str:
    if explicit != "auto":
        return explicit
    name = filename.lower()
    if name.endswith(".jsonl"):
        return "jsonl"
    if name.endswith(".json"):
        return "json"
    if any(name.endswith(suffix) for suffix in _TEXT_SUFFIXES):
        return "text"
    stripped = data.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(data)
        except json.JSONDecodeError:
            pass
        else:
            return "json"
    for line in data.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return "text"
        if isinstance(obj, dict) and ("role" in obj or "messages" in obj):
            return "jsonl"
        return "text"
    return "text"


def load_json_string(data: str, label: str) -> LoadedInput:
    try:
        obj = json.loads(data)
    except json.JSONDecodeError as exc:
        raise InputError(f"invalid JSON in {label or 'input'}: {exc}") from exc
    if isinstance(obj, list):
        return LoadedInput("messages", None, parse_messages(obj), "json-list", label)
    if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
        return LoadedInput(
            "messages",
            None,
            parse_messages(obj["messages"]),
            "json-messages",
            label,
        )
    if isinstance(obj, dict) and "role" in obj:
        return LoadedInput("messages", None, parse_messages([obj]), "json-single", label)
    raise InputError(
        "JSON input must be a list of {role, content} messages, "
        "an object with a messages array, or a single message object. "
        "Pass --format text to treat the file as a raw prompt."
    )


def load_jsonl_string(data: str, label: str) -> LoadedInput:
    messages: list[Message] = []
    for lineno, line in enumerate(data.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            where = f"{label}:{lineno}" if label else f"line {lineno}"
            raise InputError(f"invalid JSONL at {where}: {exc}") from exc
        if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
            messages.extend(parse_messages(obj["messages"], start=len(messages) + 1))
        else:
            messages.append(parse_message(obj, len(messages) + 1))
    return LoadedInput("messages", None, messages, "jsonl", label)


def load_string(data: str, *, fmt: str = "auto", label: str = "") -> LoadedInput:
    kind = detect_format(data, label, fmt)
    if kind == "text":
        return LoadedInput("text", data, None, "text", label)
    if kind == "json":
        return load_json_string(data, label)
    if kind == "jsonl":
        return load_jsonl_string(data, label)
    raise InputError(f"unsupported format {kind!r}")


def load_path(path: Path | str, *, fmt: str = "auto") -> LoadedInput:
    file_path = Path(path)
    if not file_path.exists():
        raise InputError(f"file not found: {file_path}")
    if file_path.is_dir():
        raise InputError(f"path is a directory: {file_path}")
    try:
        data = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError(f"could not read {file_path} as UTF-8: {exc}") from exc
    except OSError as exc:
        raise InputError(f"could not read {file_path}: {exc}") from exc
    return load_string(data, fmt=fmt, label=str(file_path))
