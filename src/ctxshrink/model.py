"""Message objects shared by the loader and the shrink pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


def render_tool_calls(tool_calls: Any) -> str:
    """Flatten tool-call payloads into text so they are counted and summarized."""
    if not tool_calls:
        return ""
    if not isinstance(tool_calls, list):
        return json.dumps(tool_calls, ensure_ascii=False, sort_keys=True)
    lines: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            lines.append(str(call))
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = function.get("name") or call.get("name") or "tool"
        arguments = function.get("arguments", call.get("arguments", ""))
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
        lines.append(f"[tool_call {name}] {arguments}")
    return "\n".join(lines)


@dataclass
class Message:
    role: str
    content: str
    original: dict[str, Any] = field(default_factory=dict)
    compacted: bool = False
    hard_truncated: bool = False
    units_seen: int = 0
    units_kept: int = 0

    def with_content(
        self,
        content: str,
        *,
        compacted: bool = False,
        hard_truncated: bool = False,
        units_seen: int = 0,
        units_kept: int = 0,
    ) -> "Message":
        return Message(
            role=self.role,
            content=content,
            original=self.original,
            compacted=compacted,
            hard_truncated=hard_truncated,
            units_seen=units_seen,
            units_kept=units_kept,
        )

    def counted_content(self) -> str:
        """Text that token counts and summaries see for this message.

        Verbatim messages still include tool-call arguments. Compacted messages
        already folded that text into ``content`` and must not count it twice.
        """
        if self.compacted:
            return self.content
        extra = render_tool_calls(self.original.get("tool_calls"))
        if not extra:
            return self.content
        if self.content.strip():
            return self.content.rstrip() + "\n" + extra
        return extra

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        for key in ("name", "tool_call_id"):
            if key in self.original and self.original[key] is not None:
                payload[key] = self.original[key]
        if not self.compacted and "tool_calls" in self.original:
            payload["tool_calls"] = self.original["tool_calls"]
        return payload


def render_messages(messages: list[Message]) -> str:
    """Canonical transcript used for token counts and quality metrics."""
    if not messages:
        return ""
    return "\n\n".join(f"[{message.role}]\n{message.counted_content()}" for message in messages)
