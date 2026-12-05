import json
from pathlib import Path

from ctxshrink import ShrinkConfig, count_tokens, shrink
from ctxshrink.loaders import load_path
from ctxshrink.pipeline import shrink_loaded
from ctxshrink.pricing import input_cost_usd

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def test_plain_budget_never_exceeds_and_is_deterministic():
    text = (EXAMPLES / "long_prompt.txt").read_text(encoding="utf-8")
    config = ShrinkConfig(budget=400, model="gpt-4o")
    first = shrink(text, config)
    second = shrink(text, config)
    assert first.optimized_document == second.optimized_document
    assert first.report.input_tokens > 400
    assert first.report.output_tokens <= 400
    assert first.report.budget_met
    assert first.report.tokenizer == "tiktoken:cl100k_base"
    assert first.report.cost.input_per_million == 2.5
    assert first.report.cost.original_input_usd == input_cost_usd(first.report.input_tokens, 2.5)
    assert 0.0 <= first.report.quality.keyword_coverage <= 1.0
    assert 0.0 <= first.report.quality.rouge2_recall <= 1.0
    assert "E_PORTAL_441" in first.optimized_document
    assert "deploy/portal.toml" in first.optimized_document


def test_long_prompt_without_budget_drops_duplicates_and_boilerplate():
    text = (EXAMPLES / "long_prompt.txt").read_text(encoding="utf-8")
    result = shrink(text, ShrinkConfig())
    assert result.report.output_tokens <= result.report.input_tokens
    assert result.report.actions.exact_duplicates_removed >= 1
    assert result.report.actions.near_duplicates_removed >= 1
    assert result.report.actions.whitespace_characters_removed > 0
    assert result.report.actions.boilerplate_segments_removed > 0
    assert "draft note" not in result.optimized_document
    assert "x  =  1" in result.optimized_document
    assert result.optimized_document.count("DUPLICATE_POLICY_BLOCK:") == 1
    assert result.report.budget is None
    assert result.report.budget_met


def test_agent_log_keeps_recent_needle_and_dedupes_retry_storm():
    loaded = load_path(EXAMPLES / "agent_log.json")
    untouched = shrink_loaded(loaded, ShrinkConfig())
    assert untouched.report.actions.exact_duplicates_removed >= 1
    assert untouched.optimized_document.count("RETRY_STORM_SAME_TRACE") == 1
    assert "PINNED_NEEDLE_9f3a" in untouched.optimized_document

    tail_source = loaded.messages[-4:]
    from ctxshrink.model import render_messages

    tail_tokens = count_tokens(render_messages(tail_source))
    budget = tail_tokens + 180
    shrunk = shrink_loaded(loaded, ShrinkConfig(budget=budget, keep_recent=4))
    assert shrunk.report.output_tokens <= budget
    assert shrunk.report.budget_met
    assert shrunk.report.input_tokens > budget
    assert "PINNED_NEEDLE_9f3a" in shrunk.optimized_document
    assert "Find the cause in the notes and config." in shrunk.optimized_document
    assert shrunk.report.actions.turns_compacted > 0 or shrunk.report.actions.turns_dropped > 0
    payload = json.loads(shrunk.output_payload)
    assert "messages" in payload
    assert payload["messages"][-1]["content"].endswith("PINNED_NEEDLE_9f3a.") or "PINNED_NEEDLE_9f3a" in payload["messages"][-1]["content"]
    # The final answer was inside the protected tail and the budget covers that tail.
    assert "PINNED_NEEDLE_9f3a" in payload["messages"][-1]["content"]
    assert "[compacted]" not in payload["messages"][-1]["content"]


def test_chat_jsonl_drops_repeated_user_turn_and_filler():
    loaded = load_path(EXAMPLES / "chat.jsonl")
    result = shrink_loaded(loaded, ShrinkConfig())
    assert result.style == "jsonl"
    rendered = result.optimized_document
    assert rendered.count("Export is failing with code E_NOTES_19 after the 2026-11-02 update.") == 1
    assert "Sure, I'll look into that." not in rendered
    assert "Happy to help!" not in rendered
    assert "Inbox-Archive" in rendered
    lines = [json.loads(line) for line in result.output_payload.splitlines() if line.strip()]
    assert lines[-1]["role"] == "assistant"
    assert "Inbox-Archive" in lines[-1]["content"]


def test_tiny_budget_hard_truncates_text():
    text = "The only fact is E_PORTAL_441 in deploy/portal.toml and it must stay visible to the reader."
    result = shrink(text, ShrinkConfig(budget=8))
    assert result.report.output_tokens <= 8
    assert result.report.budget_met
    assert result.report.actions.hard_truncated


def test_message_budget_of_one_token_does_not_exceed():
    messages = [
        {"role": "user", "content": "Please remember the folder Inbox-Archive and the code E_NOTES_19."},
        {"role": "assistant", "content": "Noted."},
    ]
    result = shrink(messages, ShrinkConfig(budget=1, keep_recent=0))
    assert result.report.output_tokens <= 1
    assert result.report.budget_met


def test_tool_calls_count_until_compacted_and_content_parts_load():
    loaded_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read the config."},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/pic"}},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\": \"deploy/portal.toml\"}"},
                }
            ],
        },
    ]
    result = shrink(loaded_messages, ShrinkConfig())
    assert "Read the config." in result.optimized_document
    assert "read_file" in result.optimized_document
    assert "deploy/portal.toml" in result.optimized_document
    assert result.messages[1]["tool_calls"][0]["function"]["name"] == "read_file"
    assert result.report.input_tokens == count_tokens(result.optimized_document)
