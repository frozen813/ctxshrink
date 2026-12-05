import json
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

from ctxshrink.cli import main
from ctxshrink.pricing import PRESETS

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _run(args: list[str], **kwargs):
    return subprocess.run(
        [sys.executable, "-m", "ctxshrink", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        **kwargs,
    )


def test_help_and_version_and_entry_point():
    proc = _run(["--help"])
    assert proc.returncode == 0
    assert "--budget" in proc.stdout
    assert "examples/long_prompt.txt" in proc.stdout
    version = _run(["--version"])
    assert version.returncode == 0
    assert "ctxshrink" in version.stdout
    scripts = entry_points(group="console_scripts")
    assert "ctxshrink" in {item.name for item in scripts}
    assert main(["--help"]) == 0
    assert main(["--list-presets"]) == 0


def test_list_presets_matches_table():
    proc = _run(["--list-presets"])
    assert proc.returncode == 0
    for name, preset in PRESETS.items():
        assert name in proc.stdout
        assert f"{preset.input_per_million:.4f}" in proc.stdout
    assert "Estimates only" in proc.stdout or "prices change" in proc.stdout


def test_exit_codes(tmp_path: Path):
    missing = _run([str(tmp_path / "missing.txt")])
    assert missing.returncode == 1
    assert "not found" in missing.stderr
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    invalid = _run([str(bad)])
    assert invalid.returncode == 1
    usage = _run(["--budget", "0", str(EXAMPLES / "long_prompt.txt")])
    assert usage.returncode == 2
    unknown = _run(["--model", "not-a-model", str(EXAMPLES / "chat.jsonl")])
    assert unknown.returncode == 2
    assert "unknown price preset" in unknown.stderr


def test_documented_examples_write_reports(tmp_path: Path):
    prompt_txt = tmp_path / "prompt.txt"
    prompt_md = tmp_path / "prompt.md"
    prompt_json = tmp_path / "prompt.json"
    prompt = _run(
        [
            str(EXAMPLES / "long_prompt.txt"),
            "--budget",
            "400",
            "-o",
            str(prompt_txt),
            "--md-report",
            str(prompt_md),
            "--json-report",
            str(prompt_json),
        ]
    )
    assert prompt.returncode == 0, prompt.stderr
    assert "ctxshrink report" in prompt.stdout
    assert "tokens" in prompt.stdout.lower() or "Tokens" in prompt.stdout
    report = json.loads(prompt_json.read_text(encoding="utf-8"))
    assert report["budget"] == 400
    assert report["budget_met"] is True
    assert report["output"]["tokens"] <= 400
    assert report["input"]["tokens"] > report["output"]["tokens"]
    assert "keyword_coverage" in report["quality"]
    assert "rouge1_recall" in report["quality"]
    assert "disclaimer" in report["cost_estimate"]
    assert "E_PORTAL_441" in prompt_txt.read_text(encoding="utf-8")
    markdown = prompt_md.read_text(encoding="utf-8")
    assert "ctxshrink report" in markdown
    assert "Estimates only" in markdown or "estimates only" in markdown.lower()

    agent_json = tmp_path / "agent.json"
    agent_report = tmp_path / "agent-report.json"
    agent = _run(
        [
            str(EXAMPLES / "agent_log.json"),
            "--budget",
            "700",
            "--model",
            "gpt-4o-mini",
            "-o",
            str(agent_json),
            "--json-report",
            str(agent_report),
            "--md-report",
            str(tmp_path / "agent.md"),
        ]
    )
    assert agent.returncode == 0, agent.stderr
    agent_body = json.loads(agent_json.read_text(encoding="utf-8"))
    assert "PINNED_NEEDLE_9f3a" in json.dumps(agent_body)
    agent_metrics = json.loads(agent_report.read_text(encoding="utf-8"))
    assert agent_metrics["budget_met"] is True
    assert agent_metrics["output"]["tokens"] <= 700
    assert agent_metrics["cost_estimate"]["preset"] == "gpt-4o-mini"
    assert agent_metrics["cost_estimate"]["input_usd_per_million"] == 0.15

    chat = _run(
        [
            str(EXAMPLES / "chat.jsonl"),
            "--budget",
            "250",
            "-o",
            str(tmp_path / "chat.json"),
            "--quiet",
        ]
    )
    assert chat.returncode == 0, chat.stderr
    assert chat.stdout == ""
    chat_body = (tmp_path / "chat.json").read_text(encoding="utf-8")
    assert "Inbox-Archive" in chat_body


def test_stdin_and_custom_price():
    proc = _run(
        ["-", "--format", "text", "--budget", "32", "--model", "local-model", "--price-in", "1", "--price-out", "2", "--json"],
        input="Please keep the code E_PORTAL_441 and the file deploy/portal.toml in the answer. " * 8,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["report"]["output"]["tokens"] <= 32
    assert payload["report"]["cost_estimate"]["preset"] == "local-model"
    assert payload["report"]["cost_estimate"]["input_usd_per_million"] == 1.0
    assert "optimized" in payload
