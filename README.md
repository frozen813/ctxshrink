# ctxshrink

ctxshrink is a command-line tool and Python library that shrinks LLM prompts and chat or agent logs. It counts tokens, removes duplicate and boilerplate text, and can fit what remains into a token budget. Each run prints a before/after report with an estimated input cost and offline overlap metrics.

The default path runs offline. It does not call a model. Token counting loads a bundled encoding file and does not download one at runtime.

Repository: https://github.com/frozen813/ctxshrink

## Install

Python 3.10 or newer.

```bash
pip install -e ".[dev]"
ctxshrink --help
```

`pip install -e .` is enough if you only want the `ctxshrink` command. Installing the `tiktoken` package from PyPI uses the network. After that, counting tokens does not.

## Examples

The repository includes three fixtures:

- `examples/long_prompt.txt` — a long operator prompt with a repeated policy, filler lines, an HTML comment, and a code fence
- `examples/agent_log.json` — a multi-turn agent transcript (`{"messages": [...]}`) with tool calls and long tool output
- `examples/chat.jsonl` — a short support chat, one message per line

```bash
ctxshrink examples/long_prompt.txt --budget 400 \
  -o /tmp/ctxshrink-prompt.txt \
  --md-report /tmp/ctxshrink-prompt.md \
  --json-report /tmp/ctxshrink-prompt.json

ctxshrink examples/agent_log.json --budget 700 --model gpt-4o-mini \
  -o /tmp/ctxshrink-agent.json \
  --md-report /tmp/ctxshrink-agent.md \
  --json-report /tmp/ctxshrink-agent.json

ctxshrink examples/chat.jsonl --budget 250 -o /tmp/ctxshrink-chat.json
```

On `examples/long_prompt.txt` with `--budget 400`, the tool prints:

```
ctxshrink report
tokenizer: tiktoken:cl100k_base
price preset: gpt-4o-mini
input price: $0.1500 per 1M tokens; output price: $0.6000 per 1M tokens (reference only; savings use the input price)
snapshot: 2026-12-04
Cost figures are estimates only. They multiply token counts by a static USD-per-million snapshot (2026-12-04, OpenAI API pricing page, standard tier, read 2026-12-04). Providers change prices, cached-input discounts are not applied, and the token count is cl100k_base (or the regex fallback), not a provider invoice. Savings use the input price only. The output price is shown for reference.

metric           original  optimized
--------------  ---------  ---------
tokens              1,250        399
characters          5,454      1,681
messages                -          -
est. input USD  $0.000188  $0.000060

tokens saved: 851
estimated savings USD: $0.000128
compression ratio (out/in tokens): 0.319
budget: 400
budget met: yes

quality (overlap of salient surface forms, not a human rating)
keyword coverage: 1.000
entity coverage: 0.364
ROUGE-1 recall (salient): 0.303
ROUGE-2 recall (salient): 0.279

actions
whitespace characters removed: 9
boilerplate segments removed: 11
exact duplicates removed: 1
near duplicates removed: 1
extractive units seen: 90
extractive units kept: 27
turns compacted: 0
turns dropped: 0
hard truncated: no
```

Keyword coverage is 1.000 here: the terms treated as salient, including `E_PORTAL_441` and `deploy/portal.toml`, are still in the shrunk prompt. Entity coverage is 0.364 because many dated changelog rows were removed. ROUGE recall counts shared salient word sequences, so dropped sentences lower it. The same command writes the optimized prompt, a Markdown report, and a JSON report.

The agent-log command takes that fixture from 4,580 tokens (14 messages) to 642 tokens (12 messages). It keeps the opening question and the latest instructions, and compacts three older tool and observation turns. One exact duplicate traceback and one near-duplicate traceback are removed.

## Input and output

| Input | How it is recognized |
| --- | --- |
| Prompt text | `--format text`, or a `.txt` / `.md` file, or anything that is not JSON |
| JSON list of `{role, content}` | `.json` array |
| OpenAI-style object | `.json` object with a `messages` array |
| One message object | `.json` object with `role` |
| JSONL | `.jsonl`, or lines that are message objects |
| stdin | `ctxshrink -`, or no path when stdin is not a terminal |

`content` may be a string or a list of parts. Parts with a `text` field are joined. Any other part is kept as a compact JSON snippet.

`-o` writes the optimized prompt as text. Conversations are written back in the same family as the input: a JSON array, `{"messages": [...]}`, or JSONL.

Useful flags:

- `--budget N` — rendered transcript must fit in N tokens. Omit it to only normalize, strip boilerplate, and drop duplicates.
- `--keep-recent N` — trailing messages left verbatim while older turns are compacted (default 4).
- `--model NAME` — price preset (default `gpt-4o-mini`). `--list-presets` prints them.
- `--price-in` / `--price-out` — USD per 1,000,000 tokens. Both are required when `NAME` is not a preset.
- `--dedupe-threshold` (default 0.82), `--dedupe-keep first|last`, `--no-dedupe`
- `--no-boilerplate`, `--no-normalize`
- `--json` — stdout is a JSON object with the report and the optimized content
- `--quiet` — skip the human report. With `-o`, stdout is empty.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Success. `--help`, `--version`, and `--list-presets` also exit 0. |
| 1 | The input could not be read or parsed, or a report or output file could not be written. |
| 2 | Invalid flags: budget below 1, threshold outside 0–1, unknown preset without both price overrides. Running with no arguments on a terminal prints help and exits 2. |

## Library

```python
from ctxshrink import ShrinkConfig, shrink

text = open("examples/long_prompt.txt", encoding="utf-8").read()
result = shrink(text, ShrinkConfig(budget=400))
print(result.report.output_tokens, result.report.quality.keyword_coverage)
open("/tmp/ctxshrink-prompt.txt", "w", encoding="utf-8").write(result.output_payload)
```

A list of `{role, content}` dicts is a conversation. `load_path` and `shrink_loaded` accept the fixture files directly. `count_tokens` counts one string with the active offline counter.

## How the shrink works

Stages run in this order. With no budget, the tool stops after duplicates.

### 1. Whitespace

Newlines become `\n`. In prose, trailing whitespace is removed, repeated spaces collapse to one, and runs of blank lines collapse to one. A closed fenced code block (a line of three backticks through the matching closing line) keeps its internal spaces. An unclosed fence is treated as prose.

### 2. Boilerplate

Whole lines are removed when they are only filler or chrome, including:

- "Sure, I'll look into that.", "Happy to help!", "Let me think step by step."
- "Thinking...", "Thought for 3s"
- a line made of one repeated character such as `----`
- "As an AI language model, I cannot ..."
- "Note: this response was automatically generated ..."
- HTML comments
- a second copy of a line whose collapsed text is at least 40 characters

A filler line that also contains a digit, path, underscore, or backtick is kept ("Sure, the port is 8741." stays). Fenced code is not edited. A conversation turn whose text is empty afterward is dropped. Tool-call arguments on a verbatim turn are kept.

### 3. Exact and near-duplicates

Paragraphs, whole code fences, and messages are compared.

- Exact match: case-folded text with whitespace collapsed.
- Near-duplicate: Jaccard similarity of word shingles of size 3. The default threshold is 0.82 (`--dedupe-threshold`).
- Messages are compared only with the same role.
- Fewer than three words: exact match only, so "yes" and "yeah" both stay.
- Paragraph exact-dedupe skips very short chunks (under 40 characters and fewer than three words). Message exact-dedupe applies at any length, including a repeated "ok".
- `--dedupe-keep last` keeps the later copy. The default keeps the first.

### 4. Token budget

If the rendered text is still over `--budget`:

- Prompts go through the extractive selector below.
- Conversations shrink the longest older turns first. A leading run of `system` messages, then the last `--keep-recent` messages except the final one, are touched only after older turns cannot give up more tokens. The final message is hard-cut only when the budget cannot hold the rest.
- Tool-role turns and log-shaped blocks (many lines, few of them ending as sentences) keep a head and a tail and insert `… [N lines omitted]`.
- Other compacted turns use the extractive summary. The prefix `[compacted] ` is added when it fits in that turn's cap.
- The rendered result is at or under the budget. If even the role label cannot fit, the output is empty.

### Extractive summary

The summary copies spans from the source. It does not paraphrase, and it does not call a model. The same input always produces the same summary.

Prose is split into sentences on `.?!`. Abbreviations (`Dr.`, `e.g.`) and decimals are protected. A closed code fence is one unit. A paragraph that is mostly non-sentences is split by line instead.

Each unit is scored with three signals:

- TF-IDF against the other units in the same text
- TextRank: 25 power iterations, damping 0.85, on Jaccard edges of at least 0.12
- a specificity weight: numbers, paths, identifiers, error words, and Markdown headings score higher; a short generic line scores lower
- a small position prior that slightly favors the start and the end

TF-IDF and TextRank are each scaled to a 0–1 peak and mixed 0.64 / 0.36. A greedy maximal-marginal-relevance pass (λ = 0.72) then picks units that fit the token cap. The redundancy term is Jaccard overlap with units already chosen. Ties break toward the earlier unit. Chosen units are emitted in their original order. A single unit that cannot fit is head/tail compacted (code or logs) or cut by tokens.

### Token counting

The counter is tiktoken's `cl100k_base` encoding, which is the GPT-3.5 / GPT-4 family byte-pair encoding. The rank table ships in `src/ctxshrink/data/cl100k_base.tiktoken` (sha256 `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7`). ctxshrink builds the encoding from that file. It does not call `tiktoken.get_encoding`, which would download the table.

If tiktoken cannot be imported, or the bundled table cannot be read, counting falls back to a regex split into whitespace, unicode words, numbers, underscores, and single symbols. The report's `tokenizer` field is `tiktoken:cl100k_base` or `fallback:regex`.

Prompt tokens are the encoding of the prompt text. Conversation tokens are the encoding of a rendered transcript: each message is `[role]` plus its text, and messages are separated by a blank line. Tool-call arguments are part of that text until the turn is compacted. Provider APIs add their own chat-template special tokens on top of this. The report is a comparison of this rendering, not a provider invoice.

### Cost estimate

`--model` selects a preset. The built-in numbers are standard (non-batch, non-cached) USD per 1,000,000 tokens, copied from the OpenAI pricing page on 2026-12-04:

| Preset | Input USD / 1M | Output USD / 1M |
| --- | ---: | ---: |
| gpt-4o-mini | 0.15 | 0.60 |
| gpt-4o | 2.50 | 10.00 |
| gpt-4.1-mini | 0.40 | 1.60 |
| gpt-4.1 | 2.00 | 8.00 |
| gpt-5-mini | 0.25 | 2.00 |
| gpt-5 | 1.25 | 10.00 |
| o3 | 2.00 | 8.00 |

`--list-presets` prints this table. `--price-in` and `--price-out` override a preset. Savings use the input price only: `tokens / 1_000_000 * input price`. The output price is shown for reference and is not applied. Cached-input discounts are not applied. Providers change prices. These figures are a snapshot for comparison, not a quote.

### Quality metrics

All four scores are computed from the original rendered text and the shrunk rendered text. They measure whether salient surface forms survived.

- **Keyword coverage.** Fraction of salient terms still present. A term is salient when it is repeated, at least 10 characters, an identifier (underscore or mixed letters and digits), or a number of at least 3 digits. English stopwords are removed. One- and two-digit fragments and timestamp pieces such as `02t03` are ignored.
- **Entity coverage.** Fraction of extracted entities still present: capitalized phrases, acronyms, numbers, filenames, and inline code.
- **ROUGE-1 and ROUGE-2 recall.** Clipped recall of salient unigrams and bigrams (stopwords removed).
- **Compression ratio.** Optimized tokens divided by original tokens.

The JSON and Markdown reports include the same fields. Up to eight missing keywords are listed when any salient term was dropped.

## Limitations

- The summarizer copies original spans. Wording that never appears in the source cannot appear in the output.
- Near-duplicate detection compares word shingles. A paraphrase with different words is kept. Two templates that share most of their words can be collapsed.
- `cl100k_base` matches one common OpenAI encoding. Other vendors bill with other tokenizers. The regex fallback is coarser still, and the report says when it is in use.
- Overlap metrics do not judge whether the shrunk prompt would make a model answer correctly.
- Image, audio, and other non-text content parts are stored as JSON text.
- Price presets are the 2026-12-04 snapshot above. They are not updated automatically.
- Only a closed fenced code block is treated as code. An unclosed fence is prose and may be rewritten by whitespace normalization.

## Development

```bash
pip install -e ".[dev]"
pytest
```

GitHub Actions (`.github/workflows/tests.yml`) installs the package and runs `pytest` on Python 3.10, 3.11, and 3.12 for pushes and pull requests to `main`.

## License

MIT. See [LICENSE](LICENSE).

The bundled rank table is the public `cl100k_base` file used by [tiktoken](https://github.com/openai/tiktoken) (MIT). Details are in `src/ctxshrink/data/README.txt`.
