# mimo-pal

[![tests](https://github.com/caroljo0812/mimo-pal/actions/workflows/tests.yml/badge.svg)](https://github.com/caroljo0812/mimo-pal/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](#)
[![ruff](https://img.shields.io/badge/lint-ruff-000.svg)](https://docs.astral.sh/ruff/)
[![MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A daily-life CLI agent powered by **Xiaomi MiMo V2.5 Pro** — the open-weight reasoning model with native tool-use, long context, and FP8 inference.

`mimo-pal` is provider-agnostic. Point `MIMO_BASE_URL` at any OpenAI-compatible endpoint (HuggingFace Inference, self-hosted vLLM, OpenRouter, Together, etc.) and set `MIMO_MODEL` to whatever id is served. The agent loop, tools, and prompts work identically.

## Why MiMo V2.5 Pro?

MiMo V2.5 Pro is Xiaomi's open-weight model tagged for `agent`, `long-context`, `code`, and `text-generation`. It serves over OpenAI Chat Completions API (via vLLM or HF TGI), exposes native tool-calling, and runs with FP8 weights for cheap self-hosting. mimo-pal is built around the strengths the model card emphasizes:

- **Tool-calling first** — the `ask` command is a ReAct loop driven by the model's `tool_calls` field.
- **Bilingual ID/EN** — system prompts and outputs switch via `MIMO_LOCALE`.
- **Long-context summarization** — fan-out tools, then one synthesis call (no chunking gymnastics).

## Install

```bash
git clone https://github.com/caroljo0812/mimo-pal.git
cd mimo-pal
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Configure

All config via env. Defaults are sensible; only `MIMO_API_KEY` is mandatory.

```bash
export MIMO_BASE_URL="https://api.openrouter.ai/v1"        # or your vLLM endpoint
export MIMO_API_KEY="sk-..."
export MIMO_MODEL="XiaomiMiMo/MiMo-V2.5-Pro"
export MIMO_LOCALE="id"                                    # id | en
export MIMO_LOCATION="Jakarta"                             # default city for weather
export MIMO_RSS="https://hnrss.org/frontpage,https://www.theverge.com/rss/index.xml"
```

Check the active config:

```bash
mimo-pal version
```

## Usage

### Morning brief

Fan out to weather, crypto, headlines — then MiMo synthesizes a 120-word brief.

```bash
mimo-pal brief --coins bitcoin,ethereum,solana
mimo-pal brief --raw                     # see the underlying data the model sees
mimo-pal brief --locale en               # English output
```

### Ask anything (with tools)

ReAct loop. The model autonomously calls `now`, `weather`, `crypto_price`, `web_search`, `fetch_url`, `rss_top`, `calc`.

```bash
mimo-pal ask "Apa kabar BTC vs ETH hari ini, siapa yang lebih pump 24 jam terakhir?"
mimo-pal ask "Cuaca Bandung besok, perlu jaket gak?" --show-trace
mimo-pal ask "Summarize the top 3 HN front-page stories" --tools rss_top,fetch_url --locale en
```

`--show-trace` prints every tool call + result (handy for debugging or for showing the agent's "work").

### Journal with reflection

Append an entry, MiMo extracts a short reflection + 1-3 action items, and saves to `~/.mimo-pal/journal.jsonl`.

```bash
mimo-pal journal "Hari ini stuck di CDP automation, akhirnya solved pakai React native setter" --mood frustrated --tags work,code
echo "Big day: shipped tx-trace and grinded all 6 Overlayer tasks" | mimo-pal journal --stdin --mood proud
```

### List tools

```bash
mimo-pal tools
```

## Tools

| Tool | What it does | Source |
|---|---|---|
| `now` | Current UTC datetime | local |
| `calc` | Math expression evaluator (sandboxed) | local |
| `web_search` | Search summary | DuckDuckGo Instant Answers |
| `fetch_url` | HTML → cleaned text (≤3500 chars) | direct fetch |
| `crypto_price` | Spot price + 24h change | CoinGecko |
| `weather` | Current + today high/low + rain | Open-Meteo |
| `rss_top` | Top N items from any RSS/Atom feed | feedparser |

All are free, keyless, and called directly from the agent loop. Add your own by appending to `mimo_pal.tools.REGISTRY`.

## Architecture

```
cli.py        ← Click commands (ask, brief, journal, tools, version)
 ├─ agent.py  ← ReAct loop: chat → tool_calls → dispatch → repeat
 ├─ brief.py  ← parallel data collection + 1 synthesis call
 ├─ journal.py← lenient JSON parsing + jsonl append
 ├─ llm.py    ← OpenAI-compatible chat client (httpx async)
 └─ tools.py  ← 7 default tools, OpenAI tool-spec emitters
```

## Tests

```bash
pytest -q          # 47 tests, all mocked, no network
ruff check .
```

## License

MIT — see `LICENSE`.
