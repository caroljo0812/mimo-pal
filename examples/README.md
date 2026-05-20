# Examples

Real prompts you can run after `pip install -e .` and exporting `MIMO_API_KEY`.

## Morning brief

```bash
mimo-pal brief --coins bitcoin,ethereum,solana
```

```bash
# english output, lots of feeds
MIMO_LOCALE=en MIMO_RSS="https://hnrss.org/frontpage,https://www.theverge.com/rss/index.xml,https://feeds.arstechnica.com/arstechnica/index" \
  mimo-pal brief --coins bitcoin,ethereum
```

## Agentic Q&A (ReAct loop)

```bash
# crypto comparison — model picks crypto_price tool twice
mimo-pal ask "Bitcoin vs ethereum hari ini, siapa lebih pump?" --show-trace

# weather + decision
mimo-pal ask "Cuaca Bandung besok, perlu bawa jaket gak?"

# news synthesis
mimo-pal ask "Summarize the top 3 stories on HN right now" \
  --tools rss_top,fetch_url --locale en --show-trace

# math + reasoning
mimo-pal ask "If I invest 5M IDR/month at 8% APR, how much in 5 years?"
```

## Journal

```bash
mimo-pal journal "Stuck di CDP automation 3 jam, akhirnya solved pakai React native setter" \
  --mood frustrated --tags work,code

# pipe a longer entry from stdin
cat <<EOF | mimo-pal journal --stdin --mood proud --tags milestone
Big day. Shipped tx-trace and grinded 6/6 Overlayer tasks (1750 pts).
The skill patches I made this morning probably save 30min/day going forward.
EOF
```

## Restrict tools (faster, cheaper)

```bash
# only allow web tools — no crypto/weather/calc
mimo-pal ask "What did Apple announce at WWDC last week?" \
  --tools web_search,fetch_url --max-iters 4 --locale en

# math-only sandbox
mimo-pal ask "What is sqrt(2) + log(100)?" --tools calc
```

## Inspect config

```bash
mimo-pal version
mimo-pal tools
```
