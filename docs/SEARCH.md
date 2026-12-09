# Search: enabling and tuning it

The web UI and the Claude Code CLI share one search stack (`app/search.py`).
Without any key it works through keyless sources. With a key it gains a real
Google-ranked or semantic source.

## 1. Check what is enabled

```bash
curl -s http://127.0.0.1:8080/api/health | python3 -m json.tool
```

```json
"search": {"exa": true, "gemini": false, "google_cse": false, "keys_file": true}
```

Booleans only; keys are never returned.

## 2. Get a key (any one is enough)

| Provider | Where to get it | Variables |
| --- | --- | --- |
| Exa | https://dashboard.exa.ai | `EXA_API_KEY` |
| Gemini grounding | https://aistudio.google.com/apikey | `GEMINI_API_KEY` |
| Google Custom Search | Cloud Console (enable Custom Search API) + https://programmablesearchengine.google.com | `GOOGLE_CSE_API_KEY`, `GOOGLE_CSE_ID` |

Exa is the simplest: a single key. Google Custom Search gives the canonical
Google ranking but needs two values (key and search engine ID). Gemini
grounding uses a normal AI Studio key.

## 3. Add the key

Either export it:

```bash
export EXA_API_KEY=...
```

or, better for a tablet, put it in the local file (mode 600, ignored by git):

```bash
cat > ~/npu-runtime/search.env <<'EOF'
EXA_API_KEY=...
GEMINI_API_KEY=...
EOF
chmod 600 ~/npu-runtime/search.env
```

Restart the UI (`nohup "$HOME/npu-runtime/scripts/start-ui.sh" ...`) so it
picks up the new environment.

## 4. Verify

Ask a question whose answer changes often, with search enabled:

```bash
curl -sN http://127.0.0.1:8080/api/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the latest Termux release?"}],"search":true}' \
  | grep -o '"query": "[^"]*"\|"count": [0-9]*' | head
```

The stream shows one `search` event per query with the number of results. In
the web UI the same events appear as live status text and a numbered source
list.

## 5. Tune

| Variable | Default | Meaning |
| --- | --- | --- |
| `SEARCH_TARGET_RESULTS` | `12` | stop once this many good results exist |
| `SEARCH_MAX_QUERIES` | `10` | queries per search round |
| `SEARCH_MAX_PAGES` | `4` | pages read in parallel |
| `SEARCH_EXCERPT_CHARS` | `900` | characters kept per page |
| `SEARCH_CONTEXT_CHARS` | `9000` | total excerpt budget |
| `SEARCH_DEADLINE_S` | `25` | wall-clock limit per search |

Set them before starting the UI.

## How ranking works

1. Every source runs in parallel for each query.
2. Results are merged by each engine's own order.
3. Each matched query term is weighted by inverse document frequency in the
   result set, so a rare term ("termux") counts more than a generic one
   ("release").
4. Pages are read in parallel, boilerplate is stripped, and only sentences
   matching the query are kept.

Scoring has no site allowlist. At filter time, results from query-topic hint domains (`SITE_HINTS` in `app/search.py`) bypass the score threshold — hints bias inclusion, they are not an allowlist.

## Troubleshooting

- `"exa": false` after adding a key: the UI was not restarted, or the key file
  is not at `~/npu-runtime/search.env`.
- Search returns few results: some networks block DuckDuckGo/Bing; a keyed
  provider fixes that.
- Gemini returns 429: quota exceeded for that model; the other sources are
  still used.
