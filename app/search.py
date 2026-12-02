"""Live web search for the Pad 7 NPU chat UI.

Standard library only. Uses DuckDuckGo HTML as the primary general web engine,
Bing as a second general engine, then DDG instant answers / Wikipedia as
fallbacks. Results are relevance-ranked and, for "latest" questions, biased
toward recent/official sources. No news-only feeds: ordinary web results are
what surface GitHub, physics and NCERT pages.
"""
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request

UA = ("Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/120 Mobile Safari/537.36")

STOP = set("a an the and or of to in for on with is are was were be been being "
           "this that these those it its as at by from how what why when where "
           "which who do does did can could should would have has had latest "
           "recent new now today current please tell me about find show search "
           "give write make explain help".split())

# Query intent -> domains that should be ranked higher.
SITE_HINTS = [
    (r"github|gitlab|repo|code|source|sdk|llama|ggml",
     ["github.com", "raw.githubusercontent.com", "gist.github.com"]),
    (r"ncert|cbse|class \d|textbook|syllabus",
     ["ncert.nic.in", "ncertbooks.org", "learncbse.net"]),
    (r"physic|quantum|relativity|thermodynam",
     ["physics.stackexchange.com", "en.wikipedia.org", "hyperphysics.phy-astr.gsu.edu", "ncert.nic.in"]),
    (r"android|qualcomm|hexagon|snapdragon|npu",
     ["developer.android.com", "source.android.com", "qualcomm.com",
      "android-developers.googleblog.com", "github.com"]),
    (r"python|javascript|java|kotlin|c\+\+|programming|api|docs",
     ["docs.python.org", "developer.mozilla.org", "stackoverflow.com", "github.com"]),
    (r"arxiv|paper|research|model|llm|ai|machine learning",
     ["arxiv.org", "huggingface.co", "github.com", "paperswithcode.com"]),
    (r"news|update|release|version|2026|2025",
     ["reuters.com", "bbc.com", "theverge.com", "arstechnica.com", "github.com"]),
]

AUTHORITY = ("github.com", "wikipedia.org", "stackoverflow.com", "stackexchange.com",
             "ncert.nic.in", "developer.android.com", "source.android.com",
             "docs.python.org", "developer.mozilla.org", "arxiv.org",
             "huggingface.co", "reuters.com", "bbc.com", "ncertbooks.org")

# Adaptive research budget. "As many searches as needed" is bounded by the
# device's 8K context and ~1.8 GB RAM, not by an arbitrary six-result cap.
# Raise these env vars if you have a bigger context / more free RAM.
TARGET_RESULTS = int(os.environ.get("SEARCH_TARGET_RESULTS", "12"))
MAX_QUERIES = int(os.environ.get("SEARCH_MAX_QUERIES", "6"))
MAX_RESULTS = int(os.environ.get("SEARCH_MAX_RESULTS", "16"))
MAX_PAGES = int(os.environ.get("SEARCH_MAX_PAGES", "6"))
EXCERPT_CHARS = int(os.environ.get("SEARCH_EXCERPT_CHARS", "900"))
CONTEXT_CHARS = int(os.environ.get("SEARCH_CONTEXT_CHARS", "9000"))


def _progress(cb, stage, detail, **extra):
    if cb:
        try:
            cb(stage, detail, **extra)
        except Exception:
            pass


def _get(url, timeout=18, headers=None):
    h = {"User-Agent": UA, "Accept": "text/html,application/json,*/*;q=0.8",
         "Accept-Language": "en-US,en;q=0.9"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")


def clean(s):
    s = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def domain(url):
    try:
        return urllib.parse.urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""


def _ddg(query, n, cb):
    _progress(cb, "engine", "DuckDuckGo")
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
    t = _get(url)
    pairs = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', t, re.S)
    snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', t, re.S)
    out = []
    for i, (href, title) in enumerate(pairs[:max(n * 2, 12)]):
        href = html.unescape(href)
        u = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [href])[0]
        rec = {"title": clean(title), "url": u, "snippet": clean(snips[i])[:320] if i < len(snips) else ""}
        if rec["title"].startswith("DuckDuckGo"):
            continue
        out.append(rec)
    _progress(cb, "engine_done", "DuckDuckGo", count=len(out))
    return out


def _bing(query, n, cb):
    _progress(cb, "engine", "Bing")
    url = "https://www.bing.com/search?q=" + urllib.parse.quote_plus(query) + "&count=10"
    t = _get(url)
    out = []
    for blk in re.findall(r'<li class="b_algo"[\s\S]*?</li>', t)[:max(n * 2, 12)]:
        m = re.search(r'<h2[^>]*>(.*?)</h2>', blk, re.S)
        if not m:
            continue
        links = re.findall(r'<a[^>]+href="(https?://[^"]+)"', blk[:m.start()])
        if not links:
            continue
        sn = (re.search(r'<p[^>]*class="b_lineclamp[^"]*"[^>]*>(.*?)</p>', blk, re.S)
              or re.search(r'<p[^>]*>(.*?)</p>', blk, re.S))
        out.append({"title": clean(m.group(1)), "url": html.unescape(links[-1]),
                    "snippet": clean(sn.group(1))[:320] if sn else ""})
    _progress(cb, "engine_done", "Bing", count=len(out))
    return out


def _ddg_ia(query, n, cb):
    _progress(cb, "engine", "DuckDuckGo instant answers")
    url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote_plus(query) + \
          "&format=json&no_html=1&skip_disambig=1"
    d = json.loads(_get(url, timeout=15))
    out = []
    if d.get("AbstractText"):
        out.append({"title": d.get("Heading") or query, "url": d.get("AbstractURL", ""),
                    "snippet": d["AbstractText"][:400]})
    for t in d.get("RelatedTopics", []):
        if len(out) >= n:
            break
        if isinstance(t, dict) and t.get("Text"):
            out.append({"title": t["Text"].split(" - ")[0][:90],
                        "url": t.get("FirstURL", ""), "snippet": t["Text"][:400]})
    _progress(cb, "engine_done", "DuckDuckGo instant answers", count=len(out))
    return out


def _wikipedia(query, n, cb):
    _progress(cb, "engine", "Wikipedia")
    url = ("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
           "&srlimit=%d&srsearch=" % n) + urllib.parse.quote_plus(query)
    d = json.loads(_get(url, timeout=15))
    out = []
    for hit in d.get("query", {}).get("search", []):
        title = hit.get("title", "")
        out.append({"title": title,
                    "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                    "snippet": clean(hit.get("snippet", ""))[:400]})
    _progress(cb, "engine_done", "Wikipedia", count=len(out))
    return out


def _terms(query):
    return {w for w in re.findall(r"[a-z0-9+#.]+", query.lower()) if len(w) > 1 and w not in STOP}


def _hints(query):
    out = []
    for pattern, domains in SITE_HINTS:
        if re.search(pattern, query, re.I):
            out.extend(domains)
    return set(out)


def _derive_queries(query, hints):
    """Ordered follow-up queries that complement the original question.

    Deterministic expansion (no second model call, no extra NPU load): the
    original query, authority-domain variants, a keyword-only query, and an
    intent-specific refinement. The caller stops as soon as enough distinct,
    relevant sources have been found.
    """
    queries = [query]
    year = str(time.gmtime().tm_year)
    recent = bool(re.search(r"\b(latest|recent|new|today|now|current|update|news|20\d\d)\b",
                            query, re.I))
    if recent and not re.search(r"20\d\d", query):
        queries.append(query + " " + year)
    for h in sorted(hints)[:2]:
        queries.append("site:%s %s" % (h, query))
    terms = sorted(_terms(query), key=lambda w: (-len(w), w))[:6]
    if len(terms) >= 2:
        queries.append(" ".join(terms))
    if re.search(r"\b(code|implement|python|javascript|java|api|error|bug|docs|sdk)\b",
                 query, re.I):
        queries.append(query + " documentation examples")
    elif recent:
        queries.append(query + " official announcement release notes")
    elif re.search(r"\b(why|how|explain|what|compare|vs)\b", query, re.I):
        queries.append(query + " in depth explanation")

    out, seen = [], set()
    for q in queries:
        q = q.strip()
        key = re.sub(r"\s+", " ", q.lower())
        if key and key not in seen:
            seen.add(key)
            out.append(q)
    return out


def _score(rec, terms, hints, index):
    text = (rec.get("title", "") + " " + rec.get("snippet", "") + " " + rec.get("url", "")).lower()
    hits = sum(1 for t in terms if t in text)
    overlap = hits / max(1, len(terms))
    d = domain(rec.get("url", ""))
    s = overlap * 6 + max(0, 1.2 - index * 0.12)
    if any(d == h or d.endswith("." + h) for h in hints):
        s += 4
    if any(d == a or d.endswith("." + a) for a in AUTHORITY):
        s += 1.5
    if re.search(r"\b(202[4-9]|latest|new|update|release)\b", text, re.I):
        s += 0.8
    return round(s, 3)


def _dedupe(results):
    seen, out = set(), []
    for r in results:
        u = (r.get("url") or "").split("#")[0].rstrip("/")
        key = u or r.get("title", "").lower()[:80]
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _fetch_page(url, max_chars=1500):
    try:
        ctype = ""
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=12) as r:
            ctype = r.headers.get("Content-Type", "")
            raw = r.read(400000).decode("utf-8", "ignore")
        if "json" in ctype:
            return clean(raw)[:max_chars]
        body = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>"
                      r"|<nav[\s\S]*?</nav>|<footer[\s\S]*?</footer>", " ", raw)
        body = re.sub(r"<(br|p|div|li|h[1-6])[^>]*>", "\n", body, flags=re.I)
        return clean(body)[:max_chars]
    except Exception:
        return ""


def _search_once(query, n, cb):
    """Collect and score results for one query from DDG + Bing, no page fetches."""
    terms = _terms(query)
    hints = _hints(query)
    recent = bool(re.search(r"\b(latest|recent|new|today|now|current|update|news|20\d\d)\b",
                            query, re.I))
    year = str(time.gmtime().tm_year)
    search_q = query if re.search(r"20\d\d", query) or not recent else (query + " " + year)

    collected = []
    for fn in (lambda: _ddg(search_q, n, cb), lambda: _bing(search_q, n, cb)):
        try:
            got = fn()
        except Exception as e:
            _progress(cb, "engine_error", str(e)[:120])
            continue
        got = [r for r in got if r.get("title") and r.get("url")]
        collected.extend(got)
        ranked = sorted(_dedupe(collected), key=lambda r: _score(r, terms, hints, 0), reverse=True)
        good = [r for r in ranked if _score(r, terms, hints, 0) >= 2.0]
        if len(good) >= n:
            break

    if not collected:
        for fn in (lambda: _ddg_ia(query, n, cb), lambda: _wikipedia(query, n, cb)):
            try:
                got = fn()
                if got:
                    collected.extend(got)
                    break
            except Exception as e:
                _progress(cb, "engine_error", str(e)[:120])

    results = _dedupe(collected)
    for i, r in enumerate(results):
        r["domain"] = domain(r.get("url", ""))
        r["score"] = _score(r, terms, hints, i)
    return sorted(results, key=lambda r: r["score"], reverse=True)


def ddg_search(query, n=None, progress=None):
    """Return as many distinct, relevant live results as the budget allows.

    Runs the original query plus deterministic follow-ups (authority-site,
    keyword-only and intent variants), stopping early once TARGET_RESULTS good
    sources are found or MAX_QUERIES is reached. Only the best MAX_PAGES pages
    are fetched for excerpts, bounded by CONTEXT_CHARS so the injected system
    message cannot crowd out the chat on an 8K context.
    """
    query = (query or "").strip()
    if not query:
        return []
    cb = progress
    target = TARGET_RESULTS if n is None else max(1, min(int(n), MAX_RESULTS))
    hints = _hints(query)
    queries = _derive_queries(query, hints)[:MAX_QUERIES]
    per_query = max(target, 8)
    _progress(cb, "start", query, queries=len(queries), target=target)

    collected, used = [], 0
    for i, q in enumerate(queries):
        unique = _dedupe(collected)
        good_now = sum(1 for r in unique if r.get("score", 0) >= 2.0 or any(
            h in domain(r.get("url", "")) for h in hints))
        if good_now >= target:
            break
        used = i + 1
        _progress(cb, "query", q, index=used, total=len(queries), have=good_now)
        try:
            collected.extend(_search_once(q, per_query, cb))
        except Exception as e:
            _progress(cb, "engine_error", str(e)[:120])
            continue

    results = _dedupe(collected)
    terms = _terms(query)
    for i, r in enumerate(results):
        r["domain"] = domain(r.get("url", ""))
        r["score"] = _score(r, terms, hints, i)
    results.sort(key=lambda r: r["score"], reverse=True)
    filtered = [r for r in results if r["score"] >= 1.7 or any(
        h in r["domain"] for h in hints)]
    results = (filtered or results)[:target]

    budget = CONTEXT_CHARS
    for r in results[:MAX_PAGES]:
        if budget <= 0:
            break
        if not r.get("url", "").startswith("http"):
            continue
        _progress(cb, "reading", r["domain"], url=r["url"])
        limit = min(EXCERPT_CHARS, budget)
        r["content"] = _fetch_page(r["url"], limit)
        if not r["content"]:
            time.sleep(0.6)
            r["content"] = _fetch_page(r["url"], limit)
        budget -= len(r.get("content", ""))

    _progress(cb, "done", "%d results from %d queries" % (len(results), used),
              count=len(results), queries=used)
    return results
