"""Live web search for the Pad 7 NPU chat UI.

Standard library only. Uses DuckDuckGo HTML as the primary general web engine,
Bing as a second general engine, then DDG instant answers / Wikipedia as
fallbacks. Results are relevance-ranked and, for "latest" questions, biased
toward recent/official sources. No news-only feeds: ordinary web results are
what surface GitHub, physics and NCERT pages.
"""
import html
import json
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


def ddg_search(query, n=6, progress=None):
    """Return relevance-ranked live web results for query.

    progress(stage, detail, **extra) is an optional callback used by the SSE UI.
    """
    query = (query or "").strip()
    if not query:
        return []
    cb = progress
    _progress(cb, "start", query)

    terms = _terms(query)
    hints = _hints(query)
    recent = bool(re.search(r"\b(latest|recent|new|today|now|current|update|news|20\d\d)\b", query, re.I))
    year = str(time.gmtime().tm_year)
    search_q = query if re.search(r"20\d\d", query) or not recent else (query + " " + year)

    collected = []
    engines = [lambda: _ddg(search_q, n, cb), lambda: _bing(search_q, n, cb)]
    for fn in engines:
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
    results = sorted(results, key=lambda r: r["score"], reverse=True)

    filtered = [r for r in results if r["score"] >= 1.7 or any(
        h in r["domain"] for h in hints)]
    results = (filtered or results)[:n]

    for r in results[:3]:
        if not r.get("url", "").startswith("http"):
            continue
        _progress(cb, "reading", r["domain"], url=r["url"])
        r["content"] = _fetch_page(r["url"])
        if not r["content"]:
            time.sleep(0.6)
            r["content"] = _fetch_page(r["url"], 1200)

    _progress(cb, "done", "%d results" % len(results), count=len(results))
    return results
