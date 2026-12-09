"""Live web search for the Pad 7 NPU chat UI — fast, fresh, accurate.

Stdlib only (urllib with a cookie-aware opener; no third-party packages).
Runs DuckDuckGo and Bing in parallel, applies recency filters for
"latest" queries, and enforces a hard wall-clock deadline so the UI
never waits more than SEARCH_DEADLINE_S.
"""
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.cookiejar import CookieJar

def _load_env_files():
    """Optional local key files, kept out of git. Real env vars win."""
    for path in ("~/npu-runtime/search.env", "~/claude-grun/search.env"):
        try:
            with open(os.path.expanduser(path)) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        except OSError:
            pass


_load_env_files()

# Real Google search needs a key. Either the Custom Search JSON API
# (GOOGLE_CSE_API_KEY + GOOGLE_CSE_ID) or Gemini grounding (GEMINI_API_KEY).
GEMINI_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
GEMINI_SEARCH_MODEL = os.environ.get("GEMINI_SEARCH_MODEL", "gemini-3.5-flash")
EXA_KEY = os.environ.get("EXA_API_KEY") or ""
CSE_KEY = os.environ.get("GOOGLE_CSE_API_KEY") or ""
CSE_ID = os.environ.get("GOOGLE_CSE_ID") or ""

# ---- tunables (env overrides) ----
TARGET_RESULTS = int(os.environ.get("SEARCH_TARGET_RESULTS", "12"))
MAX_QUERIES    = int(os.environ.get("SEARCH_MAX_QUERIES", "10"))
MAX_RESULTS    = int(os.environ.get("SEARCH_MAX_RESULTS", "20"))
MAX_PAGES      = int(os.environ.get("SEARCH_MAX_PAGES", "4"))
EXCERPT_CHARS  = int(os.environ.get("SEARCH_EXCERPT_CHARS", "900"))
CONTEXT_CHARS  = int(os.environ.get("SEARCH_CONTEXT_CHARS", "9000"))
DEADLINE_S     = int(os.environ.get("SEARCH_DEADLINE_S", "25"))

UA = ("Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/120 Mobile Safari/537.36")

# One cookie-aware opener for all requests (e.g. Bing needs the homepage
# cookies before its search endpoint returns real results).
_OPENER = urllib.request.build_opener(
    urllib.request.HTTPCookieProcessor(CookieJar()))
_DEFAULT_HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/json,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class _Resp:
    """Minimal response object: .text, .headers, .json() (requests-shaped)."""

    def __init__(self, text, headers):
        self.text = text
        self.headers = headers

    def json(self):
        return json.loads(self.text)


def _http(method, url, headers=None, json_payload=None, timeout=(3, 8)):
    """HTTP request via urllib. `timeout` keeps the old (connect, read)
    tuple shape; urllib takes a single overall timeout, so the read bound
    is used. Raises RuntimeError on HTTP/URL errors (callers already
    handle RuntimeError / Exception around these)."""
    hdrs = dict(_DEFAULT_HEADERS)
    if headers:
        hdrs.update(headers)
    data = None
    if json_payload is not None:
        data = json.dumps(json_payload).encode()
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t = timeout[1] if isinstance(timeout, (tuple, list)) else timeout
    try:
        with _OPENER.open(req, timeout=t) as r:
            charset = r.headers.get_content_charset() or "utf-8"
            body = r.read()
            try:
                text = body.decode(charset)
            except (LookupError, UnicodeDecodeError):
                text = body.decode("utf-8", "ignore")
            return _Resp(text, r.headers)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {url} failed: HTTP {e.code} {e.reason}") from e
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(f"{method} {url} failed: {e}") from e


def _get(url, timeout=(3, 8), headers=None):
    """GET with read bound timeout[1] (default 8s). Returns response text."""
    return _http("GET", url, headers=headers, timeout=timeout).text

# ---- HTML cleaning ----
def clean(s):
    s = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()

def domain(url):
    try:
        return urllib.parse.urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""

# ---- recency detection ----
def _is_recent(query):
    return bool(re.search(r"\b(latest|recent|new|today|now|current|update|news|20\d\d)\b",
                          query, re.I))

# ---- engines (parallel-safe, session-reusing) ----
def _ddg(query, n, cb, recent=False):
    _progress(cb, "engine", "DuckDuckGo")
    df = "&df=w" if recent else ""
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query) + df
    try:
        t = _get(url)
    except Exception:
        t = ""
    pairs = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', t, re.S)
    snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', t, re.S)
    out = []
    for i, (href, title) in enumerate(pairs[:max(n * 2, 12)]):
        href = html.unescape(href)
        u = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [href])[0]
        rec = {"title": clean(title), "url": u,
               "snippet": clean(snips[i])[:320] if i < len(snips) else ""}
        if rec["title"].startswith("DuckDuckGo"):
            continue
        rec["engine_rank"] = len(out)
        out.append(rec)
    if not out:
        # DDG serves an anti-bot "anomaly" page to the html endpoint often;
        # the lite endpoint still answers with plain results.
        out = _ddg_lite(query, n)
    _progress(cb, "engine_done", "DuckDuckGo", count=len(out))
    return out


def _ddg_lite(query, n):
    try:
        t = _get("https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote_plus(query))
    except Exception:
        return []
    links = []
    for m in re.finditer(r'<a[^>]*class=["\']result-link["\'][^>]*>(.*?)</a>', t, re.S):
        tag = m.group(0)
        href = re.search(r'href="([^"]+)"', tag)
        if href:
            links.append((html.unescape(href.group(1)), m.group(1)))
    snips = re.findall(r'<td[^>]*class=["\']result-snippet["\'][^>]*>(.*?)</td>', t, re.S)
    out = []
    for i, (u, title) in enumerate(links[:max(n * 2, 12)]):
        out.append({"title": clean(title), "url": u,
                    "snippet": clean(snips[i])[:320] if i < len(snips) else ""})
    return out

DESKTOP_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")


def _bing(query, n, cb, recent=False):
    _progress(cb, "engine", "Bing")
    # Bing serves an empty page to the mobile UA; a desktop UA plus homepage
    # cookies returns real results. Results are still validated downstream.
    fresh = "&filters=ex1%3a%22ez4%22" if recent else ""
    url = "https://www.bing.com/search?q=" + urllib.parse.quote_plus(query) + "&count=10" + fresh
    try:
        _http("GET", "https://www.bing.com/", headers={"User-Agent": DESKTOP_UA}, timeout=(3, 8))
        r = _http("GET", url, headers={"User-Agent": DESKTOP_UA}, timeout=(3, 8))
        t = r.text
    except Exception:
        t = ""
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
        u = html.unescape(links[-1])
        if "/ck/a" in u:
            try:
                q = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
                v = (q.get("u") or [""])[0]
                if v.startswith("a1"):
                    import base64
                    raw = v[2:] + "=" * (-len(v[2:]) % 4)
                    u = base64.urlsafe_b64decode(raw).decode("utf-8", "replace")
            except Exception:
                u = ""
        if not u.startswith("http"):
            continue
        out.append({"title": clean(m.group(1)), "url": u,
                    "snippet": clean(sn.group(1))[:320] if sn else "",
                    "engine_rank": len(out)})
    _progress(cb, "engine_done", "Bing", count=len(out))
    return out


def _stackexchange(query, n, cb):
    """Free API, no key: the best source for programming questions."""
    _progress(cb, "engine", "StackExchange")
    url = ("https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance"
           "&q=" + urllib.parse.quote_plus(query) + "&site=stackoverflow&pagesize=%d" % max(3, n))
    out = []
    try:
        d = json.loads(_get(url, timeout=(3, 8)))
        for it in d.get("items", []):
            out.append({"title": html.unescape(it.get("title", "")),
                        "url": it.get("link", ""),
                        "snippet": ("score %s, %s answers, tags: %s" % (
                            it.get("score"), it.get("answer_count"),
                            ", ".join(it.get("tags", [])[:5])))})
    except Exception:
        pass
    _progress(cb, "engine_done", "StackExchange", count=len(out))
    return out


def _arxiv(query, n, cb):
    _progress(cb, "engine", "arXiv")
    url = ("https://export.arxiv.org/api/query?search_query=all:"
           + urllib.parse.quote_plus(query) + "&max_results=%d" % max(2, n // 2))
    out = []
    try:
        t = _get(url, timeout=(3, 10))
        for entry in re.findall(r"<entry>([\s\S]*?)</entry>", t)[:max(2, n // 2)]:
            ti = re.search(r"<title>([\s\S]*?)</title>", entry)
            su = re.search(r"<summary>([\s\S]*?)</summary>", entry)
            li = re.search(r"<id>([\s\S]*?)</id>", entry)
            if ti and li:
                out.append({"title": clean(ti.group(1)), "url": li.group(1).strip(),
                            "snippet": clean(su.group(1))[:300] if su else ""})
    except Exception:
        pass
    _progress(cb, "engine_done", "arXiv", count=len(out))
    return out


def _hn(query, n, cb):
    _progress(cb, "engine", "Hacker News")
    url = "https://hn.algolia.com/api/v1/search?query=" + urllib.parse.quote_plus(query)
    out = []
    try:
        d = json.loads(_get(url, timeout=(3, 8)))
        for h in d.get("hits", [])[:max(3, n // 2)]:
            title = h.get("title") or h.get("story_title") or ""
            u = h.get("url") or ("https://news.ycombinator.com/item?id=%s" % h.get("objectID", ""))
            if title:
                out.append({"title": title, "url": u,
                            "snippet": "Hacker News, %s points, %s comments" % (
                                h.get("points"), h.get("num_comments"))})
    except Exception:
        pass
    _progress(cb, "engine_done", "Hacker News", count=len(out))
    return out


def _wikipedia_summary(query, n, cb):
    """Wikipedia REST summary works even when the search API is rate limited."""
    _progress(cb, "engine", "Wikipedia")
    out = []
    # A question is not an article title: try the whole query, then the
    # longest keyword ("Who created GitHub?" -> "GitHub").
    terms = sorted(_terms(query), key=len, reverse=True)
    for cand in [query.strip()] + terms[:2]:
        title = cand.replace(" ", "_")[:80]
        if not title:
            continue
        try:
            d = json.loads(_get("https://en.wikipedia.org/api/rest_v1/page/summary/"
                                + urllib.parse.quote(title), timeout=(3, 8)))
            if d.get("extract") and d.get("type") != "disambiguation":
                out.append({"title": d.get("title", title), "url": d.get("content_urls", {}).get(
                    "desktop", {}).get("page", "https://en.wikipedia.org/wiki/" + title),
                    "snippet": d["extract"][:400]})
                break
        except Exception:
            continue
    _progress(cb, "engine_done", "Wikipedia", count=len(out))
    return out

def _ddg_ia(query, n, cb):
    _progress(cb, "engine", "DuckDuckGo instant answers")
    url = ("https://api.duckduckgo.com/?q=" + urllib.parse.quote_plus(query) +
           "&format=json&no_html=1&skip_disambig=1")
    d = json.loads(_get(url, timeout=(3, 6)))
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
    d = json.loads(_get(url, timeout=(3, 6)))
    out = []
    for hit in d.get("query", {}).get("search", []):
        title = hit.get("title", "")
        out.append({"title": title,
                    "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                    "snippet": clean(hit.get("snippet", ""))[:400]})
    _progress(cb, "engine_done", "Wikipedia", count=len(out))
    return out

def _google_cse(query, n, cb):
    """Google Programmable Search (the canonical Google results API)."""
    if not (CSE_KEY and CSE_ID):
        return []
    _progress(cb, "engine", "Google")
    url = ("https://www.googleapis.com/customsearch/v1?key=" + urllib.parse.quote(CSE_KEY)
           + "&cx=" + urllib.parse.quote(CSE_ID) + "&q=" + urllib.parse.quote_plus(query)
           + "&num=%d" % max(1, min(n, 10)))
    out = []
    try:
        d = json.loads(_get(url, timeout=(3, 10)))
        for i, it in enumerate(d.get("items", [])[:n]):
            out.append({"title": it.get("title", ""), "url": it.get("link", ""),
                        "snippet": it.get("snippet", ""), "engine_rank": i})
    except Exception:
        pass
    _progress(cb, "engine_done", "Google", count=len(out))
    return out


def _gemini_google(query, n, cb):
    """Google-ranked results via Gemini's Google Search grounding."""
    if not GEMINI_KEY:
        return []
    _progress(cb, "engine", "Google (grounding)")
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           + GEMINI_SEARCH_MODEL + ":generateContent?key=" + urllib.parse.quote(GEMINI_KEY))
    payload = {"contents": [{"parts": [{"text": query}]}],
               "tools": [{"google_search": {}}]}
    out = []
    try:
        r = _http("POST", url, json_payload=payload, timeout=(3, 25))
        d = r.json()
        cand = (d.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in (cand.get("content", {}).get("parts") or []))
        chunks = ((cand.get("groundingMetadata") or {}).get("groundingChunks") or [])
        for i, ch in enumerate(chunks[:n]):
            w = ch.get("web") or {}
            if not w.get("uri"):
                continue
            out.append({"title": w.get("title") or w["uri"], "url": w["uri"],
                        "snippet": text[:220] if i == 0 else "", "engine_rank": i})
    except Exception:
        pass
    _progress(cb, "engine_done", "Google (grounding)", count=len(out))
    return out


def _exa(query, n, cb):
    """Exa semantic web search API (EXA_API_KEY)."""
    if not EXA_KEY:
        return []
    _progress(cb, "engine", "Exa")
    payload = {"query": query, "numResults": max(1, min(n, 10)),
               "contents": {"text": {"maxCharacters": 600}}}
    out = []
    try:
        r = _http("POST", "https://api.exa.ai/search",
                  headers={"x-api-key": EXA_KEY},
                  json_payload=payload, timeout=(3, 15))
        d = r.json()
        for i, it in enumerate(d.get("results", [])[:n]):
            out.append({"title": it.get("title") or it.get("url", ""),
                        "url": it.get("url", ""),
                        "snippet": (it.get("text") or "")[:300],
                        "content": (it.get("text") or "")[:600],
                        "engine_rank": i})
    except Exception:
        pass
    _progress(cb, "engine_done", "Exa", count=len(out))
    return out


# ---- query analysis & ranking (unchanged logic) ----
STOP = set("a an the and or of to in for on with is are was were be been being "
           "this that these those it its as at by from how what why when where "
           "which who do does did can could should would have has had latest "
           "recent new now today current please tell me about find show search "
           "give write make explain help".split())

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

def _terms(query):
    words = (w.strip(".") for w in re.findall(r"[a-z0-9+#.]+", query.lower()))
    return {w for w in words if len(w) > 1 and w not in STOP}


# Question filler that adds nothing to a search engine query.
_QWORDS = set("a an the is are was were of to in for on with and or what which "
              "who when where why how give tell show please exactly exact about "
              "do does did".split())


def _keywords(query):
    q = re.sub(r"[^a-z0-9+# ]+", " ", (query or "").lower())
    return " ".join(w for w in q.split() if w not in _QWORDS and len(w) > 1)


def _github_release(query, n, cb):
    """Authoritative release tags/dates from GitHub for '<project> release' questions.

    Web engines are often blocked from mobile IPs; the GitHub API is not, and
    for a project's latest release it is the primary source anyway.
    """
    # Keep query order: the project name usually comes before adjectives.
    ordered = list(dict.fromkeys(re.findall(r"[a-z0-9+#]+", query.lower())))
    terms = [t for t in ordered
             if t not in _QWORDS and t not in STOP and len(t) > 1 and
             t not in ("release", "releases", "version", "latest", "date", "update", "exact")]
    if not terms:
        return []
    _progress(cb, "engine", "GitHub releases")
    out = []
    repos, seen_repos = [], set()
    for q in ([" ".join(terms), terms[0]] if len(terms) > 1 else terms):
        try:
            d = json.loads(_get("https://api.github.com/search/repositories?q="
                                + urllib.parse.quote_plus(q)
                                + "&sort=stars&order=desc&per_page=5",
                                timeout=(3, 8)))
        except Exception:
            continue
        for repo in d.get("items", []):
            full = repo.get("full_name", "")
            if full and full not in seen_repos:
                seen_repos.add(full)
                repos.append(repo)
    repos.sort(key=lambda r: r.get("stargazers_count", 0), reverse=True)
    for repo in repos[:2]:
        full = repo.get("full_name", "")
        if not full:
            continue
        try:
            rels = json.loads(_get("https://api.github.com/repos/%s/releases?per_page=3" % full,
                                   timeout=(3, 8)))
        except Exception:
            continue
        seen_stable = False
        for r in rels[:3]:
            tag = r.get("tag_name")
            if not tag:
                continue
            if r.get("prerelease"):
                kind = "prerelease"
            elif not seen_stable:
                kind = "stable, newest stable release"
                seen_stable = True
            else:
                kind = "stable, older release"
            out.append({
                "title": "%s %s" % (full, tag),
                "url": r.get("html_url") or repo.get("html_url", ""),
                "snippet": "%s release %s (%s) published %s: %s" % (
                    full, tag, kind, (r.get("published_at") or "")[:10],
                    (r.get("name") or "")[:100]),
            })
    _progress(cb, "engine_done", "GitHub releases", count=len(out))
    return out


def _hints(query):
    out = []
    for pattern, domains in SITE_HINTS:
        if re.search(pattern, query, re.I):
            out.extend(domains)
    return set(out)

def _derive_queries(query, hints):
    kw = _keywords(query) or query
    queries = []
    if kw.lower() != query.lower():
        queries.append(kw)
    queries.append(query)
    year = str(time.gmtime().tm_year)
    recent = _is_recent(query)
    if recent and not re.search(r"20\d\d", query):
        queries.append(kw + " " + year)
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
    """Rank by the search engine's own order (engine_rank), using term overlap
    only as a relevance signal. The `hints` argument is accepted for call-site
    compatibility but intentionally unused here: hint domains are applied at
    filter time in search() (a hint-domain result bypasses the score
    threshold), not in scoring."""
    text = (rec.get("title", "") + " " + rec.get("snippet", "") + " " + rec.get("url", "")).lower()
    rank = rec.get("engine_rank", index)
    base = max(0.0, 4.0 - rank * 0.4)          # the engine's own order
    # Specific terms matter more: "termux" beats a dictionary hit on "release".
    rel = sum(len(t) / 5.0 for t in terms if t in text)
    return round(base + rel, 3)

_JUNK_DOMAINS = ("bing.com", "duckduckgo.com", "google.com", "search.yahoo.com",
                 "r.search.yahoo.com")


def _junk(rec):
    """Engine-internal redirect links are not real sources."""
    u = rec.get("url", "")
    d = domain(u)
    if any(d == j or d.endswith("." + j) for j in _JUNK_DOMAINS):
        return True
    return "/ck/a?" in u or "/l/?uddg=" in u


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

def _text(r):
    return (r.get("title", "") + " " + r.get("snippet", "") + " " + r.get("url", "")).lower()


def _final_rank(results, terms):
    """Merge engines by their own order, then weight matched terms by inverse
    document frequency: a rare term ("termux") beats a generic one ("release").
    Scoring itself has no site allowlist. (Separately, filter time in
    search() lets results from query-matched hint domains — see SITE_HINTS —
    pass below the score threshold; hints bias inclusion, they are not an
    allowlist: non-hint results are kept whenever they score well enough.)"""
    order = sorted(range(len(results)), key=lambda i: (results[i].get("engine_rank", 999), i))
    for g, i in enumerate(order):
        results[i]["global_rank"] = g
    df = {t: sum(1 for r in results if t in _text(r)) for t in terms}
    for r in results:
        text = _text(r)
        rel = sum(1.0 / (1 + df[t]) for t in terms if t in text)
        r["score"] = round(max(0.0, 6.0 - r["global_rank"] * 0.5) + rel * 3, 3)
    return sorted(results, key=lambda r: r["score"], reverse=True)


# ---- page fetch (session-reusing) ----
_CHROME = re.compile(
    r"(skip to content|navigation menu|sign in|sign up|you signed (in|out)|"
    r"reload to refresh|dismiss alert|appearance settings|choose a tag|"
    r"sorry, something went wrong|uh oh!|there was an error|loading|"
    r"filter|compare|repository navigation|cookie|privacy policy|terms of service|"
    r"subscribe|newsletter|advertisement|all rights reserved)", re.I)


def _extract_relevant(text, terms, max_chars):
    """Keep the sentences that actually answer the query, not the page chrome.

    A whole page never fits a 16K context, so score sentences by query-term
    overlap and keep the best ones in reading order. This is what makes deep
    page reading context-efficient.
    """
    if not text:
        return ""
    if not terms:
        return text[:max_chars]
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    scored = []
    for i, s in enumerate(sents):
        s = s.strip()
        if len(s) < 40 or _CHROME.search(s):
            continue
        low = s.lower()
        hits = sum(1 for t in terms if t in low)
        if hits:
            scored.append((hits, i, s))
    if not scored:
        return text[:max_chars]
    keep = sorted(scored, key=lambda x: (-x[0], x[1]))[:max(6, max_chars // 220)]
    keep.sort(key=lambda x: x[1])
    out, used = [], 0
    for _, _, s in keep:
        if used + len(s) > max_chars:
            s = s[:max_chars - used]
        out.append(s)
        used += len(s) + 1
        if used >= max_chars:
            break
    return " ".join(out)


def _fetch_page(url, max_chars=1500, terms=None):
    # GitHub release pages are 90% navigation chrome; the API snippet already
    # carries the tag, date and stability, which is the accurate part.
    if domain(url).endswith("github.com") and "/releases" in url:
        return ""
    try:
        r = _http("GET", url, timeout=(3, 10))
        ctype = r.headers.get("Content-Type", "")
        raw = r.text
        if "json" in ctype:
            return clean(raw)[:max_chars]
        body = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>"
                      r"|<nav[\s\S]*?</nav>|<footer[\s\S]*?</footer>", " ", raw)
        body = re.sub(r"<(br|p|div|li|h[1-6])[^>]*>", "\n", body, flags=re.I)
        return _extract_relevant(clean(body), terms, max_chars)
    except Exception:
        return ""

def _progress(cb, stage, detail, **extra):
    if cb:
        try:
            cb(stage, detail, **extra)
        except Exception:
            pass

# ---- one query: run the engines that make sense for it, in parallel ----
def _search_once(query, n, cb, recent, deadline):
    terms = _terms(query)
    hints = _hints(query)
    collected = []

    # Every source runs for every query, like a person opening a search engine
    # plus the specialty sites they know. No per-topic source priority.
    engines = [_google_cse, _gemini_google, _exa, _ddg, _bing, _wikipedia_summary,
               _stackexchange, _arxiv, _hn]

    with ThreadPoolExecutor(max_workers=len(engines)) as ex:
        futs = {ex.submit(fn, query, n, cb, recent) if fn in (_ddg, _bing)
                else ex.submit(fn, query, n, cb): fn.__name__ for fn in engines}
        for fut in as_completed(futs, timeout=max(1, int(deadline - time.time()))):
            if time.time() > deadline:
                break
            try:
                got = fut.result()
            except Exception as e:
                _progress(cb, "engine_error", str(e)[:120])
                continue
            # Reject junk: an engine that ignores the query returns unrelated
            # pages (seen with poisoned Bing/DDG responses). Keep a result only
            # if its text overlaps the query terms.
            # The rarest (longest) query term is what the user actually means;
            # a page matching only generic words like "release" is noise.
            primary = sorted(terms, key=len, reverse=True)[:2]
            got = [r for r in got if r.get("title") and r.get("url") and not _junk(r)
                   and (not primary or any(t in (r["title"] + " " + r.get("snippet", "")
                                              + " " + r["url"]).lower() for t in primary))]
            got = got[:4]  # no single source may dominate the ranking
            collected.extend(got)
            ranked = sorted(_dedupe(collected), key=lambda r: _score(r, terms, hints, 0), reverse=True)
            good = [r for r in ranked if _score(r, terms, hints, 0) >= 2.0]
            if len(good) >= n:
                break

    if not collected:
        for fn in (lambda: _ddg_ia(query, n, cb), lambda: _wikipedia(query, n, cb)):
            if time.time() > deadline:
                break
            try:
                got = fn()
                if got:
                    collected.extend(got)
                    break
            except Exception as e:
                _progress(cb, "engine_error", str(e)[:120])

    results = _dedupe(collected)
    for r in results:
        r["domain"] = domain(r.get("url", ""))
    return _final_rank(results, terms)

# ---- public entry point ----
def ddg_search(query, n=None, progress=None):
    """Fast, fresh, accurate live search with a hard deadline."""
    query = (query or "").strip()
    if not query:
        return []
    cb = progress
    target = TARGET_RESULTS if n is None else max(1, min(int(n), MAX_RESULTS))
    hints = _hints(query)
    queries = _derive_queries(query, hints)[:MAX_QUERIES]
    per_query = max(target, 8)
    recent = _is_recent(query)
    deadline = time.time() + DEADLINE_S
    _progress(cb, "start", query, queries=len(queries), target=target, deadline=DEADLINE_S)

    collected, used = [], 0
    for i, q in enumerate(queries):
        if time.time() > deadline:
            _progress(cb, "deadline", "search deadline reached")
            break
        unique = _dedupe(collected)
        good_now = sum(1 for r in unique if r.get("score", 0) >= 2.0 or any(
            h in domain(r.get("url", "")) for h in hints))
        if good_now >= target:
            break
        used = i + 1
        _progress(cb, "query", q, index=used, total=len(queries), have=good_now)
        try:
            collected.extend(_search_once(q, per_query, cb, recent, deadline))
        except Exception as e:
            _progress(cb, "engine_error", str(e)[:120])
            continue

    if re.search(r"\b(latest|release|releases|version|tag|update)\b", query, re.I):
        try:
            collected.extend(_github_release(query, target, cb))
        except Exception as e:
            _progress(cb, "engine_error", str(e)[:120])

    results = _dedupe(collected)
    terms = _terms(query)
    for r in results:
        r["domain"] = domain(r.get("url", ""))
    results = _final_rank(results, terms)
    filtered = [r for r in results if r["score"] >= 1.7 or any(
        h in r["domain"] for h in hints)]
    results = (filtered or results)[:target]

    # Read the top-ranked pages IN PARALLEL (as many as the budget allows) so
    # the loop is bound by the NPU, not by waiting on pages one by one.
    budget = CONTEXT_CHARS
    picks = []
    for r in results:
        if len(picks) >= MAX_PAGES or budget <= 0:
            break
        if not r.get("url", "").startswith("http"):
            continue
        picks.append(r)
        budget -= min(EXCERPT_CHARS, max(0, budget))
    if picks:
        limit = min(EXCERPT_CHARS, max(1, CONTEXT_CHARS // max(1, len(picks))))
        for r in picks:
            _progress(cb, "reading", r["domain"], url=r["url"])
        with ThreadPoolExecutor(max_workers=len(picks)) as ex:
            futs = {ex.submit(_fetch_page, r["url"], limit, terms): r for r in picks}
            for fut, r in futs.items():
                try:
                    r["content"] = fut.result()
                except Exception:
                    r["content"] = ""

    _progress(cb, "done", "%d results from %d queries" % (len(results), used),
              count=len(results), queries=used)
    return results
