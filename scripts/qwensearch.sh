#!/usr/bin/env bash
# qwensearch - Google search + full-page reader, from the command line.
#
# Usage:
#   qwensearch "query" [--num N] [--rank N] [--text]
#   qwensearch https://example.com/page [--raw] [--links] [--max-chars N]
#
# Search mode uses Google CSE when GOOGLE_CSE_API_KEY + GOOGLE_CSE_ID are set
# (in ~/npu-runtime/search.env or the environment). Without CSE keys it falls
# back to LangSearch (LANGSEARCH_API_KEY), then Google News RSS, then Bing.
# google.com's own SERP refuses non-JS clients, so curl cannot use it directly.
# --rank N filters to one ranked result in BOTH text and JSON output.
# URL mode fetches the page and prints its entire readable front page as text.
set -uo pipefail

NUM=10
MODE=json
RAW=0
LINKS=0
MAXC=12000
RANK=0
INPUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --num|-n|-N) NUM="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    --text) MODE=text; shift ;;
    --raw) RAW=1; shift ;;
    --links) LINKS=1; shift ;;
    --max-chars) MAXC="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) INPUT="$INPUT $1"; shift ;;
  esac
done
INPUT="${INPUT# }"
[ -n "$INPUT" ] || { echo "usage: qwensearch \"query\" | qwensearch https://url" >&2; exit 1; }
# Optional keys (Google CSE gives real web results; see --help).
[ -f "${HOME:-/data/data/com.termux/files/home}/npu-runtime/search.env" ] && \
  . "${HOME:-/data/data/com.termux/files/home}/npu-runtime/search.env"

UA='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'

# Optional real browser for JS-only pages / the rendered Google SERP.
# Set QWENSEARCH_BROWSER to any command prefix that accepts chromium flags,
# e.g. 'proot-distro login alpine -- chromium'. Native chromium is auto-detected.
BROWSER="${QWENSEARCH_BROWSER:-}"
if [ -z "$BROWSER" ]; then
  for c in chromium chromium-browser google-chrome chrome; do
    if command -v "$c" >/dev/null 2>&1; then BROWSER="$c"; break; fi
  done
fi
BFLAGS="--headless --no-sandbox --disable-gpu --hide-scrollbars --dump-dom --virtual-time-budget=12000"

if [[ "$INPUT" =~ ^https?:// ]]; then
  # ------------------------------------------------------------- URL reader
  TMP=$(mktemp "${TMPDIR:-/data/data/com.termux/files/usr/tmp}/qwensearch.XXXXXX")
  trap 'rm -f "$TMP"' EXIT
  if [ -n "$BROWSER" ] && [ "$RAW" != "1" ]; then
    # Real browser: renders JS pages and Google's SERP.
    $BROWSER $BFLAGS "$INPUT" > "$TMP" 2>/dev/null
    CODE=200
  else
    CODE=$(curl -sL --compressed --max-time 40 -A "$UA" \
      -H 'Accept: text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8' \
      -H 'Accept-Language: en-US,en;q=0.9' \
      -w '%{http_code}' -o "$TMP" "$INPUT")
  fi
  if [ "$CODE" = "000" ] || [ ! -s "$TMP" ]; then
    echo "qwensearch: could not fetch $INPUT" >&2; exit 3
  fi
  MODE="$MODE" RAW="$RAW" LINKS="$LINKS" MAXC="$MAXC" URL="$INPUT" CODE="$CODE" \
    python3 - "$TMP" <<'PY'
import html as H, os, re, sys
from html.parser import HTMLParser

path = sys.argv[1]
url = os.environ["URL"]; code = os.environ["CODE"]
raw = open(path, "rb").read()

# charset: BOM, meta charset, else utf-8 with replacement
enc = "utf-8"
m = re.search(rb'charset=["\']?([A-Za-z0-9_-]+)', raw[:4096], re.I)
if m:
    enc = m.group(1).decode("ascii", "replace")
try:
    text = raw.decode(enc, "replace")
except LookupError:
    text = raw.decode("utf-8", "replace")

if os.environ["RAW"] == "1":
    sys.stdout.write(text); sys.exit(0)

SKIP = {"script", "style", "noscript", "svg", "canvas", "template", "iframe", "header",
        "footer", "nav", "aside", "form", "button", "input", "select", "textarea"}
BLOCK = {"p", "div", "section", "article", "main", "li", "ul", "ol", "h1", "h2", "h3",
         "h4", "h5", "h6", "br", "tr", "table", "pre", "blockquote", "dd", "dt", "hr"}


class Node:
    __slots__ = ("tag", "attrs", "kids")
    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.kids = tag, dict(attrs), []


class P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root", [])
        self.stack = [self.root]
    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs)
        self.stack[-1].kids.append(n)
        if tag not in ("br", "hr", "img", "meta", "link", "input"):
            self.stack.append(n)
    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break
    def handle_data(self, data):
        self.stack[-1].kids.append(data)


p = P(); p.feed(text); p.close()


def find(n, tags):
    if n.tag in tags:
        return n
    for k in n.kids:
        if isinstance(k, Node):
            r = find(k, tags)
            if r:
                return r
    return None


def title_of(n):
    t = find(n, {"title"})
    if not t:
        return ""
    out = []
    get_text(t, out)
    return "".join(out).strip()


def get_text(n, out):
    if isinstance(n, str):
        out.append(n); return
    if n.tag in SKIP:
        return
    if n.tag == "a" and os.environ["LINKS"] == "1" and n.attrs.get("href"):
        href = n.attrs["href"]
        label = "".join(k for k in n.kids if isinstance(k, str)).strip()
        if label:
            out.append(f"[{label}]({href}) ")
    if n.tag == "pre":
        out.append("\n```\n" + "".join(k for k in n.kids if isinstance(k, str)) + "\n```\n")
        return
    if n.tag in BLOCK:
        out.append("\n")
    for k in n.kids:
        get_text(k, out)
    if n.tag in BLOCK:
        out.append("\n")


body = find(p.root, {"body"}) or p.root
root = find(body, {"article"}) or find(body, {"main"}) or body
out = []
get_text(root, out)
txt = "".join(out)
txt = re.sub(r"[ \t]+", " ", txt)
txt = re.sub(r"\n\s*\n\s*\n+", "\n\n", txt).strip()
maxc = int(os.environ["MAXC"])
if len(txt) > maxc:
    txt = txt[:maxc] + f"\n[... truncated at {maxc} chars; use --max-chars to lift]"
print(f"URL: {url}\nHTTP: {code}\nTITLE: {title_of(p.root)}\n")
print(txt)
PY
  exit $?
fi

# ---------------------------------------------------------------- search mode
ENC=$(python3 -c 'import sys,urllib.parse; print(urllib.parse.quote_plus(sys.argv[1]))' "$INPUT")
CSE=""
if [ -n "${GOOGLE_CSE_API_KEY:-}" ] && [ -n "${GOOGLE_CSE_ID:-}" ]; then
  # Official Google Programmable Search: real google.com web ranking.
  CSE=$(curl -sL --compressed --max-time 25 \
    "https://www.googleapis.com/customsearch/v1?key=${GOOGLE_CSE_API_KEY}&cx=${GOOGLE_CSE_ID}&q=${ENC}&num=${NUM}&hl=en")
fi
SERP=""; RSS=""; BING=""
if [ -z "$CSE" ]; then
  GURL="https://www.google.com/search?q=${ENC}&num=${NUM}&hl=en&gl=us&pws=0"
  if [ -n "$BROWSER" ]; then
    SERP=$($BROWSER $BFLAGS "$GURL" 2>/dev/null)
  fi
  [ -z "$SERP" ] && SERP=$(curl -sL --compressed --max-time 25 -A "$UA" \
    -H 'Accept-Language: en-US,en;q=0.9' "$GURL")
  RSS=$(curl -sL --compressed --max-time 25 -A "$UA" \
    "https://news.google.com/rss/search?q=${ENC}&hl=en-US&gl=US&ceid=US:en")
  BING=$(curl -sL --compressed --max-time 25 -A "$UA" \
    "https://www.bing.com/search?q=${ENC}&count=${NUM}")
fi
LS=""
if [ -n "${LANGSEARCH_API_KEY:-}" ]; then
  LSPAYLOAD=$(python3 -c 'import json,sys; print(json.dumps({"query":sys.argv[1],"count":int(sys.argv[2])}))' "$INPUT" "$NUM")
  LS=$(curl -sL --max-time 25 -X POST "https://api.langsearch.com/v1/web-search" \
    -H "Authorization: Bearer ${LANGSEARCH_API_KEY}" -H 'Content-Type: application/json' -d "$LSPAYLOAD")
fi

printf '%s' "$CSE" > "${TMPDIR:-/data/data/com.termux/files/usr/tmp}/qwencse.json"
printf '%s' "$SERP" > "${TMPDIR:-/data/data/com.termux/files/usr/tmp}/qwenserp.html"
printf '%s' "$RSS" > "${TMPDIR:-/data/data/com.termux/files/usr/tmp}/qwenrss.xml"
printf '%s' "$BING" > "${TMPDIR:-/data/data/com.termux/files/usr/tmp}/qwenbing.html"
printf '%s' "$LS" > "${TMPDIR:-/data/data/com.termux/files/usr/tmp}/qwenls.json"
MODE="$MODE" NUM="$NUM" RANK="$RANK" QUERY="$INPUT" python3 - <<'PY'
import html as H, json, os, re, sys, urllib.parse
import xml.etree.ElementTree as ET

base = os.environ.get("TMPDIR", "/data/data/com.termux/files/usr/tmp")
def slurp(name):
    try:
        return open(os.path.join(base, name), encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
serp, rss, cse = slurp("qwenserp.html"), slurp("qwenrss.xml"), slurp("qwencse.json")
bing = slurp("qwenbing.html")
ls = slurp("qwenls.json")
mode = os.environ["MODE"]; num = int(os.environ["NUM"]); query = os.environ["QUERY"]
tag = re.compile(r"<[^>]+>")
def clean(s):
    return re.sub(r"\s+", " ", H.unescape(tag.sub(" ", s))).strip()

def real_url(href):
    if href.startswith("/url?"):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        href = (q.get("q") or q.get("url") or [""])[0]
    return href if href.startswith("http") else ""

results, engine, blocked = [], "", False
if cse:
    try:
        for it in json.loads(cse).get("items", [])[:num]:
            results.append({"rank": len(results) + 1, "title": it.get("title", ""),
                            "url": it.get("link", ""), "snippet": it.get("snippet", "")})
        engine = "google-cse"
    except Exception:
        results = []
low = serp.lower()
blocked = bool(serp) and ("unusual traffic" in low or "captcha" in low or "consent.google" in low
                         or '<h3' not in low)
if not results and not blocked:
    h3 = re.compile(r"<h3[^>]*>(.*?)</h3>", re.S | re.I)
    ah = re.compile(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.S | re.I)
    ms = list(h3.finditer(serp))
    for i, m in enumerate(ms):
        am = ah.search(m.group(1))
        if not am: continue
        url = real_url(H.unescape(am.group(1))); title = clean(am.group(2)) or clean(m.group(1))
        if not url or not title: continue
        tail = serp[m.end(): ms[i+1].start() if i+1 < len(ms) else m.end()+3000]
        snip = ""
        for chunk in re.split(r"</(?:div|td|table|span)>", tail):
            c = clean(chunk)
            if len(c) > 40: snip = c[:400]; break
        results.append({"rank": len(results)+1, "title": title, "url": url, "snippet": snip})
        if len(results) >= num: break
    engine = "google" if results else engine


if not results and ls:
    try:
        for it in ((json.loads(ls).get("data") or {}).get("webPages") or {}).get("value", [])[:num]:
            results.append({"rank": len(results) + 1, "title": it.get("name", ""),
                            "url": it.get("url", ""), "snippet": (it.get("snippet") or "")[:400]})
        if results:
            engine = "langsearch"
    except Exception:
        pass

if not results:
    try:
        items = ET.fromstring(rss).findall(".//item")
    except Exception:
        items = []
    for it in items[:num]:
        t = (it.findtext("title") or "").strip()
        u = (it.findtext("link") or "").strip()
        s = clean(it.findtext("description") or "")
        if t and u:
            results.append({"rank": len(results)+1, "title": t, "url": u, "snippet": s[:400]})
    if results:
        engine = "google-news"

if not results and bing:
    for bl in re.findall(r'<li class="b_algo".*?</li>', bing, re.S)[:num]:
        am = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', bl, re.S)
        if not am:
            continue
        sn = re.search(r'<p[^>]*>(.*?)</p>', bl, re.S)
        results.append({"rank": len(results) + 1, "title": clean(am.group(2)),
                        "url": H.unescape(am.group(1)),
                        "snippet": clean(sn.group(1))[:400] if sn else ""})
    if results:
        engine = "bing"

total = len(results)
want = int(os.environ.get("RANK", "0"))
if want:
    results = [r for r in results if r["rank"] == want]
if mode == "text":
    print(f"engine: {engine or 'none'}   query: {query}" + (f"   rank: {want}" if want else ""))
    for r in results:
        print(f"[{r['rank']}] {r['title']}\n    {r['url']}\n    {r['snippet']}\n")
else:
    print(json.dumps({"query": query, "engine": engine, "total": total,
                      "google_web_blocked": blocked, "results": results}, ensure_ascii=False))
sys.exit(0 if results else 4)
PY
