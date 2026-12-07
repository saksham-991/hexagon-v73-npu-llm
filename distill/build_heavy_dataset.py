#!/usr/bin/env python3
"""Build a large multi-domain SFT set for the <1B heavy post-training run.

Streams open datasets from the HuggingFace hub (nothing is fully downloaded),
normalises every row to {"messages": [...], "domain": "..."} and writes JSONL.
Each source is wrapped in try/except: one renamed dataset never kills the run.

Domains: coding, tool_calling, web_search, linux/shell, android, systems.
"""
import argparse, glob, hashlib, json, os, random, re, subprocess, sys

random.seed(1337)

SYSTEM = ("You are a precise engineering assistant. Answer with exact commands, "
          "paths, versions and numbers. Be concise: no filler, no restating the "
          "question, no generic assistant phrases.")

TOOL_SYSTEM = ("You are a coding agent with tools. Tool schema: "
               '{"qwensearch": {"query": "string: search query OR https URL", '
               '"rank": "int, optional: which ranked result to read (default 1)"}, '
               '"run_shell": {"command": "string"}, "read_file": {"path": "string"}}. '
               "Use qwensearch for ALL web search and URL reading - never a separate web-fetch "
               "tool. qwensearch returns ONE result at a time, with its rank. Search strategy: "
               "the first query is always the most pinpointed (exact error string, symbol, "
               "version, command); if it returns nothing, retry with a shorter, less technical "
               "query. Read RANK 1 first and only ask for RANK 2, RANK 3 ... while you are still "
               "unsure - stop at the first rank that answers. SEARCH BUDGET: at most 3 "
               "qwensearch calls per question unless a new call adds genuinely new evidence; if "
               "two calls in a row add nothing, answer with what you have and state what is "
               "uncertain. If you already know the answer, do not search at all. To call a tool reply exactly with "
               '{"tool_calls": [{"name": "<tool>", "arguments": {...}}]}. '
               "Otherwise answer directly, cite the rank you used as [N], and stop. "
               "NEVER invent a command or flag: if you are not sure it exists, first run "
               "`<command> -h` (or --help) with run_shell and read the real usage text.")

ANDROID_KW = ('android', 'termux', 'adb', 'gradle', 'compose', 'kotlin', 'apk', 'intent',
              'activity', 'viewmodel', 'magisk', 'selinux', 'fastboot', 'sm-', 'snapdragon')


def row(messages, domain):
    return {'messages': messages, 'domain': domain}


def clip(s, n=6000):
    return s[:n] if isinstance(s, str) else s


def add_system(msgs):
    if msgs and msgs[0]['role'] != 'system':
        msgs = [{'role': 'system', 'content': SYSTEM}] + msgs
    return msgs


def domain_of(text, default):
    low = text.lower()
    return 'android' if any(k in low for k in ANDROID_KW) else default


# ---------------------------------------------------------------- sources
def _glaive_msgs(system, chat):
    """Parse both glaive transcript styles: <|user|> markers or USER:/ASSISTANT:."""
    msgs = [{'role': 'system', 'content': system}] if system else []
    rolemap = {'user': 'user', 'assistant': 'assistant', 'system': 'system', 'tool': 'user',
               'function_call': 'assistant', 'function_response': 'user'}
    if '<|' in chat:
        parts = re.split(r'<\|([a-z_]+)\|>', chat)
        for i in range(1, len(parts), 2):
            marker = parts[i]
            text = (parts[i + 1] if i + 1 < len(parts) else '').strip()
            role = rolemap.get(marker)
            if role is None or not text:
                continue
            msgs.append({'role': role, 'content': clip(text)})
    else:
        cur, buf = None, []
        for line in chat.splitlines():
            m = re.match(r'^(USER|ASSISTANT|SYSTEM):\s*(.*)$', line)
            if m:
                if cur and buf:
                    msgs.append({'role': cur, 'content': clip('\n'.join(buf))})
                cur = {'USER': 'user', 'ASSISTANT': 'assistant', 'SYSTEM': 'system'}[m.group(1)]
                buf = [m.group(2)]
            elif cur:
                buf.append(line)
        if cur and buf:
            msgs.append({'role': cur, 'content': clip('\n'.join(buf))})
    return [m for m in msgs if m['content']]


def src_glaive(cap):
    from datasets import load_dataset
    ds = load_dataset('glaiveai/glaive-function-calling-v2', split='train', streaming=True)
    out = []
    for ex in ds:
        msgs = _glaive_msgs((ex.get('system') or '').strip(), ex.get('chat') or '')
        if len(msgs) >= 2 and msgs[-1]['role'] == 'assistant':
            out.append(row(add_system(msgs), 'tool_calling'))
        if len(out) >= cap:
            break
    return out


def src_xlam(cap):
    from datasets import load_dataset
    ds = load_dataset('Salesforce/xlam-function-calling-60k', split='train', streaming=True)
    out = []
    for ex in ds:
        q = ex.get('query') or ''
        tools = ex.get('tools') or ''
        ans = ex.get('answers') or ''
        if not q:
            continue
        try:
            calls = json.loads(ans) if isinstance(ans, str) else ans
            calls = [{'name': c.get('name'), 'arguments': json.loads(c.get('arguments', '{}'))
                      if isinstance(c.get('arguments'), str) else c.get('arguments')}
                     for c in calls]
            ans_txt = json.dumps({'tool_calls': calls}, ensure_ascii=False)
        except Exception:
            ans_txt = ans if isinstance(ans, str) else json.dumps(ans)
        msgs = [{'role': 'system', 'content': TOOL_SYSTEM + '\nAvailable tools: ' + clip(tools, 3000)},
                {'role': 'user', 'content': q},
                {'role': 'assistant', 'content': ans_txt}]
        out.append(row(msgs, 'tool_calling'))
        if len(out) >= cap:
            break
    return out


def src_code(cap, qa_pairs):
    from datasets import load_dataset
    out = []
    specs = [('ise-uiuc/Magicoder-OSS-Instruct-75K', 'problem', 'solution', 'coding'),
             ('m-a-p/CodeFeedback-Filtered-Instruction', 'query', 'answer', 'coding')]
    for name, qk, ak, dom in specs:
        try:
            ds = load_dataset(name, split='train', streaming=True)
        except Exception as e:
            print('SKIP', name, e, file=sys.stderr)
            continue
        n = 0
        for ex in ds:
            q, a = ex.get(qk), ex.get(ak)
            if not q or not a:
                continue
            msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': clip(q)},
                    {'role': 'assistant', 'content': clip(a)}]
            out.append(row(msgs, domain_of(str(q) + str(a), dom)))
            if len(qa_pairs) < 4000:
                qa_pairs.append((str(q), str(a)))
            n += 1
            if n >= cap:
                break
    return out


def src_tldr(cap, tldr_dir):
    out = []
    files = []
    for sub in ('common', 'linux', 'android'):
        files += glob.glob(os.path.join(tldr_dir, 'pages', sub, '*.md'))
    random.shuffle(files)

    def inst(cmd):
        vals = {'path': '/sdcard/Download', 'file': 'notes.txt', 'directory': '/data/local/tmp',
                'username': 'u0_a451', 'host': '192.168.1.10', 'port': '8080',
                'package': 'com.android.settings', 'device': 'emulator-5554'}
        for k, v in vals.items():
            cmd = cmd.replace('{{' + k + '}}', v)
        return re.sub(r'\{\{([^}]+)\}\}', r'<\1>', cmd)

    for fp in files:
        try:
            lines = open(fp, encoding='utf-8').read().splitlines()
        except Exception:
            continue
        title = next((l[2:].strip() for l in lines if l.startswith('# ')), '')
        desc = next((l[2:].strip() for l in lines if l.startswith('> ')), '')
        if not title:
            continue
        ex_desc, examples = None, []
        for l in lines:
            if l.startswith('- '):
                ex_desc = l[2:].strip().rstrip(':')
            elif l.startswith('`') and l.endswith('`') and ex_desc:
                examples.append((ex_desc, inst(l.strip('`'))))
        for ex_desc, cmdline in examples[:3]:
            msgs = [{'role': 'system', 'content': SYSTEM},
                    {'role': 'user', 'content': f'{ex_desc} (shell, {title})'},
                    {'role': 'assistant', 'content': f'```bash\n{cmdline}\n```\n{desc}'}]
            out.append(row(msgs, 'android' if 'android' in fp or 'adb ' in cmdline else 'linux_shell'))
        if len(out) >= cap:
            break
    return out


def _rank_block(rank, total, title, url, snippet):
    """One compact, well-spaced result - never a wall of text for a 0.6B model."""
    return (f"RANK {rank}/{total}\nTITLE: {title}\nURL: {url}\n"
            f"SNIPPET: {snippet}\nEND RANK {rank}")


def synth_qwensearch(qa_pairs, cap):
    """One-result-at-a-time trajectories: read ranks only while unsure, stop when answered."""
    out = []
    n = len(qa_pairs)
    for i, (q, a) in enumerate(qa_pairs[:cap]):
        terms = re.findall(r'[A-Za-z0-9_.#+/-]+', q)
        pinpoint = ' '.join(terms[:10]) or q[:60]
        broad = ' '.join(terms[:4]) or q[:30]
        rel = (pinpoint[:70], 'https://relevant.invalid/1', a[:400].replace('\n', ' '))
        oq, oa = qa_pairs[(i + 7) % n] if n > 1 else (q, a)
        off = (' '.join(oq.split())[:70], 'https://offtopic.invalid/1', oa[:200].replace('\n', ' '))
        total = 10
        msgs = [{'role': 'system', 'content': TOOL_SYSTEM},
                {'role': 'user', 'content': q}]
        pat = i % 10
        if pat == 9:
            # no results -> broaden the query, then read rank 1
            msgs += [
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': pinpoint}}]})},
                {'role': 'user', 'content': 'Tool result (qwensearch): {"engine":"google","total":0,"results":[]}'},
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': broad}}]})},
                {'role': 'user', 'content': 'Tool result (qwensearch): ' + _rank_block(1, total, *rel)},
                {'role': 'assistant', 'content': clip(a, 1500) + '\n\n[1]'},
            ]
        elif pat == 5:
            # URL given -> read it through qwensearch, never a web-fetch tool
            msgs += [
                {'role': 'user', 'content': f'Read this and summarise the key points: https://example.invalid/doc{i}'},
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': f'https://example.invalid/doc{i}'}}]})},
                {'role': 'user', 'content': f'Tool result (qwensearch): URL: https://example.invalid/doc{i}\nHTTP: 200\nTITLE: doc\n\n{a[:600]}'},
                {'role': 'assistant', 'content': clip(a, 1200)},
            ]
        else:
            read = 1
            msgs += [
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': pinpoint, 'rank': 1}}]})},
                {'role': 'user', 'content': 'Tool result (qwensearch): ' +
                    _rank_block(1, total, *(rel if pat < 4 else off))},
            ]
            if pat >= 4:  # unsure -> rank 2
                read = 2
                msgs += [
                    {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                        {'name': 'qwensearch', 'arguments': {'query': pinpoint, 'rank': 2}}]})},
                    {'role': 'user', 'content': 'Tool result (qwensearch): ' +
                        _rank_block(2, total, *(rel if pat < 7 else off))},
                ]
            if pat >= 7:  # still unsure -> rank 3
                read = 3
                msgs += [
                    {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                        {'name': 'qwensearch', 'arguments': {'query': pinpoint, 'rank': 3}}]})},
                    {'role': 'user', 'content': 'Tool result (qwensearch): ' + _rank_block(3, total, *rel)},
                ]
            if pat in (1, 6):
                # open the exact URL of the chosen rank before answering
                msgs += [
                    {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                        {'name': 'qwensearch', 'arguments': {'query': rel[1]}}]})},
                    {'role': 'user', 'content': f'Tool result (qwensearch): URL: {rel[1]}\nHTTP: 200\n'
                                                f'TITLE: {rel[0]}\n\n{rel[2][:600]}'},
                ]
            msgs.append({'role': 'assistant', 'content': clip(a, 1500) + f'\n\n[{read}]'})
        out.append(row(msgs, 'web_search'))
    return out


def src_messages(cap, name, domain):
    """Datasets already stored as chat messages (Tulu-3 style)."""
    from datasets import load_dataset
    ds = load_dataset(name, split='train', streaming=True)
    out = []
    for ex in ds:
        msgs = ex.get('messages') or []
        if len(msgs) >= 2 and msgs[-1].get('role') == 'assistant':
            clean = [{'role': m.get('role', 'user'), 'content': clip(m.get('content', ''))} for m in msgs]
            out.append(row(add_system(clean), domain))
        if len(out) >= cap:
            break
    return out


def synth_brevity(qa_pairs, cap):
    """EOS discipline: answer exactly as long as asked, then stop."""
    styles = [
        ('Answer in one short sentence.', lambda a: a.strip().split('\n')[0][:200]),
        ('Reply with only the command, no explanation.',
         lambda a: next((l.strip('` ') for l in a.splitlines()
                         if l.strip().startswith(('sudo ', 'adb ', 'pkg ', 'git ', 'curl ',
                                                  'grep ', 'find ', 'systemctl ', 'chmod ',
                                                  'mount ', 'ip ', 'ps '))),
                        (a.strip().splitlines() or [''])[0][:160])),
        ('Give the fix only. No recap, no follow-up questions.', lambda a: a.strip()[:400]),
    ]
    out = []
    pool = qa_pairs[:cap]
    for i, (q, a) in enumerate(pool):
        inst, shorten = styles[i % len(styles)]
        short = shorten(a)
        if len(short) < 8:
            continue
        out.append(row([{'role': 'system', 'content': SYSTEM},
                        {'role': 'user', 'content': q + '\n\n' + inst},
                        {'role': 'assistant', 'content': short}], 'brevity'))
    return out


def synth_decision(qa_pairs, cap):
    """Know-vs-search calibration: answer from knowledge, search once, or stop honestly."""
    out = []
    n = len(qa_pairs)
    for i, (q, a) in enumerate(qa_pairs[:cap]):
        terms = re.findall(r'[A-Za-z0-9_.#+/-]+', q)
        pinpoint = ' '.join(terms[:10]) or q[:60]
        broad = ' '.join(terms[:4]) or q[:30]
        oq, oa = qa_pairs[(i + 5) % n] if n > 1 else (q, a)
        off = _rank_block(1, 10, ' '.join(oq.split())[:70], 'https://offtopic.invalid/1', oa[:200])
        msgs = [{'role': 'system', 'content': TOOL_SYSTEM},
                {'role': 'user', 'content': q}]
        pat = i % 8
        if pat < 4 and len(a) < 400:
            # knows it: no tool call at all
            msgs.append({'role': 'assistant', 'content': clip(a, 800)})
        elif pat < 6:
            # does not know: ONE pinpoint search, then answer with the rank used
            msgs += [
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': pinpoint, 'rank': 1}}]})},
                {'role': 'user', 'content': 'Tool result (qwensearch): ' +
                    _rank_block(1, 10, pinpoint[:70], 'https://relevant.invalid/1', a[:400])},
                {'role': 'assistant', 'content': clip(a, 800) + '\n\n[1]'},
            ]
        else:
            # three searches, nothing useful -> stop and say what is uncertain
            msgs += [
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': pinpoint, 'rank': 1}}]})},
                {'role': 'user', 'content': 'Tool result (qwensearch): {"engine":"google","total":0,"results":[]}'},
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': broad, 'rank': 1}}]})},
                {'role': 'user', 'content': 'Tool result (qwensearch): ' + off},
                {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                    {'name': 'qwensearch', 'arguments': {'query': broad + ' docs', 'rank': 1}}]})},
                {'role': 'user', 'content': 'Tool result (qwensearch): ' + off},
                {'role': 'assistant', 'content': ('I could not confirm this from search. From what I '
                                                 'already know: ' + clip(a, 500) +
                                                 '\n\nUncertain - not verified by search.')},
            ]
        out.append(row(msgs, 'decision'))
    return out


def synth_debug_protocol(qa_pairs, cap):
    """4-stage thinking: AUDIT -> DEBUG -> REINFORCE -> FIX, no retry loops."""
    out = []
    for i, (q, a) in enumerate(qa_pairs[:cap]):
        first = q.strip().splitlines()[0][:160] if q.strip() else 'unknown'
        if i % 5 == 4:
            body = (f"AUDIT: The report is: {first}\n"
                    f"DEBUG: I cannot see the failing environment, logs or exact error text, "
                    f"so any 'fix' would be a guess.\n"
                    f"REINFORCE: No - guessing would make it worse and I would loop retrying.\n"
                    f"FIX: Stop. What I can say with what I know:\n{clip(a, 400)}\n"
                    f"To actually fix it I need: the exact command, its full error output, "
                    f"and the environment (OS, shell, versions).")
        else:
            body = (f"AUDIT: The problem is: {first}\n"
                    f"DEBUG: The root cause is the constraint stated in the question; "
                    f"the answer must address exactly that, not a generic version of it.\n"
                    f"REINFORCE: Yes - the fix below is checkable. Apply it once, verify, "
                    f"and do not retry the same failed step.\n"
                    f"FIX:\n{clip(a, 800)}")
        out.append(row([{'role': 'system', 'content': SYSTEM},
                        {'role': 'user', 'content': q},
                        {'role': 'assistant', 'content': body}], 'debug_protocol'))
    return out


def synth_clean_turns(qa_pairs, cap):
    """Answer and STOP: no follow-up questions, no self-interview loops."""
    out = []
    for q, a in qa_pairs[:cap]:
        sents = re.split(r'(?<=[.!?])\s+', a.strip())
        keep = []
        for s in sents:
            if s.strip().endswith('?'):
                continue  # never teach it to end by interrogating the user
            if s.strip():
                keep.append(s.strip())
            if len(keep) >= 3:
                break
        txt = ' '.join(keep).strip()
        if len(txt) < 20:
            continue
        msgs = [{'role': 'system', 'content': SYSTEM + ' End your reply when the answer is '
                 'complete; never ask the user a follow-up question.'},
                {'role': 'user', 'content': q},
                {'role': 'assistant', 'content': txt}]
        out.append(row(msgs, 'clean_turn'))
    return out


FOLLOWUPS = [
    'Now give me the exact command for that.',
    'What if it fails with permission denied?',
    'Now do the same on Android/Termux.',
    'Make it shorter - just the fix.',
    'Why does that work?',
]


def synth_multiturn(qa_pairs, cap):
    """Multi-turn coder-instruct: stay on topic, answer, stop - never self-interview."""
    out = []
    for i, (q, a) in enumerate(qa_pairs[:cap]):
        sents = [s for s in re.split(r'(?<=[.!?])\s+', a.strip()) if s.strip() and not s.strip().endswith('?')]
        if not sents:
            continue
        first = ' '.join(sents[:2])[:400]
        second = ' '.join(sents[2:5])[:500] or sents[0][:500]
        msgs = [
            {'role': 'system', 'content': SYSTEM + ' Stay on the same topic across turns, end '
             'your reply when done, and never ask the user a follow-up question.'},
            {'role': 'user', 'content': q},
            {'role': 'assistant', 'content': first},
            {'role': 'user', 'content': FOLLOWUPS[i % len(FOLLOWUPS)]},
            {'role': 'assistant', 'content': second},
        ]
        out.append(row(msgs, 'multiturn'))
    return out


def synth_needle(qa_pairs, cap):
    """Attention span: a key fact buried early must survive to the final answer."""
    out = []
    filler = ("The build server logs show routine entries. Path /data/local/tmp stays "
              "writable. The queue depth is unchanged. No thermal trip was recorded. ") * 8
    for q, a in qa_pairs[:cap]:
        first = a.strip().splitlines()[0][:200] if a.strip() else ''
        if len(first) < 20:
            continue
        key = q.strip().splitlines()[0][:120] + ' => ' + first
        ctx = filler[:500] + '\nKEY NOTE: ' + key + '\n' + filler[500:1500]
        msgs = [
            {'role': 'system', 'content': 'Read the entire context before answering. '
             'Answer only from the context, and stop when done.'},
            {'role': 'user', 'content': ctx + '\n\nQuestion: what did the KEY NOTE say about: '
             + q.strip()[:100]},
            {'role': 'assistant', 'content': first},
        ]
        out.append(row(msgs, 'attention'))
    return out



HELP_CMDS = [('find', '-name -type -mtime'), ('grep', '-r -n -E -i'), ('sed', '-i -E'),
             ('tar', '-czf -xzf'), ('adb', 'shell push pull install'), ('ss', '-ltnp'),
             ('systemctl', 'status restart enable'), ('curl', '-fsSL -o -H'),
             ('git', 'log diff status'), ('pkg', 'install search list-all')]


def synth_help_first(cap):
    """Unknown flags -> run `<cmd> -h` first, never invent an option."""
    out = []
    for i in range(cap):
        cmd, flags = HELP_CMDS[i % len(HELP_CMDS)]
        want = flags.split()[i % len(flags.split())]
        msgs = [
            {'role': 'system', 'content': TOOL_SYSTEM},
            {'role': 'user', 'content': f'Exact {cmd} command using {want} on Android? I need the real flags, not guesses.'},
            {'role': 'assistant', 'content': json.dumps({'tool_calls': [
                {'name': 'run_shell', 'arguments': {'command': f'{cmd} -h'}}]})},
            {'role': 'user', 'content': f'Tool result (run_shell exit 0): usage: {cmd} [...] real flags include {flags}'},
            {'role': 'assistant', 'content': f'Checked `{cmd} -h` first. The real flag is `{want}`: '
                                            f'`{cmd} {want} ...` - I only use options the help text actually lists.'},
        ]
        out.append(row(msgs, 'help_first'))
    return out

# Every snippet below is executed at build time; only passing code is emitted.
RUNNABLE_TASKS = [
    ('Add two integers a and b.',
     'def add(a, b):\n    return a + b',
     'assert add(2, 3) == 5 and add(-1, 1) == 0', 'print(add(2, 3))'),
    ('Return True when a string is a palindrome.',
     "def is_palindrome(s):\n    return s == s[::-1]",
     "assert is_palindrome('level') and not is_palindrome('hello')", "print(is_palindrome('level'))"),
    ('Count whitespace-separated words in a string.',
     "def count_words(s):\n    return len(s.split())",
     "assert count_words('a  b') == 2 and count_words('') == 0", "print(count_words('a  b'))"),
    ('Clamp v into [lo, hi].',
     'def clamp(v, lo, hi):\n    return max(lo, min(v, hi))',
     'assert clamp(5, 0, 3) == 3 and clamp(-1, 0, 3) == 0', 'print(clamp(5, 0, 3))'),
    ('Remove duplicates from a list and return it sorted.',
     'def dedup(xs):\n    return sorted(set(xs))',
     'assert dedup([3, 1, 3, 2]) == [1, 2, 3]', 'print(dedup([3, 1, 3, 2]))'),
    ('Retry a zero-argument function up to n times, then re-raise.',
     'def retry(fn, n=3):\n'
     '    for i in range(n):\n'
     '        try:\n            return fn()\n'
     '        except Exception:\n            if i == n - 1:\n                raise',
     "calls = {'n': 0}\n"
     'def flaky():\n'
     "    calls['n'] += 1\n"
     "    if calls['n'] < 3: raise ValueError('x')\n"
     "    return 'ok'\n"
     "assert retry(flaky, 3) == 'ok' and calls['n'] == 3", "print(retry(lambda: 42))"),
    ('Return the first n FizzBuzz values as a list of strings.',
     "def fizzbuzz(n):\n    return ['FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 "
     "else 'Buzz' if i % 5 == 0 else str(i) for i in range(1, n + 1)]",
     "assert fizzbuzz(15)[14] == 'FizzBuzz' and fizzbuzz(3)[0] == '1'", 'print(fizzbuzz(15))'),
    ('Count log lines containing the word ERROR.',
     "def count_errors(lines):\n    return sum(1 for line in lines if 'ERROR' in line)",
     "assert count_errors(['ok', 'ERROR x', 'ERROR y']) == 2", "print(count_errors(['ERROR x']))"),
    ('Compute the nth Fibonacci number iteratively.',
     'def fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a',
     'assert fib(10) == 55 and fib(0) == 0', 'print(fib(10))'),
    ('Parse an integer string, returning a default on failure.',
     'def safe_int(s, default=0):\n'
     '    try:\n        return int(s)\n    except (TypeError, ValueError):\n        return default',
     "assert safe_int('42') == 42 and safe_int('x', 7) == 7", "print(safe_int('42'))"),
    ('Flatten a nested list of arbitrary depth.',
     'def flatten(xs):\n'
     '    out = []\n'
     '    for x in xs:\n'
     '        out += flatten(x) if isinstance(x, list) else [x]\n'
     '    return out',
     'assert flatten([1, [2, [3]], 4]) == [1, 2, 3, 4]', 'print(flatten([1, [2, [3]]]))'),
    ('Parse key=value lines into a dict, ignoring blank lines.',
     'def parse_kv(text):\n'
     '    out = {}\n'
     '    for line in text.splitlines():\n'
     "        if '=' in line:\n            k, v = line.split('=', 1)\n            out[k.strip()] = v.strip()\n"
     '    return out',
     "assert parse_kv('a = 1\\n\\nb=2') == {'a': '1', 'b': '2'}", "print(parse_kv('a=1'))"),
    ('Format seconds as HH:MM:SS.',
     "def hms(seconds):\n    return '%02d:%02d:%02d' % (seconds // 3600, seconds % 3600 // 60, seconds % 60)",
     "assert hms(3661) == '01:01:01' and hms(0) == '00:00:00'", 'print(hms(3661))'),
]


def synth_runnable_code(cap):
    """Complete, executable Python answers - no placeholders, no stubs."""
    out = []
    for task, code, test, demo in RUNNABLE_TASKS[:cap]:
        program = code.rstrip() + "\n\nif __name__ == '__main__':\n    " + demo + '\n'
        try:
            a = subprocess.run([sys.executable, '-c', program], capture_output=True,
                               text=True, timeout=8)
            b = subprocess.run([sys.executable, '-c', code + '\n' + test], capture_output=True,
                               text=True, timeout=8)
            if a.returncode or b.returncode:
                continue
        except Exception:
            continue
        msgs = [
            {'role': 'system', 'content': SYSTEM + ' Return ONE complete Python program in a '
             '```python block. No placeholders and no incomplete snippets. Include a runnable '
             '__main__ demo that needs no arguments.'},
            {'role': 'user', 'content': task + '\n\nIt must pass: ' + test},
            {'role': 'assistant', 'content': '```python\n' + program.rstrip() + '\n```'},
        ]
        out.append(row(msgs, 'runnable_code'))
    return out


TOOL_FACTS = [
    ('Which Termux package runs Linux distros without root?', 'termux proot-distro no root',
     'proot-distro runs Linux distros in Termux without root.'),
    ('In llama.cpp, which file implements the Hexagon backend queue?',
     'llama.cpp ggml-hexagon.cpp Hexagon backend queue',
     'ggml-hexagon.cpp implements the Hexagon backend queue.'),
    ('Read https://en.wikipedia.org/wiki/Qualcomm_Hexagon and say who makes Hexagon.',
     'https://en.wikipedia.org/wiki/Qualcomm_Hexagon',
     'Qualcomm makes Hexagon DSPs.'),
    ('Exact command to list open ports with the owning process on Android?',
     'Android list open ports owning process ss lsof',
     'Use `ss -ltnp` or `lsof -i` to list ports with owning processes.'),
    ('What is the context length of Qwen3-0.6B?', 'Qwen3-0.6B context length 32768',
     'Qwen3-0.6B supports 32768 tokens of context.'),
    ('Which llama.cpp flag pins inference to the Hexagon NPU?',
     'llama.cpp --device HTP0 -ngl 99 Hexagon NPU flag',
     'Use `--device HTP0 -ngl 99` to run on the Hexagon NPU.'),
    ('How do I shallow-clone a git repository?', 'git shallow clone --depth 1',
     'Use `git clone --depth 1 <url>` for a shallow clone.'),
    ('Which Termux command searches for an installed package?',
     'termux pkg search installed package command',
     'Use `pkg search <name>` to find a Termux package.'),
    ('How do I list files with sizes in Termux?', 'termux ls list files command',
     'Use `ls -la` to list files with details.'),
    ('Exact git command to show the current branch?', 'git show current branch command',
     'Use `git branch --show-current`.'),
    ('How do I check free RAM on Android?', 'Android check free RAM command',
     'Use `free -h` to show free RAM.'),
    ('Which command archives a directory as a .tgz?', 'tar create tgz archive directory command',
     'Use `tar -czf out.tgz dir/`.'),
    ('How do I grep recursively with line numbers?', 'grep recursive line number command',
     'Use `grep -rn "pattern" dir/`.'),
    ('How do I find files modified in the last day?', 'find files modified last day command',
     'Use `find . -mtime -1`.'),
    ('Which shell file sets persistent aliases in Termux?', 'Termux bashrc aliases file',
     '`~/.bashrc` sets persistent aliases.'),
    ('How do I install a package in Termux?', 'termux pkg install command',
     'Use `pkg install <package>`.'),
    ('Which command shows open files for a process on Linux?',
     'lsof list open files process command', 'Use `lsof -p <pid>`.'),
    ('How do I count lines in a file?', 'wc count lines file command',
     'Use `wc -l <file>`.'),
    ('Which curl flag follows redirects?', 'curl follow redirects -L flag',
     'Use `curl -L` to follow redirects.'),
]


def synth_exact_tooljson(cap):
    """Exact tool-call JSON, rank-1-first, and no-search answers."""
    out = []
    for i, (q, query, fact) in enumerate(TOOL_FACTS):
        call = json.dumps({'tool_calls': [{'name': 'qwensearch',
                                           'arguments': {'query': query}}]}, ensure_ascii=False)
        tool = f'[1] fact {i + 1}\n    https://example.org/r/{i + 1}\n    {fact}'
        out.append(row([
            {'role': 'system', 'content': TOOL_SYSTEM},
            {'role': 'user', 'content': q},
            {'role': 'assistant', 'content': call},
            {'role': 'user', 'content': 'Tool result (qwensearch): ' + tool +
             '\n(rank read: 1; total ranks read: 1)'},
            {'role': 'assistant', 'content': fact + ' [1]'},
        ], 'tool_exact'))
        # Rank 1 was insufficient -> read rank 2 before answering.
        call1 = json.dumps({'tool_calls': [{'name': 'qwensearch',
                                            'arguments': {'query': query}}]}, ensure_ascii=False)
        call2 = json.dumps({'tool_calls': [{'name': 'qwensearch',
                                            'arguments': {'query': query, 'rank': 2}}]},
                           ensure_ascii=False)
        out.append(row([
            {'role': 'system', 'content': TOOL_SYSTEM},
            {'role': 'user', 'content': q},
            {'role': 'assistant', 'content': call1},
            {'role': 'user', 'content': 'Tool result (qwensearch): [1] unrelated\n'
             '    https://example.org/r/0\n    No answer here.\n'
             '(rank read: 1; total ranks read: 1)'},
            {'role': 'assistant', 'content': call2},
            {'role': 'user', 'content': 'Tool result (qwensearch): [2] answer\n'
             f'    https://example.org/r/{i + 1}\n    {fact}\n'
             '(rank read: 2; total ranks read: 2)'},
            {'role': 'assistant', 'content': fact + ' [2]'},
        ], 'tool_exact'))
    for q, a in [('2+2?', '4'), ('What is the capital of France?', 'Paris.'),
                 ('Print the first line of a file in bash.', '`head -n 1 <file>`')]:
        out.append(row([
            {'role': 'system', 'content': TOOL_SYSTEM},
            {'role': 'user', 'content': q},
            {'role': 'assistant', 'content': a},
        ], 'tool_exact'))
    return out[:cap]


def src_local_seeds():
    out = []
    for fp in glob.glob(os.path.join(os.path.dirname(__file__), 'seeds', '*.jsonl')):
        for line in open(fp, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            try:
                ex = json.loads(line)
            except Exception:
                continue
            msgs = ex.get('messages') or []
            if len(msgs) >= 2:
                out.append(row(add_system(msgs), ex.get('domain', 'general')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='out/heavy/train.jsonl')
    ap.add_argument('--cap', type=int, default=20000, help='max rows per source')
    ap.add_argument('--tldr-dir', default='out/tldr')
    ap.add_argument('--weights', default='', help='JSON domain->factor from the previous eval')
    ap.add_argument('--seed', type=int, default=1337, help='shuffle seed (use the run id so each run sees new data)')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    random.seed(a.seed)

    qa_pairs = []
    batches = []
    for name, fn in [('seeds', lambda: src_local_seeds()),
                     ('tldr', lambda: src_tldr(a.cap, a.tldr_dir)),
                     ('glaive', lambda: src_glaive(a.cap)),
                     ('xlam', lambda: src_xlam(a.cap)),
                     ('instruction_following', lambda: src_messages(
                         a.cap, 'allenai/tulu-3-sft-personas-instruction-following', 'instruction_following')),
                     ('chat', lambda: src_messages(
                         a.cap, 'HuggingFaceTB/smoltalk', 'chat')),
                     ('code', lambda: src_code(a.cap, qa_pairs))]:
        try:
            b = fn()
            print(f'{name}: {len(b)} rows', flush=True)
            batches += b
        except Exception as e:
            print(f'FAILED {name}: {type(e).__name__}: {e}', flush=True)
    try:
        ws = synth_qwensearch(qa_pairs, 3000)
        print(f'web_search: {len(ws)} rows', flush=True)
        batches += ws
    except Exception as e:
        print('FAILED web_search:', e, flush=True)
    try:
        br = synth_brevity(qa_pairs, 2000)
        print(f'brevity: {len(br)} rows', flush=True)
        batches += br
    except Exception as e:
        print('FAILED brevity:', e, flush=True)
    try:
        dc = synth_decision(qa_pairs, 2000)
        print(f'decision: {len(dc)} rows', flush=True)
        batches += dc
    except Exception as e:
        print('FAILED decision:', e, flush=True)
    try:
        dp = synth_debug_protocol(qa_pairs, 1500)
        print(f'debug_protocol: {len(dp)} rows', flush=True)
        batches += dp
    except Exception as e:
        print('FAILED debug_protocol:', e, flush=True)
    try:
        ct = synth_clean_turns(qa_pairs, 3000)
        print(f'clean_turn: {len(ct)} rows', flush=True)
        batches += ct
    except Exception as e:
        print('FAILED clean_turn:', e, flush=True)
    try:
        mt = synth_multiturn(qa_pairs, 2500)
        print(f'multiturn: {len(mt)} rows', flush=True)
        batches += mt
    except Exception as e:
        print('FAILED multiturn:', e, flush=True)
    try:
        hf = synth_help_first(1200)
        print(f'help_first: {len(hf)} rows', flush=True)
        batches += hf
    except Exception as e:
        print('FAILED help_first:', e, flush=True)
    try:
        nd = synth_needle(qa_pairs, 2000)
        print(f'attention: {len(nd)} rows', flush=True)
        batches += nd
    except Exception as e:
        print('FAILED attention:', e, flush=True)
    try:
        rc = synth_runnable_code(600)
        print(f'runnable_code: {len(rc)} rows', flush=True)
        batches += rc
    except Exception as e:
        print('FAILED runnable_code:', e, flush=True)
    try:
        tj = synth_exact_tooljson(600)
        print(f'tool_exact: {len(tj)} rows', flush=True)
        batches += tj
    except Exception as e:
        print('FAILED tool_exact:', e, flush=True)

    # drop unprompted self-directed questions from assistant turns
    def last_asst(r):
        return next((m['content'] for m in reversed(r['messages']) if m['role'] == 'assistant'), '')
    def last_user(r):
        return next((m['content'] for m in reversed(r['messages']) if m['role'] == 'user'), '')
    before = len(batches)
    batches = [r for r in batches
               if not (last_asst(r).rstrip().endswith('?') and '?' not in last_user(r))]
    print(f'self-question filter: {before} -> {len(batches)}', flush=True)

    # near-duplicate removal: don't let the model parrot one template
    seen, uniq = set(), []
    for r in batches:
        key = hashlib.sha1((re.sub(r"[0-9]+", "#", last_user(r).lower()) + "|" +
                           re.sub(r"[0-9]+", "#", last_asst(r).lower())).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    print(f'near-dup filter: {len(batches)} -> {len(uniq)}', flush=True)
    batches = uniq

    # stratified interleave by domain: every slice is domain-balanced
    by = {}
    for r in batches:
        by.setdefault(r.get('domain', 'general'), []).append(r)
    order = sorted(by)
    for v in by.values():
        random.shuffle(v)
    inter = []
    while any(by.values()):
        for d in order:
            if by[d]:
                inter.append(by[d].pop())
    batches = inter

    # curated token budget (default 20M: 2-3 epochs instead of 0.6)
    max_tokens = int(os.environ.get('MAX_TOKENS', '20000000'))
    if max_tokens:
        kept, chars = [], 0
        for r in batches:
            c = len(json.dumps(r))
            if chars + c > max_tokens * 4:
                break
            kept.append(r)
            chars += c
        print(f'token cap: {len(batches)} -> {len(kept)} rows (~{chars // 4 / 1e6:.1f}M tokens)', flush=True)
        batches = kept
    weights = {}
    if a.weights and os.path.exists(a.weights):
        try:
            weights = json.load(open(a.weights))
        except Exception:
            weights = {}
    if weights:
        boosted = []
        for r in batches:
            f = float(weights.get(r.get('domain'), 1.0))
            boosted.append(r)
            for _ in range(min(2, int(round(f)) - 1)):
                boosted.append(r)  # at most 3x per example
        print('weights applied:', weights, f'{len(batches)} -> {len(boosted)} rows', flush=True)
        batches = boosted
    # diversity report + capacity sanity (printed on the runner, not guessed)
    cmds = {}
    for r in batches:
        for m in r['messages']:
            if m['role'] == 'assistant':
                for c in re.findall(r'^\s*([a-z][a-z0-9_.-]{1,20})\b', m['content'], re.M):
                    cmds[c] = cmds.get(c, 0) + 1
    top = sorted(cmds.items(), key=lambda x: -x[1])[:20]

    def _tri(s):
        ws = re.findall(r'[a-z]+', s.lower())
        return {tuple(ws[i:i + 3]) for i in range(max(0, len(ws) - 2))}
    sample = batches[:2000]
    tri = [_tri(' '.join(m['content'] for m in r['messages'])) for r in sample]
    alltri = set().union(*tri) if tri else set()
    total = sum(len(t) for t in tri)
    est = sum(len(json.dumps(r)) for r in batches) // 4
    print('DIVERSITY REPORT', flush=True)
    print(' unique_tokens ~', est, flush=True)
    print(' top-20 commands:', top, flush=True)
    print(f' trigram uniqueness: {len(alltri) / max(1, total):.3f} '
          f'({len(alltri)} unique / {total} total)', flush=True)

    with open(a.out, 'w', encoding='utf-8') as f:
        for r in batches:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    chars = sum(len(json.dumps(r)) for r in batches)
    print(f'TOTAL {len(batches)} rows, ~{chars // 4 / 1e6:.1f}M tokens, -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
