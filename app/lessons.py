#!/usr/bin/env python3
"""Compact continual learning: corrections -> merged lessons -> context.

One small JSONL file, not millions of logs. Similar lessons are merged in
place; each keeps a bandit score (wins/uses) so the ones that actually helped
rank first. The top-k relevant lessons are injected into the system prompt.

This is the on-device half. The weight-update half is the periodic LoRA
retrain: `export_training()` writes SFT rows that train_heavy.py can resume
from, so daily corrections slowly shape the model too.
"""
import hashlib
import json
import os
import re
import time

STOP = set("the a an is it to of and or in on for with this that i you my me we they be can "
           "not no yes do does did use using used what why how which when where".split())


def _tokens(s):
    return {t for t in re.findall(r'[a-z0-9_./-]{2,}', (s or '').lower()) if t not in STOP}


class Lessons:
    def __init__(self, path, max_items=500):
        self.path = path
        self.max_items = max_items
        self.items = self._load()

    def _load(self):
        out = []
        if os.path.exists(self.path):
            for line in open(self.path, encoding='utf-8', errors='replace'):
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
        return out

    def _save(self):
        tmp = self.path + '.tmp'
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        with open(tmp, 'w', encoding='utf-8') as f:
            for it in self.items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        os.replace(tmp, self.path)

    def add(self, wrong, right, tags=''):
        """Merge into the most similar lesson, else append. One line per lesson."""
        toks = _tokens(wrong + ' ' + right)
        best, best_sim = None, 0.0
        for it in self.items:
            other = set(it.get('toks') or [])
            sim = len(toks & other) / max(1, len(toks | other))
            if sim > best_sim:
                best, best_sim = it, sim
        if best is not None and best_sim >= 0.55:
            best['right'] = (right or best['right'])[:600]
            best['wrong'] = best['wrong'][:600]
            best['toks'] = sorted(toks | set(best.get('toks') or []))
            best['ts'] = time.time()
            best['merged'] = best.get('merged', 0) + 1
        else:
            self.items.append({
                'id': hashlib.sha1(' '.join(sorted(toks)).encode()).hexdigest()[:10],
                'wrong': (wrong or '')[:600], 'right': (right or '')[:600],
                'tags': tags, 'toks': sorted(toks), 'ts': time.time(),
                'uses': 0, 'wins': 0, 'losses': 0})
        if len(self.items) > self.max_items:
            self.items.sort(key=lambda x: (x.get('wins', 0) + 1) / (x.get('uses', 0) + 2))
            self.items = self.items[-self.max_items:]
        self._save()

    def reward(self, lesson_id, ok):
        for it in self.items:
            if it['id'] == lesson_id:
                it['uses'] = it.get('uses', 0) + 1
                key = 'wins' if ok else 'losses'
                it[key] = it.get(key, 0) + 1
        self._save()

    def retrieve(self, text, k=4):
        toks = _tokens(text)
        now = time.time()
        scored = []
        for it in self.items:
            overlap = len(toks & set(it.get('toks') or [])) / max(1, len(toks))
            quality = (it.get('wins', 0) + 1) / (it.get('uses', 0) + 2)
            recency = 1 / (1 + (now - it.get('ts', 0)) / 86400 / 30)
            scored.append((overlap * 2 + quality + 0.1 * recency, it))
        scored.sort(key=lambda x: -x[0])
        return [it for s, it in scored[:k] if s > 0.6]

    def block(self, text, k=4):
        got = self.retrieve(text, k)
        if not got:
            return '', []
        lines = ['LESSONS FROM PAST CORRECTIONS (apply only if relevant):']
        for it in got:
            lines.append(f"- When: {it['wrong'][:140]}\n  Do: {it['right'][:180]}")
        return '\n'.join(lines), [it['id'] for it in got]

    def export_training(self, path):
        """Write compact SFT rows for the next LoRA retrain."""
        n = 0
        with open(path, 'w', encoding='utf-8') as f:
            for it in self.items:
                if not it.get('right'):
                    continue
                msgs = [{'role': 'system', 'content':
                         'You are a precise engineering assistant. Learn from the correction.'},
                        {'role': 'user', 'content': it['wrong'][:400] or 'What went wrong?'},
                        {'role': 'assistant', 'content': it['right']}]
                f.write(json.dumps({'messages': msgs, 'domain': 'lesson'}, ensure_ascii=False) + '\n')
                n += 1
        return n


if __name__ == '__main__':
    import sys
    args = sys.argv[1:]
    export = ''
    if '--export' in args:
        i = args.index('--export')
        export = args[i + 1]
        del args[i:i + 2]
    L = Lessons(args[0] if args else 'lessons.jsonl')
    print(len(L.items), 'lessons')
    for it in L.items[:10]:
        print(it['id'], it.get('wins', 0), '/', it.get('uses', 0), '-', it['wrong'][:60])
    if export:
        print('exported', L.export_training(export), 'rows ->', export)
