#!/usr/bin/env python3
"""Compact continual learning: corrections -> merged lessons -> context.

No arbitrary cap. Storage is LZMA-compressed JSONL (one line per lesson).
Near-duplicates merge in place; each lesson keeps a bandit score (wins/uses).
After a LoRA retrain has absorbed a lesson into the weights, `absorb()` strips
its text to a tiny hash marker - the knowledge now lives in the weights, the
memory only remembers that it was learned.

The on-device loop injects the top-k relevant lessons into the system prompt.
The weight loop is `--export`: SFT rows that train_heavy.py can resume from.
"""
import hashlib
import json
import lzma
import os
import re
import time

STOP = set("the a an is it to of and or in on for with this that i you my me we they be can "
           "not no yes do does did use using used what why how which when where".split())


def _tokens(s):
    return {t for t in re.findall(r'[a-z0-9_./-]{2,}', (s or '').lower()) if t not in STOP}


class Lessons:
    def __init__(self, path, max_items=100000):
        self.path = path
        self.max_items = max_items
        self.items = self._load()
        self._index = {}
        for i, it in enumerate(self.items):
            for t in it.get('toks') or []:
                self._index.setdefault(t, set()).add(i)

    # ---------------------------------------------------------------- storage
    def _load(self):
        out = []
        if not os.path.exists(self.path):
            return out
        try:
            if self.path.endswith('.xz'):
                raw = lzma.open(self.path, 'rt', encoding='utf-8', errors='replace')
            else:
                raw = open(self.path, encoding='utf-8', errors='replace')
            with raw as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
        except Exception:
            pass
        return out

    def _save(self):
        tmp = self.path + '.tmp'
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        data = ''.join(json.dumps(it, ensure_ascii=False) + '\n' for it in self.items)
        if self.path.endswith('.xz'):
            with lzma.open(tmp, 'wt', encoding='utf-8', preset=9) as f:
                f.write(data)
        else:
            with open(tmp, 'w', encoding='utf-8') as f:
                f.write(data)
        os.replace(tmp, self.path)

    def stats(self):
        size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        live = sum(1 for it in self.items if not it.get('absorbed'))
        return {'items': len(self.items), 'live': live,
                'absorbed': len(self.items) - live,
                'bytes': size, 'bytes_per_item': round(size / max(1, len(self.items)), 1)}

    # ------------------------------------------------------------------ learn
    def _candidates(self, toks):
        """Items that could be near-duplicates: share the rarest tokens."""
        if not toks:
            return []
        ranked = sorted(toks, key=lambda t: len(self._index.get(t, ())))
        cand = set()
        for t in ranked[:3]:
            cand |= self._index.get(t, set())
        return [self.items[i] for i in cand]

    def add(self, wrong, right, tags='', save=True):
        """Merge into the most similar lesson, else append. One line per lesson."""
        toks = _tokens(wrong + ' ' + right)
        best, best_sim = None, 0.0
        for it in self._candidates(toks):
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
            best.pop('absorbed', None)
            idx = self.items.index(best)
            for t in best['toks']:
                self._index.setdefault(t, set()).add(idx)
        else:
            it = {'id': hashlib.sha1(' '.join(sorted(toks)).encode()).hexdigest()[:10],
                  'wrong': (wrong or '')[:600], 'right': (right or '')[:600],
                  'tags': tags, 'toks': sorted(toks), 'ts': time.time(),
                  'uses': 0, 'wins': 0, 'losses': 0}
            self.items.append(it)
            idx = len(self.items) - 1
            for t in it['toks']:
                self._index.setdefault(t, set()).add(idx)
        if len(self.items) > self.max_items:
            self.items.sort(key=lambda x: (x.get('wins', 0) + 1) / (x.get('uses', 0) + 2))
            self.items = self.items[-self.max_items:]
            self._index = {}
            for i, it in enumerate(self.items):
                for t in it.get('toks') or []:
                    self._index.setdefault(t, set()).add(i)
        if save:
            self._save()

    def flush(self):
        self._save()

    def reward(self, lesson_id, ok):
        for it in self.items:
            if it['id'] == lesson_id:
                it['uses'] = it.get('uses', 0) + 1
                key = 'wins' if ok else 'losses'
                it[key] = it.get(key, 0) + 1
        self._save()

    # --------------------------------------------------------------- retrieval
    def retrieve(self, text, k=4):
        toks = _tokens(text)
        now = time.time()
        scored = []
        for it in self.items:
            if it.get('absorbed'):
                continue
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

    # ------------------------------------------------------- weights pipeline
    def export_training(self, path):
        """Write compact SFT rows for the next LoRA retrain."""
        n = 0
        with open(path, 'w', encoding='utf-8') as f:
            for it in self.items:
                if it.get('absorbed') or not it.get('right'):
                    continue
                msgs = [{'role': 'system', 'content':
                         'You are a precise engineering assistant. Learn from the correction.'},
                        {'role': 'user', 'content': it['wrong'][:400] or 'What went wrong?'},
                        {'role': 'assistant', 'content': it['right']}]
                f.write(json.dumps({'messages': msgs, 'domain': 'lesson'}, ensure_ascii=False) + '\n')
                n += 1
        return n

    def absorb(self, min_wins=1):
        """After a successful retrain: keep a tiny marker, drop the text."""
        n = 0
        for it in self.items:
            if it.get('absorbed') or it.get('wins', 0) < min_wins:
                continue
            it['absorbed'] = True
            it['hash'] = it['id']
            for key in ('wrong', 'right', 'toks'):
                it.pop(key, None)
            n += 1
        if n:
            self._save()
        return n


if __name__ == '__main__':
    import sys
    args = sys.argv[1:]
    export = ''
    if '--export' in args:
        i = args.index('--export')
        export = args[i + 1]
        del args[i:i + 2]
    do_absorb = '--absorb' in args
    if do_absorb:
        args.remove('--absorb')
    L = Lessons(args[0] if args else 'lessons.jsonl.xz')
    print(L.stats())
    for it in L.items[:5]:
        print(it['id'], it.get('wins', 0), '/', it.get('uses', 0), '-', str(it.get('wrong'))[:60])
    if export:
        print('exported', L.export_training(export), 'rows ->', export)
    if do_absorb:
        print('absorbed', L.absorb(), 'lessons ->', L.stats())
