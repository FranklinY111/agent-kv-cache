"""Exact-token LCP sensitivity study. No latency, KV hit or accuracy claims."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from itertools import combinations
import json
from pathlib import Path

from data import HEAD, LINKS, TOOLS, OUT, dump, refs, split, write
from ordering import TOKENIZER
from retrieve import D

START = '<|im_start|>system\n'
DOMAINS = {r:tuple(sorted(s for s in D if D[s] == r)) for r in sorted(set(D.values()))}


def encode(text):
    return TOKENIZER.encode(text, add_special_tokens=False).ids


@lru_cache(None)
def schemas(skills):
    return frozenset(t for s in skills for t in LINKS[s])


@lru_cache(None)
def block(core, rest=()):
    # Billing and visibility use the real skill headers and complete schemas.
    def part(names, tools):
        return ''.join(HEAD[s] for s in names) + dump([TOOLS[t] for t in sorted(tools)])+'\n'
    fixed = part(core, schemas(core))
    return fixed + (part(rest, schemas(rest) - schemas(core)) if rest else '')


def learn(budget):
    """Maximize dev-weighted coverage of headers and deduplicated schemas."""
    counts = defaultdict(Counter)
    for case in refs(set(split()[0])).values():
        for turn in case['turns']:
            for role in {D[s] for s in turn['skills']}:
                pack = tuple(s for s in turn['skills'] if D[s] == role)
                counts[role].update(pack)
                counts[role].update(schemas(pack))
    size = {s:len(encode(t)) for s,t in HEAD.items()}
    size.update({s:len(encode(dump(t))) for s,t in TOOLS.items()})
    result = {}
    for r, names in DOMAINS.items():
        best = (-1, 0)
        for k in range(len(names)+1):
            for c in combinations(names, k):
                cost = len(encode(block(c)))
                if cost > budget:
                    continue
                saved = sum(size[x]*counts[r][x] for x in (*c, *schemas(c)))
                if (saved, -cost) > best:
                    best, result[r] = (saved, -cost), c
    return result


def common(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))


def evaluate(dest):
    policies = {'active':{r:() for r in DOMAINS}, 'core2048':learn(2048), 'domain':DOMAINS}
    configs = {p:{r:dict(skills=xs, tokens=len(encode(block(xs)))) for r,xs in packs.items()}
               for p,packs in policies.items()}
    totals = {p:Counter() for p in policies}
    last = {p:{} for p in policies}
    calls = Counter()
    with gzip.open(OUT/'314159/context_v2/traces.jsonl.gz', 'rt', encoding='utf8') as src:
        for line in src:
            rec = json.loads(line)
            if rec['mode']!='scoped':
                continue
            seen = set()
            for q in rec['requests']:
                r = q['role']
                calls[r] += 1
                names = rec['turns'][q['turn']]['skills']
                ordered = tuple(sorted(s for s in names if D[s]==r))
                assert q['prompt'].startswith(START)
                for p, packs in policies.items():
                    c = packs[r]
                    rest = tuple(s for s in ordered if s not in c)
                    public = START+block(c,rest)
                    ids = encode(public + q['prompt'][len(START):])
                    if len(ids)+28>=8192:
                        raise ValueError('overflow')
                    limit = common(ids, encode(public))
                    previous, old_limit = last[p].get(r, ([],0))
                    match = min(common(previous,ids),len(ids)-1)
                    cold = match if r in seen else 0
                    warm = match if r in seen else min(match, limit, old_limit)
                    totals[p].update(calls=1,input_n=len(ids),cold_prompt_n=len(ids)-cold,
                                     warm_prompt_n=len(ids)-warm)
                    last[p][r] = (ids,limit)
                seen.add(r)
    assert sum(calls.values())==738
    report = dict(source='314159/context_v2 scoped fixed trace', calls=calls, configs=configs,
                  totals=totals, note='Token LCP only, no inference. Cold resets per conversation. '
                  'Warm caps cross-session reuse at the static directory boundary, no eviction. '
                  'One slot per domain. 2048 is a development-selected directory budget per role.')
    write(dest/'policy.json', report)
    return report


if __name__ == '__main__':
    import sys
    print(evaluate(Path(sys.argv[1]))['totals'])
