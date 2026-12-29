"""Offline diagnostics. Workflow labels are used only here, after execution."""
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys
from data import OUT, lines, write, refs, split, sample, groups
from skill_router import SkillRouter, norm
from retrieve import D
from agent_context import EDGES


def lower_bound(k, n):
    # Invert P[Bin(n,p) >= k] = 0.025 for a one-sided exact lower bound.
    if k == 0:
        return 0.
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo + hi) / 2
        tail = math.fsum(math.comb(n, i) * mid**i * (1-mid)**(n-i) for i in range(k, n+1))
        if tail < .025:
            lo = mid
        else:
            hi = mid
    return lo


def generalization(seed):
    cases = sample(seed)
    targets = refs({c['supervision_id'] for c in cases})
    dev = refs(set(split()[0]))
    by_family = defaultdict(list)
    router = SkillRouter()
    literal = {x for x,_ in router.rows}
    masked = {router.mask(x) for x in literal}
    counts = Counter()
    for c in cases:
        gold = targets[c['supervision_id']]
        for text, t in zip(c['user_turns'], gold['turns'], strict=True):
            counts.update(turns=1, literal_overlap=int(norm(text) in literal),
                          masked_overlap=int(router.mask(text) in masked))
            by_family[gold['title']].append((text, t['skills']))
    details = {}
    for family, rows in by_family.items():
        router = SkillRouter([k for k,v in dev.items() if v['title'] != family])
        hits = sum(list(router.route(text)[0]) == skills for text, skills in rows)
        details[family] = [hits, len(rows)]
        counts.update(excluding_family=hits)
    return dict(counts=counts, excluded_skill_hits_and_total=details)


def audit(dest):
    config = json.loads((dest/'config.json').read_bytes())
    assert not config['pilot']
    seed = config['seed']
    manifest = OUT / str(seed) / 'manifest.json'
    if manifest.exists():
        assert config['ids'] == json.loads(manifest.read_bytes())['ordered_case_ids']
    checks = {(r['id'], r['mode']): r for r in lines(dest/'checks.jsonl')}
    assert len(checks) == 3 * len(config['ids'])
    pair = Counter()
    good = defaultdict(Counter)
    imports = Counter()
    calls = defaultdict(dict)
    roles = defaultdict(Counter)
    with gzip.open(dest/'traces.jsonl.gz', 'rt', encoding='utf8') as f:
        for row in f:
            record = json.loads(row)
            key, mode = record['case_id'], record['mode']
            if mode == 'rules':
                continue
            for i,t in enumerate(record['turns']):
                for role, facts in t['imports'].items():
                    for fact, value in facts.items():
                        _, recipient, age = EDGES[fact]
                        assert recipient == role and 0 <= i - value['turn'] <= age
                        if mode == 'scoped':
                            imports[fact] += 1
            for q in record['requests']:
                role, i = q['role'], q['turn']
                turn = record['turns'][i]
                k = key, i, role, q['question']
                assert k not in calls[mode]
                calls[mode][k] = q
                payload = q['prompt'].split('<|im_start|>user\n',1)[1].split('\n',1)[0]
                view = json.loads(payload)
                assert q['input_n'] <= config['budgets'][role]['prompt_tokens']
                assert view['当前指令'] == (turn['parts'][role] if mode == 'scoped' else turn['user'])
                if mode == 'scoped':
                    for stamp, skill, _ in view['相关记录']:
                        assert D[skill] == role and skill in turn['skills']
                        assert 0 <= i-stamp <= config['budgets'][role]['history_turns']
                    roles[role].update(requests=1, history=int(bool(view['相关记录'])),
                                       split_text=int(turn['user'] != view['当前指令']))
    for key in config['ids']:
        left, right = [checks[key,m]['totals'] for m in ('shared','scoped')]
        a, b = left['session_strict'], right['session_strict']
        pair[['neither','scoped_only','shared_only','both'][2*a+b]] += 1
        if a and b:
            for m, stats in [('shared', left), ('scoped', right)]:
                good[m].update(stats)
    common = calls['shared'].keys() & calls['scoped'].keys()
    matched = {m:{k:sum(req[i][k] for i in common) for k in ('input_n','prompt_n','cache_n','wall_ms')}
               for m, req in calls.items()}
    n = len(config['ids'])
    low = lower_bound(pair['scoped_only'], n) + lower_bound(n - pair['shared_only'], n) - 1
    out = dict(strict_pairs=pair, conservative_session_difference_lower95=low, both_pass=good,
               matched_requests=len(common), matched=matched, scoped_imports=imports, scoped_roles=roles,
               changed_decisions=sum(calls['shared'][i]['text'] != calls['scoped'][i]['text'] for i in common),
               routing_diagnostic=generalization(seed))
    write(dest/'audit.json', out)
    print(pair, 'aligned requests', len(common), out['routing_diagnostic']['counts'])


if __name__ == '__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'314159/context_v2')
