"""Score the archived simulations offline, with dialogue-level pairing."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys

from context_run import evaluate
from data import dump, groups, refs, sample, split, write
from ordering import TOKENIZER


def summarize(record):
    turns, requests = record['turns'], record['requests']
    stats = Counter(sessions=1, turns=len(turns), requests=len(requests),
                    model_turns=len({r['turn'] for r in requests}),
                    session_strict=int(all(t['score']['strict'] for t in turns)),
                    session_goal=int(record['checks']['all_turn_goal_states_match']),
                    final_match=int(record['checks']['final_state_match']))
    for n, t in enumerate(turns):
        stats.update(t['score'])
        stats.update(calls=len(t['steps']), elapsed_ms=t['elapsed_ms'],
                     interrupted=int(bool(t['error'])),
                     model_strict=int(t['score']['strict'] and any(q['turn'] == n for q in requests)))
    for q in requests:
        ids = TOKENIZER.encode(q['prompt'], add_special_tokens=False).ids
        assert len(ids) == q['input_n'] == q['prompt_n'] + q['cache_n']
        assert hashlib.sha256(dump(ids).encode()).hexdigest() == q['sha256']
        stats.update({k:q[k] for k in ('input_n', 'cache_n', 'prompt_n', 'predicted_n', 'prompt_ms', 'wall_ms')})
    return stats


def paired(records):
    rng = random.Random(314159)
    pairs = [(d['shared'], d['scoped']) for d in records.values()]
    result = {}
    for key in ('strict', 'session_strict', 'prompt_n', 'elapsed_ms', 'prompt_ms'):
        rows = [(a[key], b[key]) for a,b in pairs]
        def change(batch):
            left, right, _ = map(sum, zip(*batch))
            if key == 'strict':
                return (right - left) / sum(r[2] for r in batch)
            if key == 'session_strict':
                return (right - left) / len(batch)
            return (left - right) / left if left else 0
        rows = [(a, b, p[0]['turns']) for (a,b), p in zip(rows, pairs)]
        dist = sorted(change(rng.choices(rows, k=len(rows))) for _ in range(2000))
        result[key] = [change(rows), dist[49], dist[1949]]
    return result


def score(dest):
    config = json.loads((dest / 'config.json').read_bytes())
    if config['pilot']:
        dev = set(split()[0])
        cases = {r['case_id']:r for key, variants in groups().items() if key in dev for r in variants}
    else:
        cases = {r['case_id']:r for r in sample(config['seed'])}
        assert config['ids'] == list(cases)
    targets = refs({r['supervision_id'] for r in cases.values()})
    by_id = defaultdict(dict)
    totals, errors, times = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    with gzip.open(dest/'traces.jsonl.gz', 'rt', encoding='utf8') as src, (dest/'checks.jsonl').open('w', encoding='utf8') as f:
        for line in src:
            rec = json.loads(line)
            key, mode = rec['case_id'], rec['mode']
            case = cases[key]
            assert [t['user'] for t in rec['turns']] == case['user_turns']
            assert mode not in by_id[key]
            evaluated = evaluate(rec, targets[case['supervision_id']])
            stats = summarize(evaluated)
            by_id[key][mode] = stats
            totals[mode].update(stats)
            errors[mode].update(t['error'] for t in rec['turns'] if t['error'])
            times[mode].extend(t['elapsed_ms'] for t in rec['turns'])
            f.write(dump(dict(id=key, mode=mode, totals=stats, turns=[t['score'] for t in rec['turns']])) + '\n')
    assert list(by_id) == config['ids']
    for group in by_id.values():
        assert set(group) == {'shared', 'scoped', 'rules'}
    for mode, stats in totals.items():
        stats.update(turn_p50_ms=median(times[mode]), turn_p95_ms=sorted(times[mode])[int(len(times[mode])*.95)])
        print(mode, stats['strict'], '/', stats['turns'], 'extra writes', stats['extra_writes'])
    report = dict(totals=totals, errors=errors, scoped_vs_shared=paired(by_id))
    write(dest/'scores.json', report)
    return report


if __name__ == '__main__':
    score(Path(sys.argv[1]))
