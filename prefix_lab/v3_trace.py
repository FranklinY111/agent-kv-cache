"""Isolate prompt caching on V2 scoped TRACE episodes, with one slot per role.

Pass an existing native.Client backed by >=6 slots to run(api, dest). Both
arms are serial. Only cache_prompt differs, never the verifier's policy.
"""
from collections import Counter
import gzip
import random
from statistics import median
from types import SimpleNamespace

from context_model import Verifier
from context_run import City, SkillRouter, budgets, evaluate, simulate
from context_score import paired, summarize
from data import HEAD, LINKS, TOOLS, dump, refs, sample, write
from ordering import length
from retrieve import D


SEED = 314159
SLOTS = {role: i for i, role in enumerate(sorted(set(D.values())))}


def domain_prefix(role):
    skills = sorted(s for s in HEAD if D[s] == role)
    tools = sorted({t for s in skills for t in LINKS[s]})
    headers = ''.join(HEAD[s] for s in skills)
    schemas = dump([TOOLS[name] for name in tools])
    text = f'你是座舱{role}助手。以下是本域技能和工具定义。\n{headers}{schemas}\n'
    return text, dict(slot=SLOTS[role], skills=skills, tools=tools,
                      header_tokens=length(headers), schema_tokens=length(schemas),
                      prefix_tokens=length(text))


class PinnedVerifier(Verifier):
    def __init__(self, api, template, prefixes, cache):
        def complete(ids, grammar, n, slot):
            if len(ids) + n + 16 >= 8192:
                raise ValueError(f'Context overflow in slot {slot}: {len(ids)} prompt tokens')
            result = api.run(ids, grammar, n=n, slot=slot, cache=cache)
            if not cache and result['cache_n']:
                raise RuntimeError('Unexpected reuse in the disabled arm')
            return result

        # Parent erases every slot. Preassign all six, so its LRU never evicts.
        client = SimpleNamespace(erase=api.erase, run=complete)
        super().__init__(client, template, len(SLOTS))
        self.resident.update(SLOTS)
        self.prefixes = prefixes

    def __call__(self, ctx, role, question, choices):
        def render(template, role, system, task):
            # First apply the original V2 dynamic budget and history truncation.
            prompt = ctx.render(template, role, system, task)
            head = template.split('SYSTEM_BLOCK', 1)[0]
            if not prompt.startswith(head + system):
                raise ValueError('Cannot locate the V2 system message')
            return head + self.prefixes[role] + prompt[len(head):]

        view = SimpleNamespace(turn=ctx.turn, skills=ctx.skills, render=render)
        return super().__call__(view, role, question, choices)


def indexed(requests):
    seen = Counter()
    for q in requests:
        t = q['turn']
        yield (t, seen[t]), q
        seen[t] += 1


def compare(off, on, matches, matched, examples):
    """Pair within one dialogue, then by user turn and request index."""
    a, b = dict(indexed(off['requests'])), dict(indexed(on['requests']))
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b:
            reason = 'only_on' if key in b else 'only_off'
        elif a[key]['sha256'] != b[key]['sha256']:
            reason = 'hash_mismatch'
        else:
            matches['same_hash'] += 1
            matches['same_output'] += int(a[key]['text'] == b[key]['text'])
            for arm, q in [('off', a[key]), ('on', b[key])]:
                matched[arm].update({k: q[k] for k in (
                    'input_n', 'cache_n', 'prompt_n', 'predicted_n',
                    'prompt_ms', 'predicted_ms', 'wall_ms', 'ttft_ms')})
            continue
        matches[reason] += 1
        if len(examples) < 10:
            examples.append(dict(case_id=off['case_id'], turn=key[0],
                                 index=key[1], reason=reason))


def run(api, dest, count=500):
    if not 1 <= count <= 500:
        raise ValueError('Use 1 to 500 TRACE dialogues')
    dest.mkdir(parents=True, exist_ok=True)
    template = api.template('SYSTEM_BLOCK', 'USER_BLOCK')
    limits = budgets()
    prefixes, domains = {}, {}
    for role in SLOTS:
        prefixes[role], domains[role] = domain_prefix(role)
        if length(prefixes[role]) + limits[role].prompt_tokens + 28 >= 8192:
            raise ValueError(f'Static prefix and V2 budget exceed the slot for {role}')
    cases = sample(SEED)[:count]
    city, router = City.load(), SkillRouter()
    targets = refs({c['supervision_id'] for c in cases})
    rng = random.Random(SEED)
    totals = {'off': Counter(), 'on': Counter()}
    matched = {'off': Counter(), 'on': Counter()}
    times = {'off': [], 'on': []}
    matches = Counter(same_hash=0, same_output=0, only_on=0, only_off=0, hash_mismatch=0)
    joint = Counter(both=0, neither=0, only_off=0, only_on=0)
    by_case, examples = {}, []
    with gzip.open(dest / 'trace.jsonl.gz', 'wt', encoding='utf8', compresslevel=2) as out:
        for index, case in enumerate(cases, 1):
            records, stats = {}, {}
            for arm in rng.sample(['off', 'on'], 2):
                verifier = PinnedVerifier(api, template, prefixes, arm == 'on')
                rec = simulate(city, case, router, limits, 'scoped', verifier)
                rec.update(mode=arm, requests=verifier.requests)
                records[arm] = rec
            # Reference material enters scoring only after both simulations.
            for arm, rec in records.items():
                evaluate(rec, targets[case['supervision_id']])
                out.write(dump(rec) + '\n')
                stats[arm] = summarize(rec)  # re-tokenizes and checks every prompt hash
                totals[arm].update(stats[arm])
                times[arm].extend(t['elapsed_ms'] for t in rec['turns'])
            compare(records['off'], records['on'], matches, matched, examples)
            a, b = stats['off']['session_strict'], stats['on']['session_strict']
            joint['both' if a and b else 'only_off' if a else 'only_on' if b else 'neither'] += 1
            # V2 paired() expects the baseline under shared and treatment under scoped.
            by_case[case['case_id']] = dict(shared=stats['off'], scoped=stats['on'])
            if index % 50 == 0 or index == count:
                out.flush()
                print('TRACE', index, '/', count, 'identical prompts', matches['same_hash'], flush=True)
    for arm, values in times.items():
        totals[arm].update(turn_p50_ms=median(values), turn_p95_ms=sorted(values)[int(.95 * len(values))])
    report = dict(seed=SEED, count=count, template=template, domains=domains, totals=totals,
                  strict_dialogues=joint, paired_on_vs_off=paired(by_case),
                  request_pairing=matches, matched_totals=matched, mismatch_examples=examples)
    write(dest / 'trace_summary.json', report)
    return report
