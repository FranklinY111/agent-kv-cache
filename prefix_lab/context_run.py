"""Closed-loop agent context experiment on independent simulator worlds."""
import argparse
from collections import Counter
import gzip
import json
import random
from pathlib import Path
import sys
import time
from data import WF, OUT, groups, split, write, dump, refs, sample
from agent_context import Context, NeedInput, budgets, CONFIG
from skill_router import SkillRouter
from cockpit_actions import Actions

sys.path.insert(0, str(WF))
from harness_runner import City, Episode, normalized_tool_call, reference_checks, TOOL_CATALOG


def smoke():
    case = groups()[split()[0][0]][0]
    world = Episode(City.load(), case)
    step = world.execute(normalized_tool_call({'name': 'get_climate_settings'}, 0), 'call_0')
    assert step['ok'] and 'fan_level' in step['receipt']['result']
    write(OUT / 'context_smoke.json', step)


def simulate(city, case, router, limits, mode, decide=None):
    world = Episode(city, case)
    ctx = Context(limits, shared=mode == 'shared')
    turns = []

    def execute(skill, name, kwargs):
        i = len(world.steps)
        step = world.execute(normalized_tool_call({'name': name, 'kwargs': kwargs}, i), f'call_{i}')
        step['skill'] = skill
        if not step['ok']:
            raise NeedInput('工具错误 ' + name)
        return step['receipt']['result']

    for user in case['user_turns']:
        t0 = time.perf_counter()
        offset = len(world.steps)
        skills, similarity = router.route(user)
        ctx.begin(user, skills)
        action = Actions(ctx, router, execute, decide, world.public_context()['clock'])
        error = None
        try:
            action.run(skills)
        except NeedInput as problem:
            error = str(problem)
        elapsed = 1000 * (time.perf_counter() - t0)
        turns.append(dict(user=user, skills=skills, similarity=similarity, parts=ctx.parts,
                          imports=ctx.imports, steps=world.steps[offset:], error=error,
                          elapsed_ms=elapsed, state_after=world.world.snapshot()))
    return dict(case_id=case['case_id'], mode=mode, turns=turns, completed=True,
                final_state=world.world.snapshot(), tool_trace=world.steps)


def writes(steps, field):
    return Counter((a['name'], json.dumps(a[field], sort_keys=True)) for a in steps
                   if a.get('ok', True) and TOOL_CATALOG[a['name']]['kind'] == 'write')


def evaluate(record, gold):
    checks = reference_checks(record, gold)
    for turn, truth, check in zip(record['turns'], gold['turns'], checks['turns'], strict=True):
        steps, target = turn['steps'], truth['calls']
        check.update(extra_writes=sum((writes(steps, 'arguments') - writes(target, 'kwargs')).values()),
                     skills_match=list(turn['skills']) == truth['skills'],
                     first_name=bool(steps) and steps[0]['name'] == target[0]['name'],
                     names=[s['name'] for s in steps] == [s['name'] for s in target],
                     strict=not turn['error'] and check['all_tools_succeeded'] and check['exact_tool_sequence']
                            and check['reference_state_match'])
        turn['score'] = check
    record['checks'] = {k: v for k, v in checks.items() if k != 'turns'}
    del record['tool_trace'], record['final_state']
    return record


def devcheck():
    dev = split()[0]
    cases, gold = groups(), refs(set(dev))
    router, city, limits = SkillRouter(), City.load(), budgets()
    counts = Counter()
    with (OUT / 'context_dev.jsonl').open('w', encoding='utf8') as f:
        for case in (item for key in dev for item in cases[key]):
            key = case['supervision_id']
            result = evaluate(simulate(city, case, router, limits, 'rules'), gold[key])
            for t, truth in zip(result['turns'], gold[key]['turns']):
                counts.update(turns=1, **t['score'])
                if not t['score']['strict']:
                    observed = [(a['name'], a['arguments']) for a in t['steps']]
                    expected = [(a['name'], a['kwargs']) for a in truth['calls']]
                    f.write(dump([t['user'], t['error'], t['parts'], observed, expected, t['score']]) + '\n')
    print(counts)
    write(OUT / 'context_dev.json', counts)


def experiment(args):
    from context_model import Verifier
    from native import server
    dest = args.out or OUT / str(args.seed) / 'context_v2'
    limits = budgets(args.config)
    if args.pilot:
        ids = split()[0][:20]
        corpus = groups()
        cases = [corpus[k][i % 5] for i, k in enumerate(ids)]
    else:
        cases = sample(args.seed)
    router, city = SkillRouter(), City.load()
    dest.mkdir(exist_ok=False, parents=True)
    rng = random.Random(args.seed)
    order = ['shared', 'scoped', 'rules']
    start = time.perf_counter()
    with server(dest, slots=2) as api, gzip.open(dest / 'traces.jsonl.gz', 'wt', encoding='utf8', compresslevel=2) as f:
        template = api.template('SYSTEM_BLOCK', 'USER_BLOCK')
        write(dest / 'config.json', dict(seed=args.seed, pilot=args.pilot, slots=2, template=template,
                                         budgets={k: vars(v) for k, v in limits.items()},
                                         ids=[case['case_id'] for case in cases]))
        for i, case in enumerate(cases):
            rng.shuffle(order)
            for mode in order:
                verifier = None if mode == 'rules' else Verifier(api, template, 2)
                result = simulate(city, case, router, limits, mode, verifier)
                result['requests'] = verifier.requests if verifier else []
                f.write(dump(result) + '\n')
            f.flush()
            if i % 50 == 0 or i + 1 == len(cases):
                print(i+1, round(time.perf_counter() - start, 1), 's', flush=True)
    from context_score import score
    score(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seed', type=int, default=314159)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dev', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    elif args.dev:
        devcheck()
    else:
        experiment(args)
