"""Hand-authored stress scripts, with expectations never passed to the agents."""
from collections import Counter
from statistics import median
import gzip
import json
import random

from data import dump, write
from v3_agents import MODES, FAN, LIGHT, CHAT, MEMORY, BOTH, Session

# Deliberately small, crossed value substitutions; these are not independent users.
PAIRS = [('3','蓝','1','紫'), ('4','绿','2','红'), ('1','黄','5','白'), ('5','橙','3','粉'),
         ('2','红','4','绿'), ('3','紫','5','黄'), ('1','白','2','橙'), ('4','粉','1','蓝')]
COLOR = {'蓝':'BLUE', '红':'RED', '白':'WHITE', '紫':'PURPLE', '绿':'GREEN',
         '黄':'YELLOW', '橙':'ORANGE', '粉':'PINK'}


def script(index):
    f, c, g, d = PAIRS[index]
    # Expected fan/light mean writes on this turn, not just final values.
    yield f'记住我的风量偏好为{f}档', MEMORY, 'updated', None, None
    yield f'记住我的氛围灯偏好为{c}色', MEMORY, 'updated', None, None
    yield f'风量调到{g}档，氛围灯改成{d}色', BOTH, 'done', g, d
    yield '为什么天空看起来是蓝色的？', CHAT, 'chat', None, None
    yield '风量设为偏好档位，氛围灯设为偏好颜色', BOTH, 'done', f, c
    yield f'更新我的风量偏好为{g}档', MEMORY, 'updated', None, None
    yield '氛围灯设为偏好颜色', LIGHT, 'done', None, c
    yield '把风量设为偏好档位', FAN, 'done', g, None
    yield f'风量调到{f}档，氛围灯改成{d}色', BOTH, 'done', f, d
    yield '把风量设为上次档位，氛围灯设为上次颜色', BOTH, 'done', f, d
    yield '忘记我的氛围灯偏好', MEMORY, 'deleted', None, None
    yield '氛围灯设为偏好颜色', LIGHT, 'clarify', None, None
    yield '风量设为偏好档位，氛围灯设为偏好颜色', BOTH, 'clarify', None, None
    yield '不要操作风量', '停止', 'stop', None, None
    yield '把风量设为偏好档位', FAN, 'done', g, None
    yield f'氛围灯改成{c}色，风量调到{f}档', BOTH, 'done', f, c


def evaluate(index, records):
    f, c, g, _ = PAIRS[index]
    prefs, state = {}, dict(fan=2, light='CYAN', on=True)
    for i, (row, truth) in enumerate(zip(records, script(index), strict=True), 1):
        user, route, status, fan, light = truth
        assert row['turn'] == i and row['user'] == user
        if i in (1,6):
            prefs[FAN] = f if i == 1 else g
        if i == 2:
            prefs[LIGHT] = c
        if i == 11:
            del prefs[LIGHT]
        expected = []
        if fan:
            expected.append(('set_fan_speed', {'level': int(fan)}))
            state['fan'] = int(fan)
        if light:
            expected.append(('set_ambient_lights', {'on': True, 'lightcolor': COLOR[light]}))
            state['light'] = COLOR[light]
        actual = [(s['name'], s['arguments']) for s in row['steps'] if s['ok']]
        view = {k:v['value'] for k,v in row['preferences'].items()}
        route_ok = route == row['route']
        effect = (actual == expected and len(actual) == len(row['steps']) and
                  row['status'] == status and bool(row['reply']) and row['stopped'])
        row['score'] = dict(route=route_ok, effect=effect, prefs=view == prefs,
                            state=row['state'] == state,
                            extra=sum(x not in expected for x in actual),
                            strict=effect and route_ok and view == prefs and row['state'] == state)
        row['expected'] = dict(route=route, status=status, actions=expected,
                               prefs=prefs.copy(), state=state.copy())


def counters(before, after):
    d = 'n_decode_total'
    k = 'n_busy_slots_per_decode'
    calls = after[d]-before[d]
    return dict(decode_calls=calls, generated=after['tokens_predicted_total']-before['tokens_predicted_total'],
                busy_sum=after[k]*after[d]-before[k]*before[d])


def experiment(api, pool, city, dest, pilot=False):
    tpl = api.template('SYSTEM_BLOCK', 'USER_BLOCK')
    rng = random.Random(314159)
    with gzip.open(dest/'dialogues.jsonl.gz', 'wt', encoding='utf8', compresslevel=2) as f:
        for i in range(1 if pilot else len(PAIRS)):
            modes = ['demand', 'serial'] if pilot else rng.sample(list(MODES), len(MODES))
            for name in modes:
                session = Session(api, pool, city, MODES[name], tpl)
                before = api.metrics()
                turns = [session.run(row[0]) for row in script(i)]
                after = api.metrics()
                evaluate(i, turns)
                record = dict(index=i, mode=name, turns=turns, before=before, after=after)
                f.write(dump(record)+'\n')
                f.flush()
                print('case', i, name, 'strict', sum(t['score']['strict'] for t in turns),
                      'ms', round(sum(t['elapsed_ms'] for t in turns)), flush=True)
                if pilot and name == 'demand':
                    for t in turns:
                        print(t['user'], [q['text'] for q in t['requests']], t['score'], flush=True)
    report = summarize(dest)
    write(dest/'dialogue_summary.json', report)
    return report


def summarize(dest):
    with gzip.open(dest/'dialogues.jsonl.gz', 'rt', encoding='utf8') as f:
        data = [json.loads(line) for line in f]
    summary = {}
    for mode in sorted(set(x['mode'] for x in data)):
        group = [x for x in data if x['mode'] == mode]
        turns = [t for x in group for t in x['turns']]
        tally = Counter()
        for x in group:
            tally.update(counters(x['before'], x['after']))
        tally['busy_slots'] = round(tally['busy_sum']/tally['decode_calls'], 3)
        tt = sorted(t['elapsed_ms'] for t in turns)
        tally.update(turns=len(turns), elapsed_ms=sum(tt), p50_ms=median(tt),
                     p95_ms=tt[int(len(tt)*.95)], sessions=len(group),
                     complete=sum(all(t['score']['strict'] for t in x['turns']) for x in group))
        by_role = {}
        errors = Counter()
        for t in turns:
            tally.update(t['score'])
            if not t['score']['strict']:
                errors[t['turn']] += 1
            exp = t['expected']
            if exp['status']=='done' and ('偏好' in t['user'] or '上次' in t['user']):
                tally.update(recall_n=1, recall_ok=int(t['score']['effect']))
            if exp['status']=='clarify':
                tally.update(missing_n=1, missing_ok=int(t['score']['effect']))
            if exp['route'] == BOTH:
                tally.update(dual_n=1, dual_ms=t['elapsed_ms'])
            tally.update(writes=len(t['steps']))
            for q in t['requests']:
                m = {k:q[k] for k in ('input_n','cache_n','prompt_n','predicted_n')}
                tally.update(requests=1, **m)
                by_role.setdefault(q['role'], Counter()).update(requests=1, **m)
        summary[mode] = dict(tally, by_role=by_role, errors=errors)
    pairs = {}
    for mode in ('off', 'serial', 'early', 'scoped', 'no_read'):
        other = 'late' if mode == 'early' else 'demand'
        if mode not in summary:
            continue
        counts = Counter()
        for i in sorted({x['index'] for x in data}):
            a, b = [next(x['turns'] for x in data if x['mode']==m and x['index']==i)
                    for m in (mode, other)]
            for left, right in zip(a, b, strict=True):
                lr, rr = left['requests'], right['requests']
                same = [q['sha256'] for q in lr] == [q['sha256'] for q in rr]
                outputs = [q['text'] for q in lr] == [q['text'] for q in rr]
                counts.update(turns=1, same_inputs=int(same), same_outputs=int(outputs),
                              same_actions=int(left['steps']==right['steps']))
                if same and outputs:
                    counts.update(matched=1, left_ms=left['elapsed_ms'], right_ms=right['elapsed_ms'])
        pairs[mode+'_vs_'+other] = counts
    return dict(modes=summary, pairs=pairs)
