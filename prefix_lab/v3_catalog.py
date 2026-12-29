"""Count the TRACE catalogs and measure prefill on one isolated llama.cpp slot."""
import csv
from pathlib import Path
import random
from statistics import median

from data import HEAD, LINKS, SKILLS, TOOLS, dump, write
from ordering import TOKENIZER, length
from retrieve import D

SEED = 314159
REPEATS = 5
GENERATE = 8
CHOICES = ('主驾', '副驾')
GRAMMAR = 'root ::= ' + ' | '.join(map(dump, CHOICES))
STAGES = ('cold', 'warm')
TASK = '把主驾空调调到{}度。请只回答目标温区，选主驾或副驾。'


def render(template, source, skills, tools, temp):
    descriptions = '\n'.join(source[s] for s in skills)
    schemas = dump([TOOLS[t] for t in tools])
    system = f'你负责识别温区，不执行动作。\n技能资料\n{descriptions}\n工具定义\n{schemas}'
    return template.replace('SYSTEM_BLOCK', system).replace('USER_BLOCK', TASK.format(temp))


def profiles(template):
    """Standalone token lengths and exact composed lengths are intentionally separate."""
    rows = []
    for role in sorted(set(D.values())):
        skills = sorted(s for s in D if D[s] == role)
        tools = sorted({t for s in skills for t in LINKS[s]})
        rows.append(dict(role=role, skills=len(skills), tools=len(tools),
                         header_tokens=length('\n'.join(HEAD[s] for s in skills)),
                         full_tokens=length('\n'.join(SKILLS[s] for s in skills)),
                         schema_tokens=length(dump([TOOLS[t] for t in tools])),
                         header_prompt_n=length(render(template, HEAD, skills, tools, 23)),
                         full_prompt_n=length(render(template, SKILLS, skills, tools, 23))))
    return rows


def plan(template):
    # Nested prefixes. Include the requested function first, then its dependencies,
    # then the remaining climate tools, then tools from other domains.
    target = 'climate-temperature'
    skills = [target] + sorted(s for s in D if s != target and D[s] == D[target])
    tools = list(dict.fromkeys(['set_climate_temperature'] +
                               [t for s in skills for t in LINKS[s]] + sorted(TOOLS)))
    fixed = len(LINKS[target])
    cells = [('header', n, fixed) for n in (0, 1, 2, 4, 8)]
    cells += [('header', 1, n) for n in (0, 1, 4, 8, 15, 32, 48, 64, len(TOOLS))]
    cells += [('full', n, fixed) for n in (1, 2, 4, 8)]
    for scope, ns, nt in cells:
        source = HEAD if scope == 'header' else SKILLS
        ids = [TOKENIZER.encode(render(template, source, skills[:ns], tools[:nt], temp),
                                add_special_tokens=False).ids for temp in (23, 24)]
        common = next(i for i, (a, b) in enumerate(zip(*ids)) if a != b)
        if len(ids[0]) != len(ids[1]) or ids[0][common+1:] != ids[1][common+1:]:
            raise ValueError('Paired prompts must differ by just one temperature token')
        fits = len(ids[0]) + GENERATE + 16 < 8192  # native.Client.run admission rule
        yield dict(scope=scope, skills=ns, tools=nt, skill_ids=skills[:ns], tool_ids=tools[:nt],
                   input_n=len(ids[0]), common_n=common, status='fit' if fits else 'overflow'), ids


def run(api, dest: Path):
    """Use an idle slot 0. Save one CSV row per inference and a JSON summary."""
    template = api.template('SYSTEM_BLOCK', 'USER_BLOCK')
    cells = list(plan(template))
    rows = []
    rng = random.Random(SEED)
    for repeat in range(REPEATS):
        order = [i for i, (cell, _) in enumerate(cells) if cell['status'] == 'fit']
        rng.shuffle(order)
        for i in order:
            cell, pair = cells[i]
            api.erase(0)
            for stage, ids in zip(STAGES, pair, strict=True):
                reply = api.run(ids, GRAMMAR, n=GENERATE, slot=0, cache=True)
                if reply['text'] not in CHOICES or reply['input_n'] != len(ids):
                    raise RuntimeError(reply)
                if reply['prompt_n'] + reply['cache_n'] != len(ids):
                    raise RuntimeError(reply)
                if not 0 <= reply['cache_n'] <= (0 if stage == 'cold' else cell['common_n']):
                    raise RuntimeError(reply)
                rows.append(dict(cell=i, repeat=repeat, scope=cell['scope'], skills=cell['skills'],
                                 tools=cell['tools'], stage=stage, correct=reply['text'] == '主驾',
                                 **reply))
    api.erase(0)
    with (dest / 'catalog.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for i, (cell, _) in enumerate(cells):
        cell['cell'] = i
        if cell['status'] != 'fit':
            continue
        for stage in STAGES:
            group = [r for r in rows if r['cell'] == i and r['stage'] == stage]
            cell[stage] = {k: median(r[k] for r in group)
                           for k in ('prompt_n', 'cache_n', 'prompt_ms', 'ttft_ms', 'wall_ms')}
            cell[stage].update(correct=sum(r['correct'] for r in group), calls=len(group))
    result = dict(seed=SEED, repeats=REPEATS, template=template, slot=0, slot_tokens=8192,
                  generate=GENERATE, guard=16, tasks=[TASK.format(t) for t in (23, 24)],
                  summary='median over repeats, except correct and calls are counts',
                  scope='header = skill YAML header including tool names, full = entire skill file. '
                        'Tools count separately supplied full schemas. No tool execution. '
                        'Role profiles are offline token counts using the same diagnostic prompt.',
                  profiles=profiles(template), cells=[cell for cell, _ in cells])
    write(dest / 'catalog.json', result)
    return result
