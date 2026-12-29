"""Reproducible episode-level sampling. No generation or network access."""
from pathlib import Path
from collections import defaultdict,Counter
import json,random,hashlib,os
import re

DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
WF=ROOT/'outputs'/'TRACE_Cockpit_Workflow_v1'
OUT=DIR/'results'
MODEL=ROOT/'CockpitAgent'/'trace_pilot'/'models'/'Qwen3-1.7B-Q4_K_M.gguf'
EXE=Path(os.environ.get('LLAMA_SERVER',Path.home()/'Desktop/car-bench-main/external/minicpm-v4.7/b11719/llama-server.exe'))
DATA=WF/'dataset'
SPLIT_SEED=20261219
SEEDS=[314159,271828,161803]
def dump(o):
    return json.dumps(o,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def write(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def lines(p):
    with p.open(encoding='utf8') as f:
        yield from (json.loads(l) for l in f if l.strip())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

registry=json.loads((WF/'skills_index.json').read_bytes())
SKILLS={}
HEAD={}
LINKS={}
TOOLS={i['function']['name']:i for i in json.loads((WF/'tools.json').read_bytes())}
for r in registry['skills']:
    name=r['name']
    path=WF/r['path']
    assert sha(path)==r['sha256'], name
    body=path.read_text(encoding='utf8')
    header=body.split('\n---',1)[0]+'\n---\n'
    assert 'name: '+name+'\n' in header
    names=re.findall(r'(?m)^\s*- ([a-zA-Z_0-9]+)\s*$',header)
    if not names:
        names=[i.strip() for i in re.search(r'(?m)^compatibility: (.+)$',header)[1].split(',')]
    assert set(names)<=TOOLS.keys(), (name,names)
    SKILLS[name]=body
    HEAD[name]=header
    LINKS[name]=names
assert len(TOOLS)==70 and len(SKILLS)==30
def groups():
    g=defaultdict(list)
    for row in lines(DATA/'harness_cases.jsonl'):
        g[row['supervision_id']].append(row)
    assert len(g)==1000 and all(len(v)==5 for v in g.values())
    return g
def split():
    ids=sorted(groups())
    random.Random(SPLIT_SEED).shuffle(ids)
    return ids[:300],ids[300:]
def sample(seed):
    g=groups()
    dev,pool=split()
    rng=random.Random(seed)
    cases=[rng.choice(g[i]) for i in rng.sample(pool,500)]
    assert len({r['supervision_id'] for r in cases}-set(dev))==500
    return cases
def refs(allowed):
    return {row['task_id']:row for row in lines(DATA/'supervision_1000.jsonl') if row['task_id'] in allowed}
def dev_stats():
    dev=refs(set(split()[0]))
    trans=defaultdict(Counter)
    count=Counter()
    for r in dev.values():
        ts=[tuple(sorted(t['skills'])) for t in r['turns']]
        for k,t in enumerate(ts):
            count.update(set(t))
            if k+1<len(ts): trans[t][ts[k+1]]+=1
            else: trans[t][()]+=1
    return count,trans
if __name__=='__main__':
    dev,pool=split()
    write(OUT/'split.json',dict(split_seed=SPLIT_SEED,dev=dev,pool=pool,
        hashes={p:sha(DATA/p) for p in ['dialogues_codex_5000.json','harness_cases.jsonl','supervision_1000.jsonl']},
        skill_revision=registry['revision'], model_sha256=sha(MODEL), tools_sha256=sha(WF/'tools.json')))
    for seed in SEEDS:
        cases=sample(seed)
        write(OUT/str(seed)/'manifest.json',dict(seed=seed,ordered_case_ids=[r['case_id'] for r in cases]))
        print(seed,len(cases),sum(len(r['user_turns']) for r in cases))
    write(OUT/'bindings.json',LINKS)
    print('tools declared',len(set().union(*LINKS.values())))
