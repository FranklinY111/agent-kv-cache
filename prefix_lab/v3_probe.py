"""Reproduce any cache-dependent greedy answer flips, on the original inputs."""
from collections import Counter
from pathlib import Path
import gzip
import json
import sys

from data import write, dump
from native import server
from ordering import TOKENIZER


def divergent(dest):
    with gzip.open(dest/'trace.jsonl.gz','rt',encoding='utf8') as f:
        rows = map(json.loads,f)
        for left,right in zip(rows,rows,strict=True):
            if left['mode']=='on':
                left,right=right,left
            for i,(a,b) in enumerate(zip(left['requests'],right['requests'])):
                if a['sha256']==b['sha256'] and a['text']!=b['text']:
                    prior = [q for q in right['requests'][:i] if q['role']==b['role']]
                    yield left['case_id'], a, b, prior


def run(api,dest):
    rows=[]
    for case,a,b,prior in divergent(dest):
        slot=b['slot']
        def replay(req,cache=True):
            ids=TOKENIZER.encode(req['prompt'],add_special_tokens=False).ids
            grammar='root ::= '+' | '.join(map(dump,req['choices']))
            q=api.run(ids,grammar,n=12,slot=slot,cache=cache)
            assert q['sha256']==req['sha256']
            return q
        api.erase(slot)
        cold=replay(b)
        assert not cold['cache_n']
        api.erase(slot)
        for p in prior:
            replay(p)
        warm=replay(b)
        assert warm['cache_n']==b['cache_n']
        rows.append(dict(case=case,role=b['role'],turn=b['turn'],off=a['text'],on=b['text'],
                         cold=cold,warm=warm))
        if len(rows)%5==0:
            print('probe',len(rows),flush=True)
    counts=Counter(n=len(rows))
    for r in rows:
        counts.update(cold_matches_off=int(r['cold']['text']==r['off']),
                      warm_matches_on=int(r['warm']['text']==r['on']),
                      repeat_flip=int(r['warm']['text']!=r['cold']['text']))
    print(counts)
    write(dest/'flip_probe.json',dict(counts=counts,rows=rows))


if __name__=='__main__':
    directory=Path(sys.argv[1])
    log=directory/'probe'
    log.mkdir(exist_ok=False)
    with server(log,slots=6,metrics=True) as client:
        run(client,directory)
