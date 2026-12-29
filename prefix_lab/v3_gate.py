"""Paired follow-up on the same scripted interactions: only gate Memory inference."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import gzip
import random
import sys

from context_run import City
from native import server
from data import write,dump
from v3_agents import Mode, Session, MEMORY
from v3_cases import script, evaluate, PAIRS


def run(api, pool, dest):
    city = City.load()
    template = api.template('SYSTEM_BLOCK','USER_BLOCK')
    rng = random.Random(314159)
    totals = {k:Counter() for k in ['each','selective']}
    paired = Counter()
    with gzip.open(dest/'gate.jsonl.gz','wt',encoding='utf8') as f:
        for i in range(len(PAIRS)):
            runs = {}
            for k in rng.sample(['each','selective'],2):
                s = Session(api,pool,city,Mode(selective=k=='selective'),template)
                turns = [s.run(user) for user,*_ in script(i)]
                evaluate(i,turns)
                for t in turns:
                    counts = totals[k]
                    counts.update(t['score'])
                    counts.update(turns=1, elapsed_ms=t['elapsed_ms'], requests=len(t['requests']))
                    for q in t['requests']:
                        counts.update(memory_calls=int(q['role']==MEMORY),input_n=q['input_n'],
                                      prompt_n=q['prompt_n'],predicted_n=q['predicted_n'])
                f.write(dump(dict(index=i,mode=k,turns=turns))+'\n')
                f.flush()
                runs[k]=turns
            for a,b in zip(runs['each'],runs['selective'],strict=True):
                paired.update(same_actions=int(a['steps']==b['steps']),
                              same_route=int(a['route']==b['route']))
            paired.update(selective_faster=int(sum(t['elapsed_ms'] for t in runs['each']) >
                                                sum(t['elapsed_ms'] for t in runs['selective'])))
            print('gate', i, paired, flush=True)
    write(dest/'gate.json',dict(totals=totals, paired=paired))


if __name__=='__main__':
    dest=Path(sys.argv[1])
    folder=dest/'gate'
    folder.mkdir(exist_ok=False)
    with server(folder,slots=6,metrics=True) as api, ThreadPoolExecutor(max_workers=4) as pool:
        run(api,pool,dest)
