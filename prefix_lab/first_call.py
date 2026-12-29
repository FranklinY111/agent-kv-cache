"""Focused recovery check after the ID-list failure. No argument or execution claims."""
import time,statistics,argparse
from data import OUT,SEEDS,LINKS,TOOLS,lines,write,sample,dump,refs
from probe import S,gloss,prompt_user
from native import server
from ordering import TOKENIZER
from retrieve import D
from collections import Counter
labels={s:g for s,g in zip(S.values(),gloss)}
def run(seed):
    f=OUT/str(seed)
    root=f/'first_call'
    root.mkdir(exist_ok=True)
    rag={(r['id'],r['turn']):r['top5'] for r in lines(f/'retrieval.jsonl')}
    cases=sample(seed)
    begin=time.perf_counter()
    with server(root) as api,(root/'responses.jsonl').open('w',encoding='utf8') as stream:
        tmpl=api.template('SYSTEM_BLOCK','USER_BLOCK')
        write(root/'config.json',dict(template=tmpl,seed=seed,menu='top5 TRACE tool-name union',
              selection='single function name or ASK',includes_kwargs=False))
        for i,c in enumerate(cases):
            api.erase()
            for t in range(len(c['user_turns'])):
                turn=c['case_id'],t
                tools=sorted({x for s in rag[turn] for x in LINKS[s]})
                names=tools+['ASK']
                sys=('你是车载助手。理解用户最后一句的需求，只输出应当首先调用的一个函数的原始英文名称。'
                     '先查询必要信息再操作。若没有可用函数，回答 ASK。下面按技能列出可能的工具。\n')
                sys+='\n'.join(D[s]+' / '+labels[s]+' '+s+' → '+', '.join(LINKS[s]) for s in sorted(rag[turn]))
                user=prompt_user(c,t)+'\n请只写第一个函数名。'
                prompt=tmpl.replace('SYSTEM_BLOCK',sys).replace('USER_BLOCK',user)
                ids=TOKENIZER.encode(prompt,add_special_tokens=False).ids
                if i==0:assert ids==api.tokens(api.template(sys,user))
                gram='root ::= '+' | '.join('"'+k+'"' for k in names)
                result=api.run(ids,gram,n=24)
                if t==0:assert not result['cache_n']
                result.update(id=c['case_id'],turn=t,candidates=tools)
                stream.write(dump(result)+'\n')
            stream.flush()
            if i%100==0:print(i,round(time.perf_counter()-begin,2),flush=True)
    score(seed)
def score(seed):
    directory=OUT/str(seed)/'first_call'
    cases=sample(seed)
    data=refs({r['supervision_id'] for r in cases})
    gold={(c['case_id'],n):[v['name'] for v in t['calls']] for c in cases
          for n,t in enumerate(data[c['supervision_id']]['turns'])}
    rows=list(lines(directory/'responses.jsonl'))
    assert len(rows)==len(gold) and {(r['id'],r['turn']) for r in rows}==gold.keys()
    out=Counter()
    for r in rows:
        target=gold[r['id'],r['turn']]
        out.update(n=1,first=int(r['text']==target[0]),any_in_turn=int(r['text'] in target),
                   possible=int(target[0] in r['candidates']),asked=int(r['text']=='ASK'),
                   invalid=int(r['text'] not in r['candidates']+['ASK']),menu_sum=len(r['candidates']))
    print(out)
    write(directory/'scores.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=SEEDS[0])
    run(p.parse_args().seed)
