"""Paired, episode-randomized, real llama.cpp inference on 500 conversations.
Provides a tool-name sequence probe, without kwargs or simulated execution.
The input contains only the user's requests so far and retrieved static metadata.
"""
import argparse,random,time,contextlib,gzip
from data import SEEDS,OUT,TOOLS,HEAD,dev_stats,sample,lines,dump,write
from retrieve import D
from probe import S,gloss,parse,prompt_user,grammar
from native import server
from ordering import order_skills,TOKENIZER

TOOLMAP={f'{i:02d}':name for i,name in enumerate(TOOLS,1)}
CATALOG='\n'.join(k+' '+v for k,v in TOOLMAP.items())+'\n'
META={s:'执行域 '+D[s]+'\n'+h for s,h in HEAD.items()}
SYS=('你是车载助手。结合前文，只为本轮请求规划全部必要工具，包含前置查询。'
     '按执行顺序输出两位数工具编号，用英文逗号分隔，可重复。工具均可选。技能说明的排列不表示执行先后。\n工具清单\n'+CATALOG+'相关技能\n')
RERANK='根据最后一个用户请求选择最合适的一组座舱技能，尽可能覆盖每项需求。只答一个选项字母。'
SHORT={s:g for s,g in zip(S.values(),gloss)}
def compare(seed,modes):
    folder=OUT/str(seed)
    rng=random.Random(seed+7)
    cases=sample(seed)
    retrieval={(r['id'],r['turn']):r for r in lines(folder/'retrieval.jsonl')}
    freq,trans=dev_stats()
    dest=folder/('paired_'+'_'.join(modes))
    dest.mkdir(exist_ok=True,parents=True)
    with server(dest) as api, (dest/'responses.jsonl').open('w',encoding='utf8') as f, \
            gzip.open(dest/'inputs.jsonl.gz','wt',encoding='utf8',compresslevel=1) as archive:
        tmpl=api.template('SYSTEM_BLOCK','USER_BLOCK')
        write(dest/'config.json',dict(template=tmpl,map=TOOLMAP,system=SYS,format=grammar(TOOLMAP),seed=seed,modes=modes))
        # Verify the local renderer/tokenizer against this exact build on each distinct arm at startup.
        for mode in modes:api.run(api.tokens(tmpl),grammar(TOOLMAP),n=3)
        start=time.perf_counter()
        for i,c in enumerate(cases):
            arms=list(modes)
            rng.shuffle(arms)
            for pos,mode in enumerate(arms):
                api.erase()
                prev=[]
                for t in range(len(c['user_turns'])):
                    tick=time.perf_counter()
                    row=retrieval[c['case_id'],t]
                    usr=prompt_user(c,t)
                    if mode=='rerank':
                        options={k:v for k,v in zip('ABC',row['candidates'])}
                        sys=RERANK+'\n'+'\n'.join(k+' '+ '、'.join(SHORT[s] for s in v) for k,v in options.items())
                        order=[]
                        gram='root ::= '+' | '.join('"'+k+'"' for k in options)
                        limit=2
                    else:
                        names=tuple(sorted(row['soft']))
                        order=order_skills(mode,prev,names,freq,trans,META)
                        assert sorted(order)==list(names)
                        sys=SYS+''.join(META[s] for s in order)
                        gram=grammar(TOOLMAP)
                        limit=32
                    prompt=tmpl.replace('SYSTEM_BLOCK',sys).replace('USER_BLOCK',usr)
                    ids=TOKENIZER.encode(prompt,add_special_tokens=False).ids
                    prep=(time.perf_counter()-tick)*1000
                    if i==0:
                        assert prompt==api.template(sys,usr)
                        assert ids==api.tokens(prompt)
                    r=api.run(ids,gram,n=limit)
                    assert t!=0 or r['cache_n']==0
                    prev=order
                    result=options.get(r['text'],[]) if mode=='rerank' else parse(r['text'],TOOLMAP)
                    r.update(id=c['case_id'],turn=t,mode=mode,position=pos,output=result,order=order,prep_ms=prep,
                        truncated=mode!='rerank' and (r['text'].endswith(',') or r['predicted_n']>=limit))
                    f.write(dump(r)+'\n')
                    archive.write(dump([c['case_id'],mode,t,ids])+'\n')
            f.flush()
            if i%25==0 or i==499:print(seed,arms,i+1,round(time.perf_counter()-start,2),flush=True)
    assert sum(1 for _ in lines(dest/'responses.jsonl'))==len(modes)*sum(len(c['user_turns']) for c in cases)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=SEEDS[0])
    p.add_argument('modes',nargs='+',choices=['rerank','alpha','frequency','sticky','joint'])
    a=p.parse_args()
    compare(a.seed,a.modes)
