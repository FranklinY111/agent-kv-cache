"""Exploratory follow-up. Labels are actions, not product letters. See FOLLOWUP.md."""
from probe import (SEED, WEIGHTS, BINARY, HERE, serve, sha, manifest as original,
                   user, Path, os, time, argparse, json)
from audit import read_data

CONDITIONS=('available','fallback','keep','unspecified')
WORDS=('primary','backup','keep','ask')
RULES=('For each product suggest one action. If the requested version is in stock, answer primary. '
       'If sold out and the customer accepts the substitute, answer backup. '
       'If sold out and they refuse a substitute, answer keep. '
       'If sold out and they have not said, answer ask. Use lowercase words only.')

def samples():
    master=original()
    products=read_data('retail/db.json')['products']
    for group in range(12,24):
        in_stock,substitute,keep=master[3*group:3*group+3]
        ids=in_stock['pids']
        change=in_stock['changed']
        names=[products[i]['name'] for i in ids]
        assert len(set(names))==2
        for c in CONDITIONS:
            base=in_stock if c=='available' else substitute
            evidence=[]
            choices=[]
            for j,pid in enumerate(ids):
                table,request=base['evidence'][j].split('\nFirst choice: ')
                first,second=request[:-1].split('. If out of stock: ')
                lookup={options:stock for _,stock,options in (line.split(' | ') for line in table.splitlines()[2:])}
                assert lookup[second]=='yes'
                stock=lookup[first]
                assert (stock=='yes')==(c=='available' or j!=change)
                pref={'available':'I accept the substitute.', 'fallback':'I accept the substitute.',
                      'keep':'I refuse a substitute.', 'unspecified':'No preference stated.'}[c if j==change else 'available']
                evidence.append(f"{names[j]} | requested version: {'in stock' if stock=='yes' else 'sold out'} | substitute: in stock | {pref}")
                choices.append(WORDS[CONDITIONS.index(c)] if j==change else 'primary')
            yield dict(group=group,condition=c,changed=change,pids=ids,names=names,
                       evidence=evidence,gold=','.join(choices))

def manifest():
    rows=list(samples())
    assert len(rows)==48
    for a,b,c,d in (rows[i:i+4] for i in range(0,len(rows),4)):
        j=a['changed']
        assert len({q['evidence'][1-j] for q in (a,b,c,d)})==1
        assert len({q['evidence'][j].rsplit('|',1)[0] for q in (b,c,d)})==1
        assert len({q['gold'] for q in (a,b,c,d)})==4
    return rows

def ask(model,chat,n):
    import hashlib
    grammar=('root ::= word'+(' "," word' if n==2 else '')+
             '\nword ::= "primary" | "backup" | "keep" | "ask"')
    templ=model.request('/apply-template',dict(messages=chat,chat_template_kwargs={'enable_thinking':False}))['prompt']
    ids=model.request('/tokenize',dict(content=templ,add_special=True,parse_special=True))['tokens']
    start=time.perf_counter()
    ans=model.request('/completion',dict(prompt=ids,temperature=0,seed=SEED,n_predict=14,cache_prompt=False,grammar=grammar))
    t=ans['timings']
    decoded=ans['content'].split(',')
    assert len(decoded)==n and all(v in WORDS for v in decoded)
    assert t['prompt_n']==len(ids) and t.get('cache_n',0)==0
    return dict(value=ans['content'],input=len(ids),output=t['predicted_n'],eval_input=t['prompt_n'],
                cache=t.get('cache_n',0),ms=round(1000*(time.perf_counter()-start),2),
                prompt_hash=hashlib.sha256(templ.encode()).hexdigest())

def measure(model,names,info):
    m=[dict(role='system',content=RULES)]
    ctx='\n'.join(info)+'\n'
    q1,q2=[f"Action for {name}? One word." for name in names]
    joint=ask(model,m+[user(ctx+f"Actions for {names[0]} then {names[1]}? Separate the two words with a comma.")],2)
    r=m+[user(ctx+q1)]
    a=ask(model,r,1)
    b=ask(model,r+[dict(role='assistant',content=a['value']),user(q2)],1)
    fresh=ask(model,m+[user(ctx+q2)],1)
    slices=[ask(model,m+[user(doc+'\n'+q)],1) for doc,q in zip(info,(q1,q2))]
    return dict(joint=[joint],inline=[a,b],fresh=[a,fresh],slice=slices)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--exe',type=Path,default=Path(os.environ.get('LLAMA_SERVER',BINARY)))
    p.add_argument('--model',type=Path,default=Path(os.environ.get('PROBE_MODEL',WEIGHTS)))
    p.add_argument('--out',type=Path,default=HERE/'choices')
    p.add_argument('--threads',type=int,default=5)
    args=p.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    cases=manifest()
    meta=dict(seed=SEED,model=args.model.name,model_sha=sha(args.model),binary_sha=sha(args.exe),
              script_sha=sha(Path(__file__)),base_script_sha=sha(HERE/'probe.py'),
              threads=args.threads,device='cpu',samples=len(cases))
    if (out/'run.json').exists():
        assert meta==json.loads((out/'run.json').read_bytes()),'Change --out for a new configuration.'
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    records=out/'rows.jsonl'
    seen=set()
    if records.exists():
        seen={(r['group'],r['condition']) for r in map(json.loads,records.read_text(encoding='utf8').splitlines())}
    start=time.perf_counter()
    with serve(args.exe,args.model,out,args.threads) as model,records.open('a',encoding='utf8') as f:
        for i,case in enumerate(cases,1):
            if (case['group'],case['condition']) in seen:
                continue
            calls=measure(model,case['names'],case['evidence'])
            row={k:v for k,v in case.items() if k not in ('evidence','names')}
            row['calls']=calls
            f.write(json.dumps(row)+'\n')
            f.flush()
            if i%4==0 or i==1:
                print(i,len(cases),'elapsed',round(time.perf_counter()-start,1),'s',flush=True)
if __name__=='__main__':
    main()
