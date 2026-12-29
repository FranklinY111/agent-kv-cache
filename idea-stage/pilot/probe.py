"""Controlled, one-shot catalogue reading probe. Not an agent leaderboard run."""
from audit import HERE, read_data
from pathlib import Path
import argparse, json, http.client, hashlib, os, random, socket, subprocess, time
from contextlib import contextmanager

SEED = 20261226
MODES = ('joint','inline','fresh','slice')
CONDITIONS = ('available','fallback','keep')
WEIGHTS = HERE.parents[1]/'CockpitAgent/trace_pilot/models/Qwen3-1.7B-Q4_K_M.gguf'
BINARY = Path.home()/'Desktop/car-bench-main/external/minicpm-v4.7/b11719/llama-server.exe'
MODEL_HASH='b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897'
SYSTEM = ('Match each request to its own product table. Match ALL option values exactly. '
          'Use the first choice if in stock (yes). Only if not in stock (no), follow the stated fallback. '
          'X means keep the current item. The first column is the letter code. Output only the requested code(s).')

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def render_variant(record):
    return ', '.join(str(v) for v in record['options'].values())

def samples():
    rng=random.Random(SEED)
    products=read_data('retail/db.json')['products']
    goods=[]
    for key,prod in sorted(products.items()):
        rows=list(prod['variants'].values())
        assert len({render_variant(v) for v in rows})==len(rows) and len(rows)<=20
        assert len({tuple(v['options']) for v in rows})==1
        if 2<=sum(v['available'] for v in rows)<len(rows):
            goods.append(key)
    rng.shuffle(goods)
    assert len(goods)>=48
    for i in range(24):
        changed=rng.randrange(2)
        parts=[]
        for j in range(2):
            pid=goods[i*2+j]
            p=products[pid]
            vs=list(p['variants'].values())
            rng.shuffle(vs)
            variants={chr(65+k):v for k,v in enumerate(vs)}
            yes=[k for k,v in variants.items() if v['available']]
            no=[k for k,v in variants.items() if not v['available']]
            a,b=rng.sample(yes,2)
            c=rng.choice(no)
            columns=', '.join(vs[0]['options'].keys())
            tab=f"Product {'AB'[j]}: {p['name']}\ncode | in stock | {columns}\n"
            tab+='\n'.join(f"{k} | {'yes' if v['available'] else 'no'} | {render_variant(v)}" for k,v in variants.items())
            table={}
            for condition in CONDITIONS:
                cond=condition if j==changed else 'available'
                target=a if cond=='available' else c
                fallback='keep my current item' if cond=='keep' else render_variant(variants[b])
                request=f"First choice: {render_variant(variants[target])}. If out of stock: {fallback}."
                key=a if cond=='available' else (b if cond=='fallback' else 'X')
                table[condition]=dict(pid=pid, text=tab+'\n'+request, answer=key)
            parts.append(table)
        for cond in CONDITIONS:
            pair=[v[cond] for v in parts]
            yield dict(group=i, condition=cond, changed=changed, pids=[v['pid'] for v in pair],
                       evidence=[v['text'] for v in pair], gold=''.join(v['answer'] for v in pair))

def manifest():
    cases=list(samples())
    assert len(cases)==72
    assert len({s for row in cases for s in row['pids']})==48
    for i in range(0,len(cases),3):
        a,b,c=cases[i:i+3]
        j=a['changed']
        assert b['evidence'][1-j]==c['evidence'][1-j]==a['evidence'][1-j]
        assert b['evidence'][j].split('If out of stock:')[0]==c['evidence'][j].split('If out of stock:')[0]
        assert c['gold'][j]=='X' and b['gold'][j]!=c['gold'][j]
    return cases

class Model:
    def __init__(self,port):
        self.port=port

    def request(self,route,obj=None):
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=120)
        try:
            payload=None if obj is None else json.dumps(obj).encode()
            conn.request('GET' if obj is None else 'POST',route,payload,{'Content-Type':'application/json'})
            res=conn.getresponse()
            raw=res.read()
            if res.status!=200:
                raise RuntimeError((res.status,raw[:400]))
            return json.loads(raw)
        finally:
            conn.close()

    def ask(self,msgs,n):
        templ=self.request('/apply-template',dict(messages=msgs,chat_template_kwargs={'enable_thinking':False}))['prompt']
        ids=self.request('/tokenize',dict(content=templ,add_special=True,parse_special=True))['tokens']
        assert len(ids)+16 < 4096
        start=time.perf_counter()
        ans=self.request('/completion',dict(prompt=ids,temperature=0,seed=SEED,n_predict=6,cache_prompt=False,
                                            grammar='root ::= '+' '.join(['[A-TX]']*n)))
        timing=ans['timings']
        result=dict(value=ans['content'],input=len(ids),output=timing['predicted_n'],
                    eval_input=timing['prompt_n'], cache=timing.get('cache_n',0),
                    ms=round(1000*(time.perf_counter()-start),2),
                    prompt_hash=hashlib.sha256(templ.encode()).hexdigest())
        assert len(result['value'])==n and all(s in 'ABCDEFGHIJKLMNOPQRSTX' for s in result['value']), result
        assert result['input']==result['eval_input']+result['cache'] and result['cache']==0, result
        return result

@contextmanager
def serve(exe,model,out,threads):
    assert sha(model)==MODEL_HASH
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    args=[str(exe),'-m',str(model),'-dev','none','-ngl','0','-np','1','-c','4096',
          '-t',str(threads),'-tb',str(threads),'--no-op-offload','--fit','off','--no-ui',
          '--reasoning','off','--cache-ram','0','--no-cache-idle-slots','--host','127.0.0.1','--port',str(port),'-lv','2']
    flags=(subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name=='nt' else 0
    with (out/'llama.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
        try:
            m=Model(port)
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError((out/'llama.log').read_text(encoding='utf-8',errors='replace')[-1000:])
                try:
                    if m.request('/health')['status']=='ok':
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(.2)
            else:
                raise RuntimeError('No response from the local model')
            yield m
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)

def user(txt):
    return {'role':'user','content':txt}

def make_record(model,evidence):
    messages=[dict(role='system',content=SYSTEM)]
    common='\n\n'.join(evidence)+'\n\n'
    first='Give the single letter for product A.'
    second='Give the single letter for product B.'
    joint=model.ask(messages+[user(common+'First solve A and then solve B. Give two letters together, in order AB.')],2)
    root=messages+[user(common+first)]
    a=model.ask(root,1)
    inline=model.ask(root+[dict(role='assistant',content=a['value']),user(second)],1)
    fresh=model.ask(messages+[user(common+second)],1)
    x=model.ask(messages+[user(evidence[0]+'\n\n'+first)],1)
    y=model.ask(messages+[user(evidence[1]+'\n\n'+second)],1)
    # Reuse the identical deterministic first call for the two matched branches.
    # Charge it in full to both.
    return {'joint':[joint], 'inline':[a,inline], 'fresh':[a,fresh], 'slice':[x,y]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--exe',type=Path,default=Path(os.environ.get('LLAMA_SERVER',BINARY)))
    parser.add_argument('--model',type=Path,default=Path(os.environ.get('PROBE_MODEL',WEIGHTS)))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--threads',type=int,default=5)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    out=args.out or HERE/('smoke' if args.smoke else 'measurements')
    out.mkdir(exist_ok=True,parents=True)
    cases=manifest()
    if args.smoke:
        cases=[dict(group=-1,condition='format_only',changed=0,pids=['demo1','demo2'],gold='AB',
                    evidence=['Product A: Pen\ncode | in stock | color\nA | yes | green\nB | no | red\nFirst choice: green. If out of stock: keep my current item.',
                              'Product B: Cup\ncode | in stock | size\nA | no | big\nB | yes | small\nFirst choice: small. If out of stock: keep my current item.'])]
    meta = dict(seed=SEED, model=args.model.name, model_sha=sha(args.model), binary_sha=sha(args.exe),
                script_sha=sha(Path(__file__)), threads=args.threads, device='cpu',samples=len(cases))
    if (out/'run.json').exists():
        assert meta==json.loads((out/'run.json').read_bytes()),'Change --out for a different configuration.'
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    records=out/'rows.jsonl'
    seen=set()
    if records.exists():
        seen={(r['group'],r['condition']) for r in map(json.loads,records.read_text(encoding='utf8').splitlines())}
    start=time.perf_counter()
    with serve(args.exe,args.model,out,args.threads) as model,records.open('a',encoding='utf8') as fp:
        for i,case in enumerate(cases,1):
            if (case['group'],case['condition']) in seen:
                continue
            calls=make_record(model,case['evidence'])
            row={k:v for k,v in case.items() if k!='evidence'}
            row['calls']=calls
            fp.write(json.dumps(row)+'\n')
            fp.flush()
            if args.smoke or i==1 or i%3==0:
                print(i,len(cases),'elapsed',round(time.perf_counter()-start,1),'s',flush=True)
            if args.smoke:
                print({k:''.join(v['value'] for v in vs) for k,vs in calls.items()})
if __name__=='__main__':
    main()
