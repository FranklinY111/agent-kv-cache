"""Single-slot prompt calibration. Synthetic prefixes, exact controlled LCP."""
import json, random
import numpy as np
from scipy.optimize import nnls
from native import server
from data import MODEL, EXE, OUT as ROOT, sha, write

OUT=ROOT/"latent"/"bench"
N=(256,512,1024,2048,3072,4096)
LEVELS=(0,.5,.875,1.)
REPS=3
TAIL=32


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    cases=[(n,f,j) for n in N for f in LEVELS for j in range(REPS)]
    random.Random(42).shuffle(cases)
    rows=[]
    with server(OUT,slots=1) as api,(OUT/"rows.jsonl").open('w',encoding='utf8') as log:
        template=api.tokens('List item id and name. Return the exact location. '*900)
        assert len(template)>max(N)+TAIL
        a,b,c,d=[api.tokens(t)[-1] for t in ('a','b','c','d')]
        assert len({a,b,c,d})==4
        def generate(seq):
            r=api.run(seq,'root ::= "1"',n=3,slot=0,cache=True)
            assert r['text']=='1'
            return r
        generate(template[:2048])
        for n,f,j in cases:
            pivot=int(n*f)
            one,two=template[:n+TAIL],template[:n+TAIL]
            if pivot<n:
                one[pivot],two[pivot]=a,b
            one[n],two[n]=c,d
            api.erase(0)
            for kind,seq in (('cold',one),('reuse',two)):
                r=generate(seq)
                assert r['cache_n']==(0 if kind=='cold' else pivot)
                row=dict(n=n,ratio=f,repeat=j,kind=kind,switch=int(kind=='reuse' and f<1),**r)
                rows.append(row)
                log.write(json.dumps(row)+'\n')
            log.flush()
    return rows


def analyze(rows):
    assert len(rows)==2*len(N)*len(LEVELS)*REPS
    expected={(n,f,j,k) for n in N for f in LEVELS for j in range(REPS) for k in ('cold','reuse')}
    for r in rows:
        n,f,j,k=(r[field] for field in ('n','ratio','repeat','kind'))
        expected.remove((n,f,j,k))
        cached=int(n*f) if k=='reuse' else 0
        assert r['cache_n']==cached and r['prompt_n']==n+TAIL-cached
        assert r['input_n']==n+TAIL and r['switch']==int(k=='reuse' and f<1)
        assert r['text']=='1'
    assert not expected
    x=np.array([[1,r['prompt_n'],r['switch']] for r in rows])
    y=np.array([r['prompt_ms'] for r in rows])
    a,b,c=nnls(x,y)[0]
    yhat=x@[a,b,c]
    cells=[]
    for n in N:
        for f in (None,*LEVELS):
            group=[r for r in rows if r['n']==n and (r['ratio'] if r['kind']=='reuse' else None)==f]
            cells.append(dict(n=n,ratio=f,count=len(group),new_tokens=group[0]['prompt_n'],
                     **{k:float(np.median([r[k] for r in group])) for k in ('prompt_ms','ttft_ms','wall_ms')}))
    return dict(model=MODEL.name,model_sha256=sha(MODEL),server_sha256=sha(EXE),
                metric='Server prompt_ms. One physical slot. 32 dynamic tokens included in new token count.',
                calls=len(rows),ms_per_new_token=float(b),intercept_ms=float(a),switch_ms=float(c),
                switch_definition='noncold request changing at least one static token',
                unconstrained_costs=np.linalg.lstsq(x,y,rcond=None)[0].tolist(),
                mae_ms=float(abs(y-yhat).mean()),r2=float(1-np.sum((y-yhat)**2)/np.sum((y-y.mean())**2)),cells=cells)


if __name__=='__main__':
    import sys
    check='--verify' in sys.argv
    rows=[json.loads(x) for x in (OUT/'rows.jsonl').read_text().splitlines()] if check else run()
    report=analyze(rows)
    if check:
        assert json.loads((OUT/'report.json').read_bytes())==report
    else:
        write(OUT/'report.json',report)
    print({k:v for k,v in report.items() if k!='cells'})
