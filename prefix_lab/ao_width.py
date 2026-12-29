"""Menu membership test. All three sets are shown alphabetically to the executor."""
import argparse
import json
import numpy as np
from scoped_probe import ROOT, read, dump, record_or_check, MODEL, EXE, sha, server, paired, prompt
from scoped_constrained import grammar
from ao_delegate_probe import examples, OLD

BASE=ROOT/"ao_compare"
OUT=BASE/"width"
METHODS=("dynamic_keep","project")


def jobs():
    archived=[json.loads(l) for l in (OLD/"outputs.jsonl").read_text("utf8").splitlines()]
    prior=[r for r in archived if r["method"]=="routed"]
    precomputed={}
    owners={}
    for d in ("retail","airline"):
        with np.load(BASE/f"{d}.npz") as data:
            precomputed[d]={k:data[k] for k in data.files}
        with np.load(ROOT/"scoped"/d/"steps.npz") as data:
            owners[d]=data["user"]
    for data,old in zip(examples(),prior,strict=True):
        meta,ctx,schemas,policy,rank,*_=data
        d,i=meta["domain"],meta["index"]
        assert all(meta[k]==old[k] for k in ("domain","index","context_sha256","expected"))
        info=precomputed[d]
        r=np.searchsorted(info["step_indices"],i)
        assert info["step_indices"][r]==i
        candidates={}
        for k in ("compiled",*METHODS):
            candidates[k]=sorted(sorted(schemas)[t] for t in info["order_"+k][r] if t>=0)
            assert (meta["expected"] in candidates[k])==bool(info[k][r,0])
            assert len(candidates[k])==len(old["shown"]) and rank[0] in candidates[k]
        assert candidates["compiled"]==old["shown"]
        yield meta,ctx,schemas,policy,candidates,old,d+"/"+str(owners[d][i])


def run(items):
    OUT.mkdir(exist_ok=True,parents=True)
    with server(OUT,slots=1) as api,(OUT/"outputs.jsonl").open("w",encoding="utf8") as log:
        for method in METHODS:
            api.erase()
            for m,ctx,schemas,policy,menus,old,user in items:
                pool=menus[method]
                ids=api.tokens(api.template(prompt(policy,schemas,pool,"schema"),ctx))
                resp=api.run(ids,grammar(pool),n=20)
                assert resp["text"].strip() in pool
                log.write(dump(dict(domain=m["domain"],index=m["index"],method=method,tools=pool,**resp))+"\n")
                log.flush()


def verify(items,check):
    saved=[json.loads(l) for l in (OUT/"outputs.jsonl").read_text("utf8").splitlines()]
    assert len(saved)==len(items)*len(METHODS)
    report={}
    for d in ("retail","airline","pooled"):
        groups={}
        users=[x[-1] for x in items if d=="pooled" or d==x[0]["domain"]]
        for method in ("compiled",*METHODS):
            rows=[x[-2] for x in items] if method=="compiled" else [v for v in saved if v["method"]==method]
            group=[]
            for job,row in zip(items,rows,strict=True):
                meta,_,_,_,menus,old,_=job
                assert all(row[k]==meta[k] for k in ("domain","index"))
                assert row.get("shown",row.get("tools"))==menus[method]
                choice=row["text"].strip()
                assert choice in menus[method]
                if d=="pooled" or d==meta["domain"]:
                    group.append(dict(accuracy="correct" if choice==meta["expected"] else "wrong",
                        coverage="correct" if meta["expected"] in menus[method] else "wrong"))
            groups[method]=group
        totals={m:{k:sum(v[k]=="correct" for v in g) for k in ("accuracy","coverage")}
                for m,g in groups.items()}
        print(d,totals)
        report[d]=dict(n=len(users),counts=totals,vs_compiled={m:paired(groups[m],groups["compiled"],
                    ("accuracy","coverage"),users) for m in METHODS})
    assert report["pooled"]["counts"]["compiled"]["accuracy"]==76
    record_or_check(OUT/"report.json",report,check)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    previous=read(OLD/"report.json")
    assert sha(MODEL)==previous["model_sha256"] and sha(EXE)==previous["server_sha256"]
    items=list(jobs())
    if not args.verify:
        run(items)
    verify(items,args.verify)
