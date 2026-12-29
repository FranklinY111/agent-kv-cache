"""Differences in task/response versions. Never consumes a live task output."""
from __future__ import annotations
import copy
import difflib
import json
from collections import Counter
from integrated_audit_source import OUT,make_env,LocalCustomer,Action,action_of,same
from integrated_state import as_data
from data import write

def compare(d,file):
    e=make_env(d)
    e.user=LocalCustomer(lambda _:"logged")
    records=json.loads(file.read_bytes())
    change=Counter()
    diff=Counter()
    sizes=[]
    ids=[]
    for i,r in enumerate(records):
        index=r["task_id"]
        t=e.tasks[index].model_dump()
        orig=r["info"]["task"]
        change.update(k for k in orig if orig[k]!=t[k])
        a=orig["instruction"]
        b=t["instruction"]
        if a!=b:
            sizes.append([len(a),len(b),difflib.SequenceMatcher(None,a.split(),b.split()).ratio()])
            if r["trial"]==0:ids.append(index)
        if r["trial"]!=0:continue
        e.reset(index)
        ms=r["traj"]
        for j in range(2,len(ms),2):
            n,args=action_of(ms[j])
            if not n:continue
            expected=ms[j+1]['content']
            if n in e.terminate_tools:
                actual=e.tools_map[n].invoke(data=e.data,**copy.deepcopy(args))
            else:
                actual=e.step(Action(name=n,kwargs=copy.deepcopy(args))).observation
            if not same(actual,expected):
                aa,bb=as_data(actual),as_data(expected)
                fields=sorted(k for k in set(aa)|set(bb) if aa.get(k)!=bb.get(k)) if aa and bb else ["non-dict"]
                diff[(n,",".join(fields))]+=1
    support=len([r for r in records if r["trial"]==0])
    assert support==len(e.tasks)
    return dict(source=file.name,trial=0,support=support,changed_instructions=ids,full_log_changes=change,
                mean_word_similarity=sum(x[2] for x in sizes)/len(sizes) if sizes else 1.,
                different_receipts=[dict(tool=k[0],fields=k[1],n=v) for k,v in diff.most_common()])

if __name__=="__main__":
    out=[]
    for domain in ("airline","retail"):
        for file in sorted((OUT.parent/"partition_inputs/history").glob("*-"+domain+".json")):
            r=compare(domain,file)
            out.append(r)
            print(file.name,r["full_log_changes"],r["mean_word_similarity"],r["different_receipts"][:5],flush=True)
    write(OUT/"source_audit"/"concordance.json",out)
