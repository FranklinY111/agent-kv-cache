"""Four-domain, local, proposal-only API. Keep reference labels out of the routing call."""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from joint_tree import Tree,HOME,ROOT,END,TAIL,ASK,tokens,LCP,read,write,DOMAINS,digest
from joint_workload import Router
import numpy as np


class JointRouter:
    def __init__(self,wide=False):
        self.tree=Tree()
        self.router=Router(wide=wide)
        self.scope=tuple(self.tree.docs)
        self.compiled=lru_cache(maxsize=256)(self._static)
        self.audit=references(self.tree)

    def _static(self,path):
        text=ROOT+"".join(self.tree.nodes[k]["text"] for k in path)+END
        # Keep the markup balanced even when only an early manual section was requested.
        if text.count("<tech_support_policy>")>text.count("</tech_support_policy>"):
            start=text.index("<tech_support_policy>")
            i=text.index("\nEND POLICY\n",start)
            text=text[:i]+"\n</tech_support_policy>"+text[i:]
        return text,tokens(text)

    def route(self,text,*,capacity=32768,clause=False,extra_sources=()):
        selected=self.router.route(text)
        if not selected or not set(extra_sources)<=set(self.scope):
            selected=list(self.scope)
        else:
            selected=list(dict.fromkeys(selected+list(extra_sources)))
        complete=self.tree.path(self.scope,selected,"joint")
        proposal=self.tree.path(self.scope,selected,"clause",text) if clause else complete
        p,ids=self.compiled(proposal)
        check,full=self.compiled(complete)
        suffix=TAIL+text+ASK
        tail=tokens(suffix)
        missing=[k for k in complete if k.startswith("p:") and k not in proposal]
        refs=sorted(set(k for doc in selected for k in self.audit["undeclared_mentions"].get(doc,[])))
        fits=max(len(ids),len(full))+len(tail)+112<capacity
        return dict(sources=selected,tools=[k[2:] for k in proposal if k.startswith("t:")],
            static=len(ids),full_static=len(full),tail=len(tail),
            requires_full_review=bool(missing or refs),review_only_mentions=refs,
            omitted_spans=missing,within_budget=fits,execution_authorized=False,
            prompt=p+suffix if fits else None,review_prompt=check+suffix if fits else None)


def references(tree):
    # Text can also prohibit a tool. Mentions are provenance, never authorization.
    orphan=sorted(set(tree.schemas)-{t[2:] for names in tree.tools.values() for t in names})
    mentions={}
    edges=[]
    for doc,(d,raw,links) in tree.docs.items():
        if d!="car":
            continue
        for k in sorted(tree.schemas):
            dom,fn=k.split(".",1)
            if dom!=d or fn in links or "_" not in fn:
                continue
            for key in sum(tree.units[doc],[]):
                if re.search(r"\b"+re.escape(fn)+r"\b",tree.nodes[key]["text"]):
                    mentions.setdefault(doc,set()).add(k)
                    edges.append([key,"t:"+k,"mentions_only"])
    return dict(not_declared=orphan,undeclared_mentions={d:sorted(v) for d,v in mentions.items()},edges=edges)


def evaluate():
    route=JointRouter()
    tree=route.tree
    write(HOME/"references.json",route.audit)
    summary={}
    total=read(HOME/"workload"/"cases.json")
    base=read(HOME/"workload"/"main.json")
    assert [r["id"] for r in total]==[r["id"] for r in base]
    for domain in DOMAINS:
        table=[]
        for sample,archive in zip(total,base):
            if sample["domain"]!=domain:
                continue
            out=route.route(sample["text"],clause=True)
            assert out["sources"]==(archive["pred"] or list(route.scope))
            expected=sample["docs"]
            required=set(expected)
            covered=required<=set(out["sources"])
            naming=sample["domain"]+"."+sample["tool"]
            joint=tree.path(route.scope,out["sources"],"joint")
            complete=covered and all(tree.raw(doc) in (out["review_prompt"] or "") for doc in required)
            table.append([out["static"],out["full_static"],out["tail"],covered,
                          out["within_budget"],complete,naming in out["tools"],"t:"+naming in joint,
                          len(out["omitted_spans"])])
        n=np.array(table,float)
        summary[domain]=dict(count=len(n),projected_mean=float(n[:,0].mean()),joint_mean=float(n[:,1].mean()),
            joint_p95=float(np.percentile(n[:,1],95)),mean_tail=float(n[:,2].mean()),
            all_sources=int(n[:,3].sum()),fits_32768=int(n[:,4].sum()),all_and_fits=int(n[:,5].sum()),
            projected_tool_hits=int(n[:,6].sum()),joint_tool_hits=int(n[:,7].sum()),
            omitted_spans_mean=float(n[:,8].mean()),joint_8k_fits=int((n[:,1]+n[:,2]+112<8192).sum()))
    nav=[]
    for arm in ("plain","joint"):
        last=[]
        for doc in ("navigation-start","navigation-add-waypoint","navigation-replace-waypoint"):
            path=tree.path(route.scope,[doc],arm)
            _,cur=route.compiled(path)
            nav.append(dict(arm=arm,document=doc,path=path,tokens=len(cur),lcp=LCP(last,cur),
                            added=len(cur)-LCP(last,cur)))
            last=cur
    write(HOME/"coverage.json",summary)
    write(HOME/"nav.json",nav)
    print(summary)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--evaluate",action="store_true")
    a.add_argument("--text",default="开始导航到最近的充电站")
    a.add_argument("--clause",action="store_true")
    a.add_argument("--wide",action="store_true")
    a.add_argument("--capacity",type=int,default=32768)
    args=a.parse_args()
    if args.evaluate:
        evaluate()
    else:
        result=JointRouter(wide=args.wide).route(args.text,capacity=args.capacity,clause=args.clause)
        for k in ("prompt","review_prompt"):
            result.pop(k)
        print(json.dumps(result,ensure_ascii=False,indent=2))
