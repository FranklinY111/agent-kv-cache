"""Recommend a scoped prompt after a caller has already decided to use a tool."""
import argparse
from pathlib import Path
import numpy as np
from orchestrate_data import prefix, matrix, read, write, HISTORY, State
from orchestrate_model import probabilities
from scoped_plan import distances
from scoped_eval import OUT, DOMAINS


class Dispatch:
    def __init__(self,domain,fold):
        path=OUT/domain
        self.plan=read(path/f"plan{fold}.json")
        self.groups=self.plan["groups"]
        self.cost=distances([g["prefix"] for g in self.groups])
        self.early=distances([g["flat"] for g in self.groups])
        self.names=sorted(self.plan["owner"])
        with np.load(path/f"fold{fold}.npz") as model:
            self.head=model["w"],model["b"]

    def recommend(self,state,resident=-1):
        if not -1<=resident<len(self.groups):
            raise ValueError("Unknown resident group")
        p=probabilities(matrix([state.features()]),self.head)[0]
        top=self.names[int(p.argmax())]
        slot=self.plan["owner"][top]
        g=self.groups[slot]
        return dict(next_tool_candidate=top,probability=float(p.max()),leaf=slot,
                    shared=g["common"],visible=g["tools"],
                    static_change=int(self.cost[resident,slot]),
                    early_change=int(self.early[resident,slot]),
                    execution_authorized=False)


def verify(domain):
    routes=read(OUT/domain/"routes.json")
    models=[Dispatch(domain,f) for f in range(5)]
    seen=0
    calls=0
    total=0
    early=0
    for p in sorted(HISTORY.glob("*-"+domain+".json")):
        for row in read(p):
            state=State()
            last=-1
            for msg in row["traj"]:
                if msg["role"]=="assistant":
                    if msg.get("tool_calls"):
                        out=models[routes["fold"][seen]].recommend(state,last)
                        assert out["leaf"]==routes["routed"][seen]
                        assert out["next_tool_candidate"]==routes["names"][routes["pred"][seen]]
                        last=out["leaf"]
                        total+=out["static_change"]
                        early+=out["early_change"]
                        calls+=1
                    else:
                        assert routes["routed"][seen]==-1
                    seen+=1
                state.advance(msg)
    report=read(OUT/domain/"report.json")["methods"]["full"]
    assert calls==report["calls"] and seen==len(routes["y"])
    assert abs(total-report["per_episode"]*report["episodes"])<1e-6
    assert early-total==report["extra_reuse"]
    return dict(calls=calls,decisions=seen,tokens=total,late_branch_savings=early-total)


if __name__=="__main__":
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("--history",type=Path)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--domain",choices=DOMAINS,default="retail")
    parser.add_argument("--fold",type=int,choices=range(5),default=0)
    parser.add_argument("--resident",type=int,default=-1)
    args=parser.parse_args()
    if args.verify:
        out={d:verify(d) for d in DOMAINS}
        write(OUT/"dispatch_check.json",out)
    elif args.history:
        policy=Dispatch(args.domain,args.fold)
        out=policy.recommend(prefix(read(args.history)),args.resident)
    else:
        parser.error("Supply --history or --verify")
    print(json.dumps(out,indent=2))
