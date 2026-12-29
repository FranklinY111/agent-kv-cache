"""Common dispatch for known-call replay and episode environments. Reuse the frozen primary runner."""
from __future__ import annotations
from integrated_agent import ARMS,Worker
from integrated_methods import SPECS,strategy,OFFLINE_ONLY
from integrated_shared import UNITS,SharedWorker,SharedAgent,SHARED
from data import sha

METHODS={**SPECS,**UNITS}

def worker_class(arms):
    return SharedWorker if any(k in UNITS for k in arms) else Worker

def load_heads(arms,domains):
    families=sorted({UNITS[k].family for k in arms if k in UNITS and UNITS[k].model!="none"})
    if not families:return {}
    from integrated_shared_train import learned,directory
    signatures={}
    for fam in families:
        for d in domains:
            for f in range(5):learned(d,f,fam)
            signatures[d+"/"+fam]=sha(directory(d,fam)/"summary.json")
    return signatures

def create(base,w,r,arm,planner=None,verify=False):
    if arm in UNITS:return SharedAgent(w,r,UNITS[arm])
    return strategy(base,w,r,arm,planner,verify)
