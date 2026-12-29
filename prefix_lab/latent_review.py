"""A single fallback menu decision, evaluated using recorded same-state completions."""
import json
from latent_native import ROOT
from orchestrate_data import read,write


def expand_once(shown,all_names,valid,missing_ids,attempt=0):
    """No gold tool, ID, score or task information is available to this decision."""
    if attempt!=0 or set(shown)==set(all_names):
        return ()
    if not set(shown)<=set(all_names):
        raise ValueError("Not in the registry")
    return tuple(sorted(all_names)) if not valid or missing_ids>0 else ()


def replay():
    base=ROOT/"exec"/"stream"
    rows=[json.loads(line) for line in (base/"rows.jsonl").read_text(encoding="utf8").splitlines()]
    report={}
    import numpy as np
    for method in ("stream","stream_fusion"):
        total=dict(n=len(rows),extra_requests=0,before=0,after=0,wins=0,losses=0,invalid_after=0,
                   missing_after=0,execution_authorized=False)
        for domain in ("retail","airline"):
            with np.load(ROOT.parent/"scoped"/domain/"steps.npz") as meta:
                names=meta["names"]
            with np.load(ROOT/method/(domain+".npz")) as z:
                mask=z["mask"]
            for row in rows:
                if row["domain"]!=domain:
                    continue
                arms=row["arms"]
                a=arms[method]
                expanded=expand_once(names[mask[row["index"]]],names,a["valid"],a["missing_ids"])
                assert bool(expanded)==a["expand"]
                ans=arms["full"] if expanded else a
                assert not ans["execution_authorized"]
                total["extra_requests"]+=int(bool(expanded))
                total["before"]+=a["exact"]
                total["after"]+=ans["exact"]
                total["wins"]+=int(ans["exact"] and not a["exact"])
                total["losses"]+=int(a["exact"] and not ans["exact"])
                total["invalid_after"]+=int(not ans["valid"])
                total["missing_after"]+=int(ans["missing_ids"]>0)
        report[method]=total
    write(base/"fallback.json",report)
    print(report)


if __name__=="__main__":
    replay()
