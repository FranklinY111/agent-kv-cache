"""Hold both learned heads and the reference's validation beta fixed. Change layout alone."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from orchestrate import Train, probabilities, evaluate, paired, summarize, FIELDS
from orchestrate_data import OUT, DOMAINS, Dataset, read, write


def run(name, device):
    d = Dataset(name)
    trainer = Train(d,device)
    path = OUT/name
    with np.load(path/"paths.npz") as archive:
        controls = archive["fixed_tuned"]
    scores = {k:np.zeros((len(d.y),len(FIELDS)),np.int32) for k in ("fixed","transition","joint")}
    betas = []
    for f in range(5):
        home = path/f"fold_{f}"
        beta = read(home/"model.json")["fixed_beta"]
        betas.append(beta)
        train = np.flatnonzero((d.fold != f) & (d.fold != (f+1)%5))
        held = np.flatnonzero(d.fold == f)
        call = probabilities(d.x[held],trainer.head(train,mode=True))[:,1]
        tool = probabilities(d.x[held],trainer.head(train))
        for k,plan in read(home/"plans.json").items():
            rows,pred = evaluate(d,held,plan,call,tool,beta)
            if k == "fixed":
                np.testing.assert_array_equal(pred,controls[held])
            scores[k][held] = rows
    result = dict(betas=betas, methods={k:summarize(v,d.y) for k,v in scores.items()},
                  paired_vs_fixed_tuned={k:paired(d,v,scores["fixed"]) for k,v in scores.items() if k!="fixed"})
    for k,stats in result["methods"].items():
        print(name,k,*(round(stats[q],5) for q in ("call_group_hit","kv_per_episode","tools_per_dispatch",
                                  "switches_per_episode","repair_per_episode")))
        if k != "fixed":
            print({q:np.round(v,5).tolist() for q,v in result["paired_vs_fixed_tuned"][k].items()
                   if q in ("slot_ok","route_tokens","repair_tokens")})
    return result


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.manual_seed(42)
    with threadpool_limits(limits=1,user_api="blas"):
        results = {name:run(name, "cuda" if torch.cuda.is_available() else "cpu") for name in DOMAINS}
    write(OUT/"layout_only.json",results)
