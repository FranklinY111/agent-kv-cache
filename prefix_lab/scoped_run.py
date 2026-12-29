"""Learn tool partitions from decision prefixes. No external actions."""
import argparse
import numpy as np
from orchestrate_data import ROOT, DOMAINS, read, write, Dataset
from orchestrate_layout import INPUT, inventory

OUT = ROOT/"scoped"


def smoke():
    rows = {}
    for domain in DOMAINS:
        schemas, policy = inventory(INPUT/domain)
        rows[domain] = dict(names=sorted(schemas),policy_chars=len(policy))
        assert policy and len(schemas)>4
    write(OUT/"inventory.json",rows)
    print({k:len(v["names"]) for k,v in rows.items()})


def prepare():
    import torch
    from threadpoolctl import threadpool_limits
    from orchestrate import Train, probabilities
    torch.set_num_threads(5)
    torch.manual_seed(42)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in DOMAINS:
            d = Dataset(name)
            base = OUT/name
            base.mkdir(exist_ok=True,parents=True)
            with np.load(ROOT/"orchestration"/name/"paths.npz") as paths:
                for k, v in (("y",d.y),("fold",d.fold),("step",d.step),("episode",d.ep)):
                    np.testing.assert_array_equal(paths[k],v)
            learner = Train(d, "cpu")
            for f in range(5):
                train = np.flatnonzero((d.fold != f)&(d.fold != (f+1)%5))
                idx, p = learner.crossfit(train)
                test = np.flatnonzero((d.fold==f)&(d.y>=0))
                assert not set(d.user[train]) & set(d.user[test])
                w,b = learner.head(train)
                q = probabilities(d.x[test],(w,b))
                np.savez_compressed(base/f"fold{f}.npz", idx=idx, p=p, test=test, q=q, w=w, b=b)
                print(name,f,len(idx),len(test),round(float((q.argmax(1)==d.y[test]).mean()),4),flush=True)
            np.savez_compressed(base/"steps.npz", y=d.y,episode=d.ep,step=d.step,fold=d.fold,
                                user=d.user, names=np.asarray(d.names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--prepare",action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
    elif args.prepare:
        prepare()
    else:
        from scoped_eval import main
        main()
