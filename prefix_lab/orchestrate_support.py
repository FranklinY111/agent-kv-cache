"""Few target episodes to adapt a topology. Held actions are for accounting only."""
import numpy as np
from threadpoolctl import threadpool_limits
from orchestrate_data import HISTORY, OUT, ROOT, DOMAINS, read, write, allocation
from orchestrate_topology import masses, Planner, bootstrap, replay

SEEDS = [42,43,44]
SIZES = [4,12]
PSEUDO = 64.


def run(dst):
    saved = read(OUT/dst/"topology_from_source.json")
    names = saved["names"]
    src = (np.array(saved["first"]), np.array(saved["previous_next"]))
    prior = masses(names, read(ROOT/"partition"/dst/"serial"/"workflows.json"))
    mix = tuple((a+b)/2 for a,b in zip(src,prior))
    rows = [(r["task_id"], r["info"]["task"]["user_id"],
             p.stem.startswith("gpt-4o-") and r["trial"] == 0,
             [m["name"] for m in r["traj"] if m["role"] == "tool"])
            for p in sorted(HISTORY.glob("*-"+dst+".json")) for r in read(p)]
    users = np.array([r[1] for r in rows])
    seqs = [r[-1] for r in rows]
    split = allocation([(r[0], r[1]) for r in rows])
    folds = np.array([split[r[0]] for r in rows])
    ctl = replay(saved["plans"]["frozen"], names, seqs)
    planner = Planner(dst)
    assert names == planner.cat.names
    priors = {"empirical": None, "schema":prior, "mix":mix}
    runs = {(n,k):np.full((len(SEEDS), len(rows), 3), np.nan) for k in priors for n in SIZES}
    log = []
    for fold in range(5):
        test = np.flatnonzero(folds == fold)
        pool = [i for i, r in enumerate(rows) if folds[i] not in (fold, (fold+1)%5) and r[2]]
        for z, seed in enumerate(SEEDS):
            rng = np.random.default_rng(seed+fold*100)
            by_user = {}
            for i in rng.permutation(pool):
                by_user.setdefault(users[i], int(i))
            order = rng.permutation(list(by_user.values()))
            for n in SIZES:
                indices = order[:n]
                assert len(set(users[indices])) == n and set(users[indices]).isdisjoint(users[test])
                examples = [seqs[i] for i in indices]
                calls = sum(map(len, examples))
                sample = masses(names, examples)
                record = dict(fold=fold, seed=seed, episodes=n, calls=calls,
                              support_tasks=[rows[i][0] for i in indices], plans={})
                for k,prior_data in priors.items():
                    p, m = (sample if prior_data is None else tuple(
                        (calls*a+PSEUDO*b)/(calls+PSEUDO) for a,b in zip(sample, prior_data)))
                    plan, proof = planner.optimize((p+m.sum(axis=0), m.T, np.zeros_like(m)), 0)
                    runs[n,k][z,test] = replay(plan, names, [seqs[i] for i in test])
                    record["plans"][k] = dict(mapping=plan["skill_to_slot"], proof=proof)
                log.append(record)
        print(dst, fold, "done",flush=True)
    scores = {}
    for (n,k), paths in runs.items():
        assert np.isfinite(paths).all()
        means = paths.mean(axis=0)
        row = dict(by_seed=paths.mean(axis=1).tolist())
        for j,key in enumerate(("tokens","switches","score")):
            row[key] = dict(mean=float(means[:,j].mean()),
                delta_vs_frozen=bootstrap(users, means[:,j]-ctl[:,j]),
                delta_vs_schema=bootstrap(users, means[:,j]-runs[n,"schema"].mean(axis=0)[:,j]))
        scores[f"{n}_{k}"] = row
        print(n,k,means.mean(axis=0).round(2),np.round(row["tokens"]["delta_vs_frozen"],2))
    write(OUT/dst/"support_plans.json", log)
    return dict(frozen=ctl.mean(axis=0).tolist(), results=scores)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        report = {dst:run(dst) for dst in DOMAINS}
    write(OUT/"support.json", dict(seeds=SEEDS, prior_strength=PSEUDO,
                                   columns=["tokens","switches","score"], domains=report))
