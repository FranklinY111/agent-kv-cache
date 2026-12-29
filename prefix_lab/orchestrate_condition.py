"""Conditional group selection and attribution against the cache-tuned control."""
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from orchestrate import paired
from orchestrate_data import OUT, DOMAINS, Dataset, read, write
from orchestrate_infer import Router, threshold
from orchestrate_model import probabilities, group_probs, choose, advance, FIELDS


def rank(router, x, episodes, labels, beta):
    probs = group_probs(probabilities(x, router.tools), router.mapping, len(router.sizes))
    target = router.mapping[labels]
    rows = np.empty((len(target), 6))
    for i, p in enumerate(probs):
        if i == 0 or episodes[i] != episodes[i-1]:
            resident = -1
        # Rank without the target. Only the first choice changes the cache.
        a = choose(p, 1., resident, router.sizes, beta)
        other = p - beta*router.sizes/512
        if resident >= 0:
            other[resident] = p[resident]
        other[a] = -np.inf
        b = int(other.argmax())
        resident, cost, changed = advance(resident, a, router.sizes, router.plan["trunk"])
        rows[i] = (p[a], a == target[i], target[i] in (a,b), cost, changed, a)
    return rows


def compare(d):
    home = OUT / d.domain
    selected = np.zeros((len(d.y), 6))
    without = np.zeros_like(selected)
    thresholds = []
    for f in range(5):
        router = Router(d.domain, f)
        v = np.flatnonzero((d.fold == (f+1)%5) & (d.y >= 0))
        val = rank(router, d.x[v], d.ep[v], d.y[v], router.beta)
        t = threshold(val[:, 0], val[:, 1])
        thresholds.append(t)
        write(home / f"fold_{f}" / "rank_threshold.json", dict(threshold=t, n=len(v)))
        idx = np.flatnonzero((d.fold == f) & (d.y >= 0))
        selected[idx] = rank(router, d.x[idx], d.ep[idx], d.y[idx], router.beta)
        without[idx] = rank(router, d.x[idx], d.ep[idx], d.y[idx], 0.)
    users = read(home / "report.json")["by_user"]
    scores = {name: np.array([v[name] for v in users.values()]) for name in
              ("fixed_tuned", "selected", "fixed_ce")}
    assert scores["selected"].shape[1] == len(FIELDS)
    groups = SimpleNamespace(user=np.arange(len(users)))
    answer = dict(selected_minus_fixed_tuned=paired(groups, scores["selected"], scores["fixed_tuned"]),
                  fixed_tuned_minus_fixed_ce=paired(groups, scores["fixed_tuned"], scores["fixed_ce"]),
                  thresholds=thresholds)
    calls = d.y >= 0
    for name, scores in (("conditional", selected), ("conditional_without_bonus", without)):
        records = scores[calls]
        answer[name] = dict(n=len(records), top1=float(records[:,1].mean()),
                            top2=float(records[:,2].mean()), tokens=int(records[:,3].sum()),
                            switches=int(records[:,4].sum()))
    keep = calls & (selected[:,0] >= np.array(thresholds)[d.fold])
    answer["conditional_accept"] = dict(accepted=int(keep.sum()), coverage=float(keep.sum()/calls.sum()),
                                        accuracy=float(selected[keep,1].mean()) if keep.any() else None)
    return answer


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        report = {name:compare(Dataset(name)) for name in DOMAINS}
    write(OUT/"conditional.json", report)
    print(report)
