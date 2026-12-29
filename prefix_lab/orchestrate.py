"""Offline learning on causal tau-bench decision prefixes."""
import argparse
import time
import numpy as np
from orchestrate_data import ROOT, HISTORY, OUT, DOMAINS, write, read, Dataset
from orchestrate_model import (learn, probabilities, regret, predict_path, score_path,
                              summary, FIELDS)

BETAS = (0., .025, .05, .1, .2)


def smoke():
    counts = {p.stem: len(read(p)) for p in sorted(HISTORY.glob("*-*.json"))}
    write(OUT / "inventory_smoke.json", counts)
    assert len(counts) == 4 and sum(counts.values()) == 1980 and (OUT / "inventory_smoke.json").is_file()
    print(counts)


def macro(y, hits):
    active = y >= 0
    support = np.bincount(y[active])
    correct = np.bincount(y[active], weights=hits[active])
    return float(np.mean(correct[support > 0]/support[support > 0]))


def summarize(rows, y):
    out = summary(rows.sum(axis=0))
    for key in ("slot_ok", "tool_top1"):
        out["macro_"+key] = macro(y, rows[:, FIELDS.index(key)])
    return out


def evaluate(d, idx, plan, gate, tool_p, beta):
    ep = d.ep[idx]
    pred = predict_path(plan, d.names, ep, gate, tool_p, beta)
    rows = score_path(plan, d.names, ep, pred, d.y[idx], tool_p)
    return rows, pred


def markov(d, train, idx):
    n = len(d.names)
    table = np.ones((n+1, n))
    np.add.at(table, (d.prev[train]+1, d.y[train]), 1)
    return (table/table.sum(axis=1, keepdims=True))[d.prev[idx]+1]


class Train:
    def __init__(self, d, device):
        import torch
        self.d = d
        self.n = len(d.names)
        self.matrices = [torch.from_numpy(x.astype(np.float32).toarray()).to(device)
                         for x in (d.x, d.text)]
        self.cached = {}

    def head(self, train, mode=False, text=False, plan=None):
        d = self.d
        if not mode:
            train = train[d.y[train] >= 0]
        key = (tuple(np.unique(d.fold[train])), mode, text)
        if plan is None and key in self.cached:
            return self.cached[key]
        x = self.matrices[int(text)][train]
        y = (d.y[train] >= 0).astype(int) if mode else d.y[train]
        cost = None if plan is None else regret(plan, d.names, d.prev[train], y)
        result = learn(x, y, 2 if mode else self.n, cost)
        if plan is None:
            self.cached[key] = result
        return result

    def crossfit(self, train):
        d = self.d
        idx = train[d.y[train] >= 0]
        pred = np.full((len(idx), self.n), np.nan)
        for f in sorted(set(d.fold[idx])):
            held = d.fold[idx] == f
            fit, val = idx[~held], idx[held]
            if np.intersect1d(d.user[fit], d.user[val]).size:
                raise ValueError("User overlap in inner split")
            pred[held] = probabilities(d.x[val], self.head(fit))
        return idx, pred


def policy_key(layout, variant):
    return layout + "_" + variant


def select(candidates):
    ref = candidates["fixed_ce", 0.]
    def admissible(s):
        return (s["call_group_hit"] >= ref["call_group_hit"]-.01-1e-10
                and s["macro_slot_ok"] >= ref["macro_slot_ok"]-.02-1e-10
                and s["tools_per_dispatch"] <= ref["tools_per_dispatch"]+.25+1e-10)
    def priority(k):
        s = candidates[k]
        return (s["route_tokens"] + 512*s["switches"], -s["slot_ok"])
    return min((k for k, s in candidates.items() if admissible(s)), key=priority)


def run_fold(trainer, planner, fold, out):
    from orchestrate_layout import statistics
    d = trainer.d
    val_fold = (fold+1)%5
    train = np.flatnonzero((d.fold != fold) & (d.fold != val_fold))
    val = np.flatnonzero(d.fold == val_fold)
    test = np.flatnonzero(d.fold == fold)
    parts = [set(d.user[i]) for i in (train, val, test)]
    if sum(map(len,parts)) != len(set.union(*parts)):
        raise ValueError("Outer group leakage")
    gate = trainer.head(train, mode=True)
    base = trainer.head(train)
    calls, oof = trainer.crossfit(train)
    stats = statistics(len(d.names), d.y[calls], d.prev[calls], oof)
    plans = {"fixed": d.fixed}
    proofs = {}
    for group, rho in (("transition", 0), ("joint", 2048)):
        plans[group], proofs[group] = planner.optimize(stats, rho)
    heads, layouts, validation = {}, {}, {}
    valid_gate = probabilities(d.x[val], gate)[:, 1]
    for group, plan in plans.items():
        for variant in ("ce", "risk"):
            k = policy_key(group, variant)
            heads[k] = base if variant == "ce" else trainer.head(train, plan=plan)
            layouts[k] = plan
            p = probabilities(d.x[val], heads[k])
            for beta in BETAS:
                rows, _ = evaluate(d, val, plan, valid_gate, p, beta)
                validation[k, beta] = summarize(rows, d.y[val])

    # Lock selection and save an inference-ready fold before scoring its held-out predictions.
    winner, beta = select(validation)
    fixed_key = select({k: v for k, v in validation.items() if k[0] == "fixed_ce"})
    record = dict(test_fold=fold, validation_fold=val_fold, train_folds=sorted(map(int,set(d.fold[train]))),
                  winner=winner, beta=beta, fixed_beta=fixed_key[1], names=d.names,
                  train_steps=len(train), validation_steps=len(val), held_steps=len(test),
                  layout=layouts[winner], proofs=proofs,
                  candidates=[dict(method=k, beta=b, **s) for (k,b),s in validation.items()])
    directory = out / f"fold_{fold}"
    write(directory / "model.json", record)
    write(directory / "plans.json", plans)
    np.savez_compressed(directory / "weights.npz", gate_w=gate[0], gate_b=gate[1],
                        tool_w=heads[winner][0], tool_b=heads[winner][1])
    test_gate = probabilities(d.x[test], gate)[:, 1]
    outputs = {}
    routes = {}
    def score(k, plan, call, tool, weight=0.):
        outputs[k], routes[k] = evaluate(d, test, plan, call, tool, weight)

    score("markov", d.fixed, test_gate, markov(d, calls, test))
    score("last_text", d.fixed, probabilities(d.text[test], trainer.head(train, True, True))[:, 1],
          probabilities(d.text[test], trainer.head(train, text=True)))
    for k in heads:
        score(k, layouts[k], test_gate, probabilities(d.x[test], heads[k]))
    score("fixed_tuned", d.fixed, test_gate, probabilities(d.x[test], base), fixed_key[1])
    score("selected", layouts[winner], test_gate, probabilities(d.x[test], heads[winner]), beta)
    print(d.domain, fold, winner, beta, "test:", round(summarize(outputs["selected"],d.y[test])["call_group_hit"], 4),
          flush=True)
    return test, outputs, routes, dict(test_fold=fold, winner=winner, beta=beta, fixed_beta=fixed_key[1])


def paired(d, a, b):
    # Cluster-bootstrap users. Recompute denominators on each draw, not a mean of user ratios.
    users = len(np.unique(d.user))
    indices = np.random.default_rng(42).integers(users, size=(5000, users))
    def group(col):
        return np.bincount(d.user, weights=col)
    def ratio(field, denominator):
        j = FIELDS.index(field)
        delta = group(a[:,j]-b[:,j])
        den = group(a[:,FIELDS.index(denominator)])
        draws = delta[indices].sum(axis=1)/den[indices].sum(axis=1)
        return [float(delta.sum()/den.sum()), *map(float, np.percentile(draws,[2.5,97.5]))]
    return {k: ratio(k, denom) for k, denom in
            [("slot_ok","calls"), ("tool_top1","calls"), ("route_tokens","episodes"),
             ("repair_tokens","episodes"), ("switches","episodes"), ("episode_ok","episodes")]}


def run_domain(domain, device):
    from orchestrate_layout import Planner
    out = OUT / domain
    d, planner = Dataset(domain), Planner(domain)
    if d.names != planner.cat.names:
        raise ValueError("Catalog mismatch")
    trainer = Train(d, device)
    scores, paths, folds = {}, {}, []
    completed = np.zeros(len(d.y), dtype=int)
    for f in range(5):
        idx, results, routes, record = run_fold(trainer, planner, f, out)
        folds.append(record)
        completed[idx] += 1
        for k in results:
            if k not in scores:
                scores[k] = np.zeros((len(d.y),len(FIELDS)), dtype=np.int32)
                paths[k] = np.zeros(len(d.y), dtype=np.int16)
            scores[k][idx], paths[k][idx] = results[k], routes[k]
    if not np.all(completed==1):
        raise RuntimeError("Incomplete outer evaluation")
    report = dict(tasks_by_fold=d.split, users=len(np.unique(d.user)), names=d.names, folds=folds,
                  methods={k: summarize(v, d.y) for k,v in scores.items()},
                  paired_vs_fixed={k: paired(d,v,scores["fixed_ce"]) for k,v in scores.items()
                                   if k != "fixed_ce"}, by_teacher={}, by_user={})
    for teacher, key in enumerate(("gpt-4o", "sonnet-35-new")):
        mask = d.model == teacher
        report["by_teacher"][key] = {k:summarize(v[mask],d.y[mask]) for k,v in scores.items()}
    for u in np.unique(d.user):
        mask = d.user == u
        report["by_user"][int(u)] = {k:list(map(int,v[mask].sum(axis=0))) for k,v in scores.items()}
    report["fields"] = FIELDS
    np.savez_compressed(out / "paths.npz", fold=d.fold, task=d.task, episode=d.ep, step=d.step,
                        y=d.y, teacher=d.model, **paths)
    write(out / "report.json", report)
    return {k:v for k,v in report.items() if k != "by_user"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    if parser.parse_args().smoke:
        return smoke()
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        report = {d:run_domain(d, device) for d in DOMAINS}
    write(OUT / "summary.json", dict(domains=report, device=device, torch=torch.__version__,
                                    elapsed_seconds=time.perf_counter()-start))
    print(OUT / "summary.json")


if __name__ == "__main__":
    main()


