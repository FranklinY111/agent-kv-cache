"""Transfer a layout from source endpoint relations, without target-domain traces."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits

from orchestrate_data import HISTORY, ROOT, OUT, DOMAINS, read, write
from orchestrate_layout import Planner
from orchestrate_transfer import catalog, cosine, cover, L2, bootstrap
from orchestrate_model import layout, advance


def sequences(domain):
    users, seqs = [], []
    for p in sorted(HISTORY.glob("*-"+domain+".json")):
        for ep in read(p):
            users.append(ep["info"]["task"]["user_id"])
            seqs.append([m["name"] for m in ep["traj"] if m["role"] == "tool"])
    return users, seqs


def masses(names, seqs):
    ix = {t: j for j,t in enumerate(names)}
    first = np.zeros(len(names))
    pairs = np.zeros((len(names), len(names)))
    for row in seqs:
        if row:
            first[ix[row[0]]] += 1
        for a,b in zip(row, row[1:]):
            pairs[ix[a], ix[b]] += 1
    n = first.sum()+pairs.sum()
    if n == 0:
        raise ValueError("No calls")
    return first/n, pairs/n


def design(tools):
    # Equivariant to candidate ordering. No domain or endpoint identity features.
    def endpoint(x):
        return [float(x.read), min(len(x.keys), 6)/6, not x.keys,
                sum(k.endswith("_id") for k in x.keys)/max(1,len(x.keys)),
                len(x.title)/5, len(x.desc)/40, cosine(x.title, x.args),
                np.mean([cover(y.args, x.title) for y in tools if y != x]),
                np.mean([cosine(y.title, x.title) for y in tools if y != x])]
    one = [endpoint(t) for t in tools]
    pairs = [one[i]+one[j]+[a == b, a.verb == b.verb, a.read and b.read,
             a.read and not b.read, a == b and a.read, cosine(a.title,b.title),
             cosine(a.desc,b.desc), cosine(a.keys,b.keys), cover(b.args,a.title),
             cover(b.title,a.desc), cover(b.args,a.desc), cover(b.title,a.args),
             cover(b.keys,a.keys), a.read*cover(b.args,a.title)]
             for i,a in enumerate(tools) for j,b in enumerate(tools)]
    return np.asarray(one, float), np.asarray(pairs, float)


def train(x, mass):
    label = mass.ravel()/mass.sum()
    def loss(w):
        z = x@w
        return (logsumexp(z) - label@z + L2*(w@w)/2,
                x.T@(softmax(z)-label) + L2*w)
    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x


def compile_transfer(src, dst):
    src_tools, _ = catalog(src)
    dst_tools, _ = catalog(dst)
    names = [t.name for t in dst_tools]
    a,b = masses([t.name for t in src_tools], sequences(src)[1])
    x,z = design(src_tools)
    w,v = train(x,a),train(z,b)
    x,z = design(dst_tools)
    n = len(names)
    first = a.sum()*softmax(x@w)
    edges = b.sum()*softmax(z@v).reshape(n,n)
    frozen = ROOT/"partition"/dst/"serial"
    start, prior = masses(names, read(frozen/"workflows.json"))
    planner = Planner(dst)
    assert planner.cat.names == names
    plans = {"frozen": read(frozen/"2560"/"plans.json")["serial"]}
    proofs = {}
    for name, weight in (("prior",0.), ("mix",.5), ("learned",1.)):
        p = (1-weight)*start + weight*first
        m = (1-weight)*prior + weight*edges
        # Planner uses [destination, previous], masses() uses [previous, next].
        stats = (p+m.sum(axis=0), m.T, np.zeros_like(m))
        plans[name], proofs[name] = planner.optimize(stats, 0)
    write(OUT/dst/"topology_from_source.json",
          dict(source=src, target=dst, names=names, start_weights=w.tolist(), pair_weights=v.tolist(),
               first=first.tolist(), previous_next=edges.tolist(), plans=plans, proofs=proofs))
    return plans


def replay(plan, names, seqs):
    groups, sizes = layout(plan, names)
    mapping = dict(zip(names, groups))
    scores = []
    for seq in seqs:
        resident, tokens, switches = -1, 0, 0
        for t in seq:
            resident, cost, changed = advance(resident, mapping[t], sizes, plan["trunk"])
            tokens += cost
            switches += changed
        scores.append([tokens, switches, tokens+512*switches])
    return np.asarray(scores)


def run(src,dst):
    plans = compile_transfer(src,dst)
    users,seqs = sequences(dst)  # target task sequences first read after layout freeze
    names = sorted(plans["prior"]["skill_to_slot"])
    table = {}
    base = replay(plans["frozen"], names, seqs)
    for k,plan in plans.items():
        values = replay(plan,names,seqs)
        results = {}
        for j,key in enumerate(("static_tokens","switches","score")):
            results[key] = dict(mean=float(values[:,j].mean()),
                                delta_ci95=bootstrap(users, values[:,j]-base[:,j]))
        table[k] = results
        print(src, dst, k, values.mean(axis=0).round(3), np.round(results["static_tokens"]["delta_ci95"],2))
    return dict(episodes=len(seqs), calls=sum(map(len,seqs)), methods=table)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        report = {src+"_to_"+dst: run(src, dst) for src,dst in (DOMAINS,DOMAINS[::-1])}
    write(OUT/"topology.json",report)
