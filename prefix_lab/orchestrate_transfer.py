"""Whole-domain holdout: conditional tool ranking against a frozen six-group catalog."""
from dataclasses import dataclass
import math
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from orchestrate_data import ROOT, HISTORY, OUT, DOMAINS, State, read, write, prefix


READ = frozenset("get lookup list find query search fetch check".split())
STOP = frozenset(("a an the that and this for on of are me please is by can if or to "
                  "you i it with as at there be from should use this only in details need").split())
AFFIRM = frozenset("yes confirm confirmed correct proceed okay ok sure right".split())
L2 = .001


def vocab(text):
    pieces = re.findall("[a-z]+", text.lower())
    words = set()
    for token in pieces:
        if token in STOP:
            continue
        if token == "emailaddress":
            token = "email"
        if len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        words.add(token)
    return frozenset(words)


def cosine(x, y):
    return len(x & y) / math.sqrt(max(1, len(x) * len(y)))


def cover(x, y):
    return len(x & y) / max(1, len(x))


@dataclass(frozen=True)
class Tool:
    name: str
    title: frozenset
    args: frozenset
    desc: frozenset
    keys: frozenset
    verb: str
    read: bool

    @classmethod
    def parse(cls, schema):
        name = schema["name"]
        verb = name.split("_")[0]
        keys = frozenset(schema.get("parameters", {}).get("properties", {}))
        return cls(name, vocab(name), vocab(" ".join(sorted(keys))),
                   vocab(schema.get("description", "")), keys, verb, verb in READ)


def catalog(domain):
    """Only the serialized tool definitions from the fixed no-trajectory layout."""
    import json
    plan = read(ROOT / "partition" / domain / "serial" / "2560" / "plans.json")["serial"]
    schemas = {}
    for slot in plan["slots"]:
        for line in slot["prefix"].splitlines():
            if not line.startswith('{"type":"function"'):
                continue
            t = Tool.parse(json.loads(line)["function"])
            if t.name in schemas or t.name not in slot["tools"]:
                raise ValueError("Non-disjoint or malformed tool catalog")
            schemas[t.name] = t
    if set(schemas) != set(plan["skill_to_slot"]) or len(plan["slots"]) != 6:
        raise ValueError("Inventory and frozen plan disagree")
    names = sorted(schemas)
    return [schemas[n] for n in names], np.array([plan["skill_to_slot"][n] for n in names])


def prior_states(messages):
    """Yield the state just before a call. The consumer evaluates it before advancing."""
    pending = None
    s = State()
    for m in messages:
        role = m["role"]
        if role == "assistant":
            if pending is not None:
                raise ValueError("Unpaired call")
            calls = m.get("tool_calls") or []
            if calls:
                call, = calls
                pending = call["function"]["name"]
                yield s, pending
                continue
        if role == "tool":
            if m["name"] != pending:
                raise ValueError("Call and observation mismatch")
            pending = None
        s.advance(m)
    if pending is not None:
        raise ValueError("Missing observation")


def features(s, tools):
    """Schema-conditioned scorer inputs; the current tool label is never passed in."""
    u = vocab(" ".join(s.users[-1])) if s.users else frozenset()
    a = vocab(" ".join(s.replies[-1])) if s.replies else frozenset()
    intent = vocab(" ".join(w for turn in s.users for w in turn))
    obs = vocab(" ".join(s.obs))
    available = intent | obs | a
    history = {t.name: t for t in tools}
    prev = history[s.calls[-1]] if s.calls else None
    prev_key = prev.keys if prev else frozenset()
    prev_head = prev.title if prev else frozenset()
    prev_desc = prev.desc if prev else frozenset()
    first = prev is None
    after_user = s.last == "user"
    after_tool = s.last == "tool"
    confirm = bool(AFFIRM & u) and after_user
    seen_keys = frozenset().union(*(history[n].keys for n in s.calls))
    all_rows, lex = [], []
    for tool in tools:
        name, head, arg, desc = tool.name, tool.title, tool.args, tool.desc
        repeated = name in s.calls
        same = bool(prev and prev.name == name)
        query = u | a
        match = cosine(head, query)
        lex.append(.55 * match + .25 * cosine(arg, query) + .20 * cosine(desc, query))
        x = dict(
            title_user=cosine(head, u), title_reply=cosine(head, a),
            title_intent=cosine(head, intent), title_obs=cosine(head, obs),
            title_prev=cosine(head, prev_head), title_prev_doc=cosine(head, prev_desc),
            params_user=cosine(arg, u), params_reply=cosine(arg, a),
            params_intent=cosine(arg, intent), params_obs=cosine(arg, obs),
            doc_user=cosine(desc, u), doc_reply=cosine(desc, a),
            doc_intent=cosine(desc, intent), doc_obs=cosine(desc, obs),
            coverage=cover(arg, available), received=cover(tool.keys, set(s.obs)),
            seen_fields=cover(tool.keys, seen_keys), previous_fields=cover(tool.keys, prev_key),
            verb_user=tool.verb in u, verb_reply=tool.verb in a,
            verb_intent=tool.verb in intent, verb_repeated=bool(prev and prev.verb == tool.verb),
            repeated=repeated, same=same, multiuse=s.calls.count(name) > 1,
            same_after_error=same and "error" in s.obs, same_after_user=same and after_user,
            read=tool.read, first_read=first and tool.read, read_after_user=after_user and tool.read,
            read_after_read=bool(prev and prev.read and tool.read), read_after_confirmation=confirm and tool.read,
            read_done=repeated and tool.read, same_read=same and tool.read,
            read_filled=tool.read * cover(arg, available), read_title=tool.read * match,
            field_query=after_user * cosine(arg, query), title_query=after_user * match,
            title_confirm=confirm * match, field_after_call=after_tool * cosine(arg, obs),
            new_read_obs=(tool.read and not repeated) * cosine(head, obs),
            new_read_arg=(tool.read and not repeated) * cosine(arg, u),
            fresh_title=(not repeated) * cosine(head, intent),
            fresh_desc=(not repeated) * cosine(desc, intent))
        all_rows.append(tuple(x.values()))
    return all_rows, lex, list(x)


def dataset(domain):
    tools, slots = catalog(domain)
    names = [t.name for t in tools]
    rows, lexical, meta = [], [], []
    for path in sorted(HISTORY.glob("*-" + domain + ".json")):
        model = path.stem.removesuffix("-" + domain)
        for ep in read(path):
            for s, target in prior_states(ep["traj"]):
                x, lex, keys = features(s, tools)
                rows.append(x)
                lexical.append(lex)
                meta.append((names.index(target), names.index(s.calls[-1]) if s.calls else -1,
                             model, ep["info"]["task"]["user_id"]))
    y, prev, sources, users = zip(*meta)
    return dict(x=np.asarray(rows, dtype=float), lex=np.asarray(lexical), features=keys,
                names=names, slots=slots, y=np.array(y), prev=np.array(prev),
                model=np.array(sources), user=np.array(users))


def fit(source):
    x, y = source["x"], source["y"]
    n, k, width = x.shape
    flat = x.reshape(n*k, width)
    ids = np.arange(n)

    def loss(w):
        z = (flat @ w).reshape(n, k)
        val = np.mean(logsumexp(z, axis=1) - z[ids, y]) + .5 * L2 * (w @ w)
        grad = softmax(z, axis=1)
        grad[ids, y] -= 1.
        return val, flat.T @ grad.ravel()/n + L2*w

    fit = minimize(loss, np.zeros(width), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x, dict(train_loss=float(fit.fun), iterations=int(fit.nit))


def probabilities(target, weights):
    lex = softmax(target["lex"]/.2, axis=1)
    previous = lex.copy()
    seen = target["prev"] >= 0
    previous[seen] = np.eye(len(target["names"]))[target["prev"][seen]]
    return dict(lexical=lex, previous=previous, learned=softmax(target["x"] @ weights, axis=1))


def score_prefix(source, domain, messages):
    """Rank a target catalog at one decision point, conditional on tool use."""
    saved = read(OUT / "transfer.json")["directions"][source + "_to_" + domain]
    tools, slots = catalog(domain)
    x, _, keys = features(prefix(messages), tools)
    weights = np.array([saved["feature_weights"][name] for name in keys])
    scores = softmax(np.asarray(x) @ weights)
    return dict(tools={t.name: float(p) for t, p in zip(tools, scores)},
                slots=(scores @ np.eye(6)[slots]).tolist())


def indicators(p, y, slots):
    order = np.argsort(-p, axis=1, kind="stable")
    group = p @ np.eye(6)[slots]
    return dict(top1=order[:, 0] == y, top3=np.any(order[:, :3] == y[:, None], axis=1),
                slot_top1=np.argmax(group, axis=1) == slots[y],
                slot_of_top1=slots[order[:, 0]] == slots[y])


def bootstrap(users, delta):
    names, labels = np.unique(users, return_inverse=True)
    draws = np.random.default_rng(42).integers(0, len(names), size=(5000, len(names)))
    means = np.bincount(labels, weights=delta)[draws].sum(1)/np.bincount(labels)[draws].sum(1)
    return [float(delta.mean()), *map(float, np.quantile(means, [.025, .975]))]


def evaluate(source, target):
    if source["features"] != target["features"]:
        raise ValueError("Mismatched feature order")
    w, diagnostics = fit(source)
    y, slots = target["y"], target["slots"]
    probs = probabilities(target, w)
    scores = {k: indicators(p, y, slots) for k, p in probs.items()}
    shared = sorted(set(source["names"]) & set(target["names"]))
    shared_mask = np.isin(np.array(target["names"])[y], shared)
    strata = dict(all=np.ones(len(y), dtype=bool), first=target["prev"] == -1,
                  shared_name=shared_mask, target_only=~shared_mask)
    strata.update({m: target["model"] == m for m in sorted(set(target["model"]))})
    strata_report = {}
    for label, mask in strata.items():
        if mask.any():
            entry = {method: {k:float(s[mask].mean()) for k, s in vals.items()}
                     for method, vals in scores.items()}
            entry["uniform_expected"] = dict(top1=1/len(slots), top3=3/len(slots), slot_top1=1/6)
            strata_report[label] = dict(steps=int(mask.sum()), **entry)
    def compare(baseline):
        return {metric: bootstrap(target["user"], values.astype(float) - scores[baseline][metric])
                for metric, values in scores["learned"].items()}
    per_tool = {}
    for i, name in enumerate(target["names"]):
        group = y == i
        if group.any():
            per_tool[name] = dict(steps=int(group.sum()), **{
                method:float(v["top1"][group].mean()) for method,v in scores.items()})
    macro = {k:float(np.mean([item[k] for item in per_tool.values()])) for k in scores}
    return dict(source_steps=len(source["y"]), target_users=len(set(target["user"])),
                shared_names=shared, target_tool_to_slot=dict(zip(target["names"], slots.tolist())),
                source_fit=diagnostics, feature_weights=dict(zip(source["features"], w.tolist())),
                results=strata_report, per_tool_top1=per_tool, macro_recall=macro,
                learned_minus_lexical_user_ci95=compare("lexical"),
                learned_minus_previous_user_ci95=compare("previous"))


def main():
    from threadpoolctl import threadpool_limits
    data = {d: dataset(d) for d in DOMAINS}
    report = dict(scope="Conditional on historical tool steps. Zero target fitting. Fixed six groups.",
                  l2=L2, directions={})
    with threadpool_limits(limits=1):
        for src, dst in (DOMAINS, DOMAINS[::-1]):
            result = evaluate(data[src], data[dst])
            report["directions"][src+"_to_"+dst] = result
            print(src, "->", dst, result["results"]["all"], result["learned_minus_lexical_user_ci95"])
    write(OUT / "transfer.json", report)


if __name__ == "__main__":
    main()
