"""Raw policy source map, weak labels, prefix assembly and replay. No tool execution."""

import hashlib
import json
import re
import argparse
import numpy as np
from orchestrate_layout import inventory, INPUT
from partition_tau import tokenizer, length
from orchestrate_data import ROOT, read, write

HOME = ROOT / "latent"
OUT = HOME / "policy"
DOMAINS = ("retail", "airline", "car")


def digest(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()


def documents(domain):
    if domain == "car":
        from data import TOOLS, LINKS, WF, registry

        sources = {s["name"]: WF / s["path"] for s in registry["skills"]}
        return TOOLS, sources, LINKS
    schemas, _ = inventory(INPUT / domain)
    return schemas, {domain: INPUT / domain / "wiki.md"}, {domain: sorted(schemas)}


def split_source(text, target=320):
    """Contiguous source segments. Keep nested bullets and their parents together."""
    lines = text.splitlines(keepends=True)
    pieces = []
    header = lines[0].strip() == "---"
    row, title, heads = "", "", []

    def emit():
        nonlocal row
        if row:
            pieces.append((row, title))
            row = ""

    for i, line in enumerate(lines):
        match = re.match(r"^(#+)\s+(.+)", line)
        if header:
            row += line
            if i and line.strip() == "---":
                header = False
            continue
        if match:
            emit()
            level = len(match[1])
            heads = heads[: level - 1] + [match[2].strip()]
            title = " / ".join(heads)
        elif (
            row.strip()
            and line.strip()
            and (
                row.endswith("\n\n") or (re.match(r"^(?:[-*] |\d+\. )", line) and length(row + line) > target)
            )
        ):
            emit()
        row += line
    emit()
    assert "".join(s for s, _ in pieces) == text
    return pieces


def vectorize(schemas, names, texts, meta):
    from sklearn.feature_extraction.text import TfidfVectorizer

    rows = []
    for n in names:
        f = schemas[n]["function"]
        fields = " ".join(f.get("parameters", {}).get("properties", {}))
        rows.append(f"{n} {n} {fields} {f.get('description','')}")
    rows += [f"{m['title']} {m['title']} {t}" for m, t in zip(meta, texts)]
    tf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    vectors = tf.fit_transform([s.replace("_", " ").replace("-", " ") for s in rows])
    return (vectors[: len(names)] @ vectors[len(names) :].T).toarray()


def build(domain):
    schemas, sources, links = documents(domain)
    names = sorted(schemas)
    assert all(schemas[t]["function"]["name"] == t for t in names)
    tool_texts = [json.dumps(schemas[t], ensure_ascii=False, separators=(",", ":")) for t in names]
    texts = []
    meta = []
    docs = []
    core = []
    for source, file in sorted(sources.items()):
        text = file.read_bytes().decode("utf8")
        a = len(texts)
        cursor = 0
        first_subheading = 0
        for body, title in split_source(text):
            if re.match("^## ", body):
                first_subheading += 1
            idx = len(texts)
            if domain != "car" and first_subheading < 2:
                core.append(idx)
            texts.append(body)
            meta.append(
                dict(
                    doc=source,
                    start=cursor,
                    end=cursor + len(body),
                    tokens=length(body),
                    title=title,
                    sha256=digest(body),
                )
            )
            cursor += len(body)
        assert text == "".join(texts[a:])
        docs.append(
            dict(
                name=source,
                start=a,
                end=len(texts),
                sha256=digest(text),
                tokens=length(text),
                tools=sorted(links[source]),
            )
        )
    vals = vectorize(schemas, names, texts, meta)
    # Structural labels from source declarations. Unlike the training targets,
    # safety commitments below do not depend on similarity magnitude.
    structure = np.array([[n in links[m["doc"]] for m in meta] for n in names], float)
    explicit = np.array([[bool(re.search(r"\b" + re.escape(n) + r"\b", t)) for t in texts] for n in names])
    if domain == "car":
        scores = structure * (1.0 + vals + explicit.astype(float))
        empty = scores.sum(1) == 0
        scores[empty] = vals[empty]
    else:
        scores = vals + explicit.astype(float)
        scores[:, core] = 0.0
    empty = scores.sum(1) <= 0
    scores[empty] = 1.0
    assert np.isfinite(scores).all() and (scores >= 0).all()
    pack = dict(
        domain=domain,
        names=names,
        tool_texts=tool_texts,
        texts=texts,
        weak=scores.round(8).tolist(),
        meta=meta,
        documents=docs,
        core=core,
        required_by_source={d["name"]: list(range(d["start"], d["end"])) for d in docs},
        fallback="Retain every block of each required source. On unknown scope, use all sources or abstain.",
    )
    write(OUT / f"{domain}.json", pack)
    print(
        domain,
        len(names),
        len(texts),
        sum(d["tokens"] for d in docs),
        max(m["tokens"] for m in meta),
        max(map(length, tool_texts)),
        len(core),
        flush=True,
    )
    return pack


def load(domain):
    """Verify both source bytes and their positions before using a generated pack."""
    p = read(OUT / f"{domain}.json")
    schemas, sources, links = documents(domain)
    if (
        p["domain"] != domain
        or sorted(schemas) != p["names"]
        or ([json.loads(t) for t in p["tool_texts"]] != [schemas[t] for t in p["names"]])
    ):
        raise ValueError("Tool inventory mismatch")
    if [d["name"] for d in p["documents"]] != sorted(sources):
        raise ValueError("Missing or misordered source")
    cursor = 0
    for d in p["documents"]:
        name = d["name"]
        raw = sources[name].read_bytes().decode("utf8")
        if d["start"] != cursor or d["tools"] != sorted(links[name]) or digest(raw) != d["sha256"]:
            raise ValueError(f"Stale source map for {name}")
        chunks = range(cursor, d["end"])
        if list(chunks) != p["required_by_source"][name] or "".join(p["texts"][cursor : d["end"]]) != raw:
            raise ValueError(f"Incomplete source {name}")
        pos = 0
        for i in chunks:
            m, t = p["meta"][i], p["texts"][i]
            if m["doc"] != name or pos != m["start"] or raw[pos : m["end"]] != t or digest(t) != m["sha256"]:
                raise ValueError(f"Corrupt chunk {i}")
            pos = m["end"]
        cursor = d["end"]
    if cursor != len(p["texts"]) or cursor != len(p["meta"]):
        raise ValueError("Unbound text")
    return p


def normalize(x):
    x = np.asarray(x, float)
    s = x.sum(axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.min(x) < 0 or np.min(s) <= 0:
        raise ValueError("Invalid relevance weights")
    return x / s


def ids(text):
    return tokenizer().encode(text, add_special_tokens=False).ids


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


class Compiler:
    """An indivisible unit is one business section (tau) or one skill file (car).
    Learned relevance ranks these units for planning. Source closure is independent.
    """

    def __init__(self, pack):
        self.pack = pack
        self.names = pack["names"]
        self.docs = [d["name"] for d in pack["documents"]]
        self.units = []
        texts = pack["texts"]
        if pack["domain"] == "car":
            self.units = [pack["required_by_source"][d] for d in self.docs]
        else:
            for i, t in enumerate(texts):
                if i in pack["core"]:
                    continue
                if not self.units or t.startswith("## "):
                    self.units.append([])
                self.units[-1].append(i)
        if sorted(pack["core"] + sum(self.units, [])) != list(range(len(texts))):
            raise ValueError("Each source span must occur exactly once")
        self.all = tuple(range(len(self.units)))
        self.membership = np.zeros((len(texts), len(self.units)))
        self.by_doc = {d: [] for d in self.docs}
        for i, group in enumerate(self.units):
            self.membership[group, i] = 1.0
            self.by_doc[pack["meta"][group[0]]["doc"]].append(i)
        self.allowed = np.array(
            [[name in d["tools"] for d in pack["documents"]] for name in self.names], bool
        )

        def join(group):
            return "".join(texts[j] for j in group)

        self.parts = {
            "root": "<|im_start|>system\nPropose a next action. Never execute a tool. "
            "Request a full policy check before any action.\n\n" + join(pack["core"]),
            "end": "<|im_end|>\n",
            **{f"p{i}": f"Policy section {i}\n" + join(g) + "\n\n" for i, g in enumerate(self.units)},
            **{f"t{i}": f"Tool {i}\n" + s + "\n\n" for i, s in enumerate(pack["tool_texts"])},
        }
        self.ids = {k: ids(t) for k, t in self.parts.items()}
        self.size = {k: len(t) for k, t in self.ids.items()}
        self._common = {}
        self.weak = normalize(pack["weak"])

    def closure(self, required=None):
        # required must come from an external, trusted applicability map, never the probe.
        if not required or any(k not in self.by_doc for k in required):
            return self.all
        return tuple(sorted({u for k in required for u in self.by_doc[k]}))

    def path(self, menu, units, previous=(), sticky=False):
        if len(menu) == 0 or any(t < 0 or t >= len(self.names) for t in menu):
            raise ValueError("Missing or unknown tool. Abstain.")
        if any(u not in self.all for u in units):
            raise ValueError("Unknown section. Abstain.")
        fresh = [f"p{i}" for i in units] + [f"t{i}" for i in menu]
        if len(set(fresh)) != len(fresh):
            raise ValueError("Duplicate block")
        if sticky:
            # Reuse only a contiguous run of still-required units. No extra tools.
            keep = []
            for k in previous[1:-1]:
                if k not in fresh:
                    break
                keep.append(k)
            fresh = keep + [k for k in fresh if k not in keep]
        return ("root", *fresh, "end")

    def cost(self, path, prev=()):
        static = sum(self.size[k] for k in path)
        common = 0
        for u, v in zip(path, prev):
            if u == v:
                common += self.size[u]
            else:
                if (u, v) not in self._common:
                    n = lcp(self.ids[u], self.ids[v])
                    if n == min(self.size[u], self.size[v]):
                        raise ValueError("Unit tokens are not prefix-free")
                    self._common[u, v] = n
                common += self._common[u, v]
                break
        return static, static - common

    def render(self, menu, proposal, required=None, history="", budget=4096, previous=()):
        """Pre-tokenized proposal, untrusted dynamic tail, and independent closure.
        The caller must authenticate required. A budget miss never truncates a clause.
        """
        full = self.closure(required)
        partial = self.path(menu, proposal, previous, True)
        if self.pack["domain"] == "car" and not self.allowed[np.ix_(menu, full)].any(axis=1).all():
            full = self.all
        guard = self.path(menu, full, previous, False)

        def materialize(path):
            text = "".join(self.parts[k] for k in path)
            tokens = [j for k in path for j in self.ids[k]]
            if ids(text) != tokens:
                raise ValueError("Tokenizer split drift")
            return dict(path=path, text=text, ids=tokens, within_budget=len(tokens) + len(tail) <= budget)

        tail = ids(history)
        a, b = materialize(partial), materialize(guard)
        return dict(
            proposal=a,
            check=b,
            tail_ids=tail,
            missing=sorted(set(full) - set(proposal)),
            abstain=not (a["within_budget"] and b["within_budget"]),
            execution_authorized=False,
        )


def verify(domain):
    c = Compiler(load(domain))
    groups = list(c.all)
    menu = list(range(len(c.names)))
    p = c.render(menu, groups[:1], history="user request", budget=1)
    q = c.render(menu[::-1], groups[::-1], required=["UNKNOWN"], previous=p["proposal"]["path"])
    assert p["abstain"] and q["check"]["path"] == c.path(menu[::-1], groups)
    if domain == "car":
        unbound = np.flatnonzero(~c.allowed.any(axis=1))
        if len(unbound):
            fallback = c.render([int(unbound[0])], groups[:1], required=c.docs[:1])
            assert fallback["abstain"] and len(fallback["missing"]) == len(groups) - 1
    for a, b in ((p["proposal"], q["proposal"]), (q["check"], p["proposal"])):
        n, delta = c.cost(a["path"], b["path"])
        assert n == len(a["ids"]) and delta == n - lcp(a["ids"], b["ids"])
    return dict(
        tools=len(menu),
        documents=len(c.docs),
        blocks=len(c.pack["texts"]),
        core_blocks=len(c.pack["core"]),
        units=len(c.units),
        policy_tokens=sum(x["tokens"] for x in c.pack["documents"]),
        all_static_tokens=len(p["check"]["ids"]),
        round_trip=True,
    )


class Replay:
    """Append paths to a block trie. Reuse is charged only against the last path."""

    def __init__(self, compiler):
        self.c = compiler
        self.trie = [{}]
        self.prev = ()
        self.episode = None
        self.rows = []
        self.block_tokens = 0
        self.paths = set()

    def push(self, episode, menu, units, sticky=False, path=None):
        c = self.c
        old = self.prev if self.episode == episode else ()
        reference = c.path(menu, units, old, sticky)
        if path is None:
            path = reference
        elif sorted(reference) != sorted(path) or path[0] != "root" or path[-1] != "end":
            raise ValueError("Changed menu or source set")
        n, delta = c.cost(path, old)
        self.rows.append((n, delta, len(menu), len(units), bool(old) and old != path, not old))
        node = 0
        for part in path:
            nxt = self.trie[node].get(part)
            if nxt is None:
                nxt = self.trie[node][part] = len(self.trie)
                self.trie.append({})
                self.block_tokens += c.size[part]
            node = nxt
        self.paths.add(path)
        self.prev, self.episode = path, episode

    def report(self, bench=None):
        n, d, tools, units, switch, cold = np.asarray(self.rows, float).T
        info = dict(
            requests=len(n),
            cold=int(cold.sum()),
            static=n.mean(),
            static_p95=np.quantile(n, 0.95),
            new_static=d.mean(),
            lcp=(n - d).mean(),
            rewrite_fraction=d.sum() / n.sum(),
            mean_tools=tools.mean(),
            mean_units=units.mean(),
            switch_rate=switch.mean(),
            fit_4096=(n <= 4096).mean(),
            fit_8192=(n <= 8192).mean(),
            fit_16384=(n <= 16384).mean(),
            trie_nodes=len(self.trie),
            paths=len(self.paths),
            trie_tokens=self.block_tokens,
            independent_path_tokens=sum(sum(self.c.size[k] for k in p) for p in self.paths),
        )
        if bench:
            info["proxy_prompt_ms_32"] = (
                bench["intercept_ms"]
                + bench["ms_per_new_token"] * (d.mean() + 32)
                + bench["switch_ms"] * switch.mean()
            )
        return info


def softmax(x):
    x = np.asarray(x, float)
    return normalize(np.exp(x - x.max(axis=-1, keepdims=True)))


def top_mass(scores, target):
    ids = np.argsort(-scores, kind="stable")
    n = min(len(scores), 1 + np.searchsorted(np.cumsum(scores[ids]), target))
    return sorted(map(int, ids[:n]))


def tau_inputs(domain, c):
    """One row per assistant decision in the original trace order, using only its test fold."""
    with np.load(ROOT / "scoped" / domain / "steps.npz") as rows:
        episode, fold, labels, user = rows["episode"], rows["fold"], rows["y"], rows["user"]
        if rows["names"].tolist() != c.names:
            raise ValueError("Inventory map changed")
    with np.load(HOME / "sets" / f"{domain}.npz") as f:
        sets = dict(f)
    valid = sets["valid"]
    if not np.array_equal(labels >= 0, valid):
        raise ValueError("Replay requires every held-out tool-call row and no other row")
    links = {}
    scores = np.zeros((len(labels), len(c.names)))
    policy = np.zeros((len(labels), len(c.pack["texts"])))
    for j in np.unique(fold):
        with np.load(HOME / domain / f"fold{j}.npz") as f:
            ix = valid & (fold == j)
            splits = (~np.isin(fold, [j, (j + 1) % 5]), fold == (j + 1) % 5, fold == j)
            for key, sel in zip(("train", "cal", "test"), splits):
                if not np.array_equal(np.flatnonzero(sel), f[key]) or np.isin(user[sel], user[~sel]).any():
                    raise ValueError("Invalid split or user leakage")
            links[j] = normalize(f["link"])
            if links[j].shape != c.weak.shape:
                raise ValueError("Mismatched link dimensions")
            raw = f["hpolicy"]
            for k, row in enumerate(links[j]):
                train = splits[0] & (labels == k)
                if train.any() and not np.allclose(row, softmax(raw[train]).mean(0), atol=1e-5):
                    raise ValueError("Links differ from training-only aggregation")
            scores[ix] = f["tool"][ix]
            policy[ix] = raw[ix]
    return episode, fold, labels, links, softmax(scores), softmax(policy), sets


def tau_replay(c, inputs, suffix, bench=None):
    episode, fold, labels, links, prob, hpolicy, sets = inputs
    mask, orders, focus = (sets[key + suffix] for key in ("mask", "order", "focus"))
    keys = [
        "full_catalog",
        "guard_sorted",
        "guard_menu",
        "lexical_one",
        "learned_one",
        "learned_80mass",
        "learned_80mass_sticky",
        "learned_80mass_then_guard",
    ]
    meter = {k: Replay(c) for k in keys}
    metrics = {k: [] for k in keys[:-1]}
    all_tools = list(range(len(c.names)))
    weak_section = normalize(c.weak @ c.membership)
    for i in np.flatnonzero(sets["valid"]):
        episode_id = int(episode[i])
        menu = [int(j) for j in orders[i] if j >= 0]
        if sorted(menu) != np.flatnonzero(mask[i]).tolist():
            raise ValueError("Order changes the conformal set")
        weights = normalize(prob[i, menu])
        projected = weights @ links[fold[i]][menu]
        weak = weights @ weak_section[menu]
        relevance = normalize((hpolicy[i] + projected) @ c.membership)
        narrow = top_mass(relevance, 0.8)
        variants = {
            "full_catalog": (all_tools, c.all),
            "guard_sorted": (sorted(menu), c.all),
            "guard_menu": (menu, c.all),
            "lexical_one": (menu, [int(weak.argmax())]),
            "learned_one": (menu, [int(relevance.argmax())]),
            "learned_80mass": (menu, narrow),
            "learned_80mass_sticky": (menu, narrow),
        }
        for key, (tools, units) in variants.items():
            meter[key].push(episode_id, tools, units, sticky=key.endswith("_sticky"))
            # Evaluation only. The weak lexical target is a proxy, not a policy annotation.
            y = int(labels[i])
            truth = weak_section[y]
            metrics[key].append(
                (y in tools, int(truth.argmax()) in units, truth[list(units)].sum(), len(units) == len(c.all))
            )
        paired = meter["learned_80mass_then_guard"]
        paired.push(episode_id, menu, narrow, sticky=True)
        paired.push(episode_id, menu, c.all)
    results = {}
    for k, m in meter.items():
        r = m.report(bench)
        if k in metrics:
            r.update(
                zip(
                    ("tool_recall", "weak_top_section", "weak_mass", "all_sections"),
                    np.mean(metrics[k], axis=0),
                )
            )
        else:
            r["new_static_per_decision"] = 2 * r["new_static"]
            if bench:
                r["proxy_prompt_ms_per_decision_32_each"] = 2 * r["proxy_prompt_ms_32"]
        results[k] = r
    return dict(focus_share=focus[sets["valid"]].mean(), layouts=results)


def replay_tau(domain, bench):
    c = Compiler(load(domain))
    inputs = tau_inputs(domain, c)
    return {k: tau_replay(c, inputs, suffix, bench) for k, suffix in (("90", ""), ("80", "80"))}


def doc_probability(c, link, restrict):
    # Mean density removes the prior favoring long documents with many blocks.
    prob = normalize(link) @ c.membership / c.membership.sum(0)
    if restrict:
        prob *= c.allowed | ~c.allowed.any(1, keepdims=True)
    return normalize(prob)


def cover(c, menu, prob=None):
    """Exact DP over subsets of the *given* tools. No task or skill labels are inputs.
    A missing declaration expands the scope to every source. This algorithm recovers
    possible document sets, not a trusted applicability certificate.
    """
    incidence = c.allowed[list(menu)]
    if len(menu) == 0 or not incidence.any(axis=1).all():
        return c.all
    covers = [sum(1 << int(t) for t in np.flatnonzero(col)) for col in incidence.T]
    target = (1 << len(menu)) - 1
    scores = prob[list(menu)].sum(0) if prob is not None else None
    best = {0: (0, 0.0, ())}
    for u in np.flatnonzero(covers):
        i = int(u)
        # Minimal total footprint or minimal cardinality with relevance tie break.
        a, b = (c.size[f"p{i}"], 0.0) if scores is None else (1, -scores[i])
        mask = int(covers[i])
        for used, (cost, sub, chosen) in tuple(best.items()):
            nxt = used | mask
            candidate = (cost + a, sub + b, chosen + (i,))
            if nxt not in best or candidate < best[nxt]:
                best[nxt] = candidate
    return best[target][-1]


def replay_car(transfer):
    """Conditional association benchmark. The selected tool names are supplied."""
    from data import refs

    c = Compiler(load("car"))
    split = read(ROOT / "split.json")
    assert set(split["dev"]).isdisjoint(split["pool"])
    cases = refs(set(split["pool"]))
    assert len(cases) == len(split["pool"])
    rows = []
    for episode, row in cases.items():
        for turn in row["turns"]:
            calls = [(c.names.index(x["name"]), c.docs.index(x["skill"])) for x in turn["calls"]]
            gold = {c.docs.index(s) for s in turn["skills"]}
            assert {u for _, u in calls} == gold
            rows.append((episode, tuple(sorted({i for i, _ in calls})), gold, calls))
    variants = {"lexical": c.weak}
    if transfer is not None:
        if transfer.shape != c.weak.shape:
            raise ValueError("Mismatched transfer model")
        variants["transfer"] = transfer
    probs = {k: doc_probability(c, v, True) for k, v in variants.items()}
    names = ["all_sources", "registry_union", "min_tokens", *probs, "oracle"]
    meters = {k: Replay(c) for k in names}
    matched = {k: [] for k in names}
    split_load = []
    cached = {}
    for episode, menu, gold, calls in rows:
        if menu not in cached:
            allowed = c.allowed[list(menu)]
            scope = tuple(map(int, np.flatnonzero(allowed.any(0)))) if allowed.any(1).all() else c.all
            cached[menu] = dict(
                all_sources=c.all,
                registry_union=scope,
                min_tokens=cover(c, menu),
                **{k: cover(c, menu, v) for k, v in probs.items()},
            )
        for name, units in dict(cached[menu], oracle=tuple(sorted(gold))).items():
            meters[name].push(episode, menu, units, sticky=True)
            matched[name].append(
                (set(units) == gold, gold <= set(units), len(gold.intersection(units)) / len(gold))
            )
        # Oracle subagent lower bound. Use only the schemas actually called by each skill.
        sub = [c.cost(c.path(sorted({t for t, u in calls if u == s}), [s]))[0] for s in gold]
        split_load.append((max(sub), sum(sub)))
    results = {}
    for name, meter in meters.items():
        r = meter.report()
        a = np.asarray(matched[name])
        r.update(zip(("exact_set", "source_recall_all", "mean_source_recall"), a.mean(0)))
        n = np.asarray(meter.rows)[:, 0]
        r["all_sources_and_fit_4096"] = np.mean((a[:, 1] == 1) & (n <= 4096))
        results[name] = r

    calls = [(eid, t, s) for eid, _, _, pairs in rows for t, s in pairs]
    choices = {"registry_union": None}
    for key, v in variants.items():
        choices[key + "_raw"] = doc_probability(c, v, False)
        choices[key + "_declared"] = probs[key]
    single = {}
    for name, prob in choices.items():
        for k in (1,) if prob is None else (1, 3):
            meter = Replay(c)
            hits = []
            for episode, t, gold in calls:
                if prob is None or not c.allowed[t].any():
                    units = tuple(map(int, np.flatnonzero(c.allowed[t]))) or c.all
                else:
                    idx = np.argsort(-prob[t], kind="stable")
                    units = tuple(sorted(int(j) for j in idx[:k] if prob[t, j] > 0))
                meter.push(episode, [t], units, sticky=True)
                hits.append(gold in units)
            r = meter.report()
            r["source_recall"] = np.mean(hits)
            r["source_and_fit_4096"] = np.mean(np.asarray(hits) & (np.asarray(meter.rows)[:, 0] <= 4096))
            single[name if prob is None else f"{name}_top{k}"] = r
    peak, total = np.asarray(split_load).T
    random_recall = {
        f"top{k}": np.mean(
            [min(1, k / c.allowed[t].sum()) if c.allowed[t].any() else 1.0 for _, t, _ in calls]
        )
        for k in (1, 3)
    }
    return dict(
        episodes=len(cases),
        turns=len(rows),
        calls=len(calls),
        oracle_skill_tree=evaluate_tree(c, calls),
        uniform_declared_expected=random_recall,
        unique_menus=len(cached),
        undeclared_tools=int((~c.allowed.any(1)).sum()),
        undeclared_calls=sum(int(not c.allowed[t].any()) for _, t, _ in calls),
        turn_given_tools=results,
        single_given_tool=single,
        oracle_split=dict(
            mean_peak=peak.mean(),
            mean_total=total.mean(),
            fit_4096=(peak <= 4096).mean(),
            fit_8192=(peak <= 8192).mean(),
        ),
    )


def skill_tree(c):
    """Greedy bottom-up clustering by exact shared token volume. No trace input.
    A parent's labels are the intersection of all descendant block sets, minus
    the labels already emitted by ancestors. No text synthesis or KV splicing.
    """
    menus = {i: np.flatnonzero(c.allowed[:, i]).tolist() for i in c.all}
    plain = {i: c.path(t, [i]) for i, t in menus.items()}
    leaves = {i: set(p[1:-1]) for i, p in plain.items()}
    forest = {(i,): (leaves[i], []) for i in c.all}
    from itertools import combinations

    while len(forest) > 1:

        def gain(pair):
            a, b = pair
            common = forest[a][0] & forest[b][0]
            return sum(c.size[x] for x in common)

        a, b = max(combinations(sorted(forest), 2), key=gain)
        left, right = forest.pop(a), forest.pop(b)
        forest[tuple(sorted(a + b))] = (left[0] & right[0], [(a, left), (b, right)])
    paths = {}

    def walk(indices, node, prefix):
        common, children = node
        blocks = sorted(common - set(prefix), key=lambda k: (k[0], int(k[1:])))
        path = prefix + tuple(blocks)
        if children:
            return dict(blocks=blocks, children=[walk(sub, n, path) for sub, n in children])
        (i,) = indices
        paths[i] = ("root", *path, "end")
        return dict(blocks=blocks, source=c.docs[i])

    tree = walk(c.all, next(iter(forest.values())), ())
    for i, route in paths.items():
        assert set(route) == set(plain[i]) and len(route) == len(plain[i])
        assert ids("".join(c.parts[k] for k in route)) == [j for k in route for j in c.ids[k]]
    return tree, paths, menus, plain


def evaluate_tree(c, calls):
    tree, paths, menus, plain = skill_tree(c)
    results = {}
    degree = c.allowed.sum(1)

    def tools_first(order):
        return {
            i: ("root", *(f"t{j}" for j in sorted(t, key=order)), f"p{i}", "end") for i, t in menus.items()
        }

    for label, layout in (
        ("policy_first", plain),
        ("tool_first", tools_first(None)),
        ("degree_first", tools_first(lambda j: (-degree[j], j))),
        ("hoisted", paths),
    ):
        m = Replay(c)
        # Separate diagnostic only: given the same oracle skill sequence to both.
        for episode, _, i in calls:
            m.push(episode, menus[i], [i], path=layout[i])
        results[label] = m.report()
    # A worked example selected after compiling, never an input to the clustering.
    labels = ["navigation-start", "navigation-add-waypoint", "navigation-replace-waypoint"]
    leaves = [c.docs.index(k) for k in labels]
    a, b, h = (paths[i] for i in leaves)
    shared = a[: min(lcp(a, b), lcp(a, h))]

    def detail(blocks):
        return [
            dict(
                id=x,
                tokens=c.size[x],
                tool=c.names[int(x[1:])] if x.startswith("t") else None,
                raw=c.parts[x],
            )
            for x in blocks
        ]

    example = dict(
        shared=detail(shared),
        shared_tokens=sum(c.size[x] for x in shared),
        branches={c.docs[i]: detail(paths[i][len(shared) :]) for i in leaves},
        transition=f"{labels[0]} -> {labels[1]}",
        new_static_before=c.cost(plain[leaves[1]], plain[leaves[0]])[1],
        new_static_after=c.cost(b, a)[1],
    )
    write(OUT / "navigation_example.json", example)
    write(
        OUT / "car_tree.json",
        dict(root="root", tree=tree, tail="end", block_text=c.parts, block_tokens=c.size),
    )
    results["example"] = {k: v for k, v in example.items() if k not in ("shared", "branches")}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Write source maps before extracting embeddings"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check round trips, fallback and token boundaries"
    )
    parser.add_argument(
        "--replay", action="store_true", help="Use trained fold, calibration and transfer outputs"
    )
    args = parser.parse_args()
    if args.prepare:
        for d in DOMAINS:
            build(d)
    if args.verify or args.replay:
        audit = {d: verify(d) for d in DOMAINS}
        print(audit, flush=True)
    if args.replay:
        bench = read(HOME / "bench" / "report.json")
        for domain in DOMAINS:
            source = hashlib.sha256((OUT / f"{domain}.json").read_bytes()).hexdigest()
            if read(HOME / domain / "doc_source.json")["source"] != source:
                raise ValueError("Regenerate embeddings from current source map")
        report = dict(
            audit=audit,
            metric="Static Qwen token IDs only. One slot per episode. No actions.",
            notes="Skill and tool labels used only in the stated conditional or oracle analyses. "
            "Projection is planning-only. See README.md for controls.",
        )
        for d in DOMAINS:
            r = replay_car(np.load(HOME / "car" / "link.npy")) if d == "car" else replay_tau(d, bench)
            write(OUT / f"{d}_report.json", r)
            report[d] = r
            print(d, "replayed", flush=True)
        write(OUT / "report.json", report)
    if not (args.prepare or args.verify or args.replay):
        parser.print_help()


if __name__ == "__main__":
    main()
