"""CPU-only four-domain retrieval. The router receives a string, never evaluation labels."""
import argparse
from functools import lru_cache
import json
import re
import time
import numpy as np

from data import OUT, SKILLS, TOOLS, LINKS, groups, refs, write
from orchestrate_layout import INPUT, inventory
from scoped_probe import history, read

HOME = OUT / "joint" / "workload"
TEL = HOME.parent / "telecom" / "catalog.json"
TAU = ("retail", "airline")


def tau_cases(domain):
    """Reuse pre-existing task-balanced sample, without selecting on any model output."""
    records = [r for p in sorted((OUT / "partition_inputs" / "history").glob("*-"+domain+".json"))
               for r in read(p)]
    for meta in read(OUT / "scoped" / "probe" / "sample.json"):
        if meta["domain"] != domain:
            continue
        traj = records[meta["episode"]]["traj"]
        pos = [i for i, m in enumerate(traj) if m["role"] == "assistant"][meta["step"]]
        text = history(traj[:pos]).rsplit("\n\nWhich available function", 1)[0]
        fn = traj[pos]["tool_calls"][0]["function"]
        assert fn["name"] == meta["expected"] and "User: " in text
        args = fn["arguments"]
        yield dict(id=f'{domain}-{meta["index"]}', domain=domain,
                   text=text, docs=[domain], tool=fn["name"],
                   args=json.loads(args) if isinstance(args,str) else args,
                   source=f'τ-bench {meta["model"]} task {meta["task"]} trial {meta["trial"]} step {meta["step"]}')


@lru_cache(maxsize=1)
def corpus():
    return groups()


def car_cases(partition):
    """The first action is one reference among possibly several correct orderings."""
    assert partition in ("dev","pool")
    task_ids = read(OUT / "split.json")[partition]
    rows = refs(set(task_ids))
    for task_id in task_ids:
        row = rows[task_id]
        utterances = next(s for s in corpus()[task_id] if s["variant_id"] == 1)
        past = []
        for j, (msg, turn) in enumerate(zip(utterances["user_turns"], row["turns"], strict=True)):
            first = turn["calls"][0]
            docs = sorted(set(turn["skills"]))
            assert first["skill"] in docs and first["name"] in LINKS[first["skill"]]
            past.append("User: "+msg)
            yield dict(id=f'car-{task_id}-v1-{j}', domain="car",
                       text="\n".join(past), docs=docs, tool=first["name"], args=first["kwargs"],
                       source=f'TRACE cockpit {partition} {utterances["case_id"]} turn {j+1}, first action')
            past.append("Assistant: "+turn["reference_reply"])


def ordered_car():
    """Front-load one example of each available single skill, then all remaining turns."""
    rows = list(car_cases("pool"))
    priority = ("navigation-start", "navigation-add-waypoint", "navigation-replace-waypoint")
    seen = set()
    for doc in (*priority, *sorted(set(SKILLS)-set(priority))):
        first = next((r for r in rows if r["docs"] == [doc]), None)
        if first is not None:
            seen.add(first["id"])
            yield first
    yield from (row for row in rows if row["id"] not in seen)


def build_base():
    return [row for d in TAU for row in tau_cases(d)] + list(ordered_car())


def telecom_cases():
    # Illustrative requests only. Contacts and account IDs are fictional.
    questions = (
        ("I can't get mobile data to work. The phone number on my line is 202-555-0101.",
         "get_customer_by_phone", dict(phone_number="202-555-0101")),
        ("My bill is overdue and my line is suspended. Can you help me pay? My customer ID is C00042.",
         "get_customer_by_id", dict(customer_id="C00042")),
        ("I'd like to see my monthly plan options. My name is Alex Example, born 1990-04-16.",
         "get_customer_by_name", dict(full_name="Alex Example", dob="1990-04-16")),
        ("I just changed phones and my eSIM won't activate. My number is 202-555-0125.",
         "get_customer_by_phone", dict(phone_number="202-555-0125")),
    )
    for i, (text, tool, args) in enumerate(questions,1):
        yield dict(id=f"telecom-handwritten-{i}",domain="telecom",text="User: "+text,
                   docs=["telecom"],tool=tool,args=args,
                   source="Handwritten synthetic identity-lookup scenario based on τ² telecom policy, no official trajectory")


def documents():
    # Model construction never reads held-out case IDs or labels. Schema descriptions are public.
    content = {}
    for name in TAU:
        tools, policy = inventory(INPUT/name)
        content[name] = (policy, tools)
    tel = read(TEL)
    content["telecom"] = (tel["policy"], tel["schemas"])
    for name in sorted(SKILLS):
        content[name] = (SKILLS[name], {t: TOOLS[t] for t in LINKS[name]})
    return content


def terms(s):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    result = []
    for part in re.findall(r"[a-z]+|[\u3400-\u9fff]+", s.lower()):
        if part.isascii():
            if len(part)>1 and part not in ENGLISH_STOP_WORDS:
                result.append(part)
        else:
            for k in (2,3):
                result.extend(part[i:i+k] for i in range(len(part)-k+1))
    return result


def question(text):
    lines = text.rsplit("User: ",1)[-1].splitlines()
    return lines[0] if lines else ""


def describe(name, policy, tools):
    def describe_tool(spec):
        fn = spec["function"]
        return " ".join([fn["name"],fn.get("description",""),*fn.get("parameters",{}).get("properties",{})])
    return "\n".join([name,policy,*map(describe_tool, tools.values())])


class Router:
    """Cosine retrieval over public catalogs and optional development examples only."""
    def __init__(self, use_dev=True, catalog=None, wide=False):
        from sklearn.feature_extraction.text import TfidfVectorizer
        catalogs = documents() if catalog is None else catalog
        if not catalogs:
            raise ValueError("No documents")
        self.names = tuple(catalogs)
        self.wide = wide
        self.tools = {k:set(v[1]) for k,v in catalogs.items()}
        examples = [r for r in car_cases("dev") if set(r["docs"]) <= set(catalogs)] if use_dev else []
        self.examples = [question(r["text"]) for r in examples]
        self.training = {r["id"] for r in examples}
        self.labels = np.array([[name in r["docs"] for name in self.names] for r in examples],dtype=float)
        docs = [describe(name,*catalogs[name]) for name in self.names]
        self.tfidf = TfidfVectorizer(analyzer=terms,sublinear_tf=True,norm="l2")
        self.matrix = self.tfidf.fit_transform(docs+self.examples).T.tocsr()

    def route(self, text):
        # Only text is observed. No domain name, candidate ID, reference tool or validation target.
        if not isinstance(text,str):
            raise TypeError("Expected a visible history string")
        current = question(text)
        # Preserve topic and call history when the current text only says "yes".
        prev = text.rsplit("User: ",1)[0] if "User: " in text else ""
        vec = self.tfidf.transform([current,prev])
        similarity = (vec @ self.matrix).toarray()
        n = len(self.names)
        public = similarity[0,:n] + .45*similarity[1,:n]
        # Public lexical retrieval for catalogs with no labeled examples.
        # A matching dev example competes as one more document.
        nearest = similarity[0,n:]
        if len(nearest) and nearest.max() > public.max():
            ix = np.argsort(-nearest,kind="stable")[:9]
            w = nearest[ix]**2
            p = w@self.labels[ix]/w.sum()
            rank = np.argsort(-p,kind="stable")
            cutoff = .20 if self.wide else .50
            return [self.names[j] for j in rank if p[j]>=min(cutoff,p[rank[0]])]
        if public.max()<=0:
            return []
        if self.wide:
            return [self.names[j] for j in np.argsort(-public,kind="stable")[:2] if public[j]>0]
        return [self.names[int(public.argmax())]]


def validate(rows, catalogs):
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Case ID collision")
    for row in rows:
        if not row["text"].strip() or not row["docs"] or not isinstance(row["args"],dict):
            raise ValueError(row["id"])
        if not set(row["docs"])<=set(catalogs):
            raise ValueError(row["docs"])
        if not any(row["tool"] in catalogs[k][1] for k in row["docs"]):
            raise ValueError("Tool outside declared scope")
    pool_ids = set(read(OUT/"split.json")["pool"])
    train_ids = set(read(OUT/"split.json")["dev"])
    if len(pool_ids)!=700 or len(train_ids)!=300 or pool_ids&train_ids:
        raise ValueError("Task IDs cross the split")


def evaluate(rows,model,development):
    def measure(subset):
        if not subset:
            return dict(n=0)
        visible = np.asarray([s["width"] for s in subset])
        lat = np.asarray([s["ms"] for s in subset])
        def rate(key):
            return sum(s[key] for s in subset)/len(subset)
        return dict(n=len(subset),hits=sum(s["covered"] for s in subset),
                    exact=rate("exact"),covered=rate("covered"),tool=rate("tool"),
                    fallback=sum(s["fallback"] for s in subset),
                    covered_with_global_fallback=rate("after_fallback"),
                    mean_documents=float(visible.mean()),
                    mean_documents_if_global_fallback=float(np.where(visible,visible,len(model.names)).mean()),
                    p50_ms=float(np.median(lat)),p95_ms=float(np.quantile(lat,.95)))
    history = {r["text"] for r in development}
    current = {question(s) for s in history}
    out = []
    for row in rows:
        t0 = time.perf_counter_ns()
        pred = model.route(row["text"])
        ms = (time.perf_counter_ns()-t0)/1.e6
        # Evaluate only after prediction. Tool names are domain-qualified because
        # the τ catalogs contain homonyms. An empty list requests global fallback.
        truth = set(row["docs"])
        ok = truth <= set(pred)
        tool = any(row["tool"] in model.tools[doc] and
                   (doc in SKILLS if row["domain"]=="car" else doc==row["domain"])
                   for doc in pred)
        out.append(dict(id=row["id"],domain=row["domain"],pred=pred,width=len(pred),ms=ms,
                        exact=truth==set(pred),covered=ok,tool=tool,fallback=not pred,
                        after_fallback=ok or not pred,single=len(truth)==1,
                        seen_history=row["text"] in history,
                        seen_utterance=question(row["text"]) in current))
    car = [s for s in out if s["domain"]=="car"]
    groups = {d:measure([s for s in out if s["domain"]==d]) for d in (*TAU,"telecom","car")}
    groups.update(car_single=measure([s for s in car if s["single"]]),
                  car_multi=measure([s for s in car if not s["single"]]),
                  car_new_history=measure([s for s in car if not s["seen_history"]]),
                  car_new_utterance=measure([s for s in car if not s["seen_utterance"]]))
    return groups,out


def build():
    rows = build_base()+list(telecom_cases())
    validate(rows,documents())
    return rows


def car_diagnostic(rows,outputs,seed=42):
    """Evaluate whole turns only. Bootstrap tasks to keep correlated turns together."""
    task_ids=read(OUT/"split.json")["pool"]
    pool=refs(set(task_ids))
    index={r["id"]:r for r in rows}
    audit={s["id"]:s for s in outputs}
    totals=[]
    for task_id in task_ids:
        episode=[]
        for j,turn in enumerate(pool[task_id]["turns"]):
            ident=f"car-{task_id}-v1-{j}"
            assert sorted(set(turn["skills"]))==index[ident]["docs"]
            s=audit[ident]
            visible=set().union(*(LINKS[k] for k in s["pred"] if k in LINKS))
            required={a["name"] for a in turn["calls"]}
            episode.append((s["covered"],required<=visible,s["tool"],s["seen_utterance"]))
        totals.append((*np.sum(episode,axis=0),len(episode),int(all(x[0] for x in episode))))
    stats=np.asarray(totals)
    draws=np.random.default_rng(seed).integers(0,len(stats),size=(5000,len(stats)))
    values=np.stack([np.sum(stats[:,j][draws],axis=1) for j in (0,1,4)],axis=1)
    intervals=np.quantile(values[:,:2]/values[:,2:],[.025,.975],axis=0)
    count=stats.sum(0).tolist()
    return dict(tasks=len(stats),turns=count[4],complete_tasks=count[5],all_docs=count[0],
                all_tools=count[1],first_tool=count[2],seen_user=count[3],
                paired_task_bootstrap_seed=seed,draws=len(draws),all_docs_ci95=intervals[:,0].tolist(),
                all_tools_ci95=intervals[:,1].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true",help="Check input generation and all unrounded predictions")
    parser.add_argument("--cases-only",action="store_true")
    args = parser.parse_args()
    rows = build()
    if args.verify:
        if rows!=read(HOME/"cases.json"):
            raise ValueError("Case aggregation mismatch")
    else:
        write(HOME/"cases.json",rows)
    if args.cases_only:
        return
    training = list(car_cases("dev"))
    report = dict(dev_tasks=300,dev_turns=len(training),pool_tasks=700,cases=len(rows),car_audit={},
                  labels="All annotated documents and the first historical tool, conditional on a call.",
                  models={})
    for label,options in (("main",{}),("corpus_only",{"use_dev":False}),("wide",{"wide":True})):
        model = Router(**options)
        group,out = evaluate(rows,model,training)
        report["models"][label] = group
        report["car_audit"][label] = car_diagnostic(rows,out)
        dest = HOME/(label+".json")
        if args.verify:
            before = read(dest)
            for a,b in zip(before,out,strict=True):
                a.pop("ms")
                b.pop("ms")
                if a!=b:
                    raise ValueError(f"Prediction mismatch {a['id']}")
        else:
            write(dest,out)
        print(label,[(k,v["n"],v["hits"],round(v["mean_documents"],3),v["fallback"])
                     for k,v in group.items()],flush=True)
    if args.verify:
        stored = read(HOME/"report.json")
        for group in (stored,report):
            for per_method in group["models"].values():
                for entry in per_method.values():
                    for key in ("p50_ms","p95_ms"):
                        entry.pop(key)
        if report!=stored:
            raise ValueError("Summary mismatch")
    else:
        write(HOME/"report.json",report)


if __name__=="__main__":
    main()


