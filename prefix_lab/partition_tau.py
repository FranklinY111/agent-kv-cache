"""Read upstream files as inert ASTs. No simulator imports, LLMs or network."""
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import log, sqrt
from pathlib import Path
import re

from tokenizers import Tokenizer
from partition import Catalog

HERE = Path(__file__).resolve().parent
INPUT = HERE / "results" / "partition_inputs" / "tau" / "tau_bench" / "envs"
OUT = HERE / "results" / "partition"
TOKENIZER = HERE.parent / "CockpitAgent" / "trace_pilot" / "models" / "tokenizer.json"


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


@lru_cache(maxsize=4096)
def length(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def inventory(folder):
    schemas = {}
    for path in sorted((folder / "tools").glob("*.py")):
        if path.name == "__init__.py":
            continue
        definitions = [ast.literal_eval(r.value) for fn in ast.walk(ast.parse(path.read_bytes()))
                       if isinstance(fn, ast.FunctionDef) and fn.name == "get_info"
                       for r in ast.walk(fn) if isinstance(r, ast.Return)]
        schema, = definitions
        key = schema["function"]["name"]
        if key in schemas:
            raise ValueError(f"Duplicate schema: {key}")
        schemas[key] = schema
    policy = (folder / "wiki.md").read_text(encoding="utf8")
    if not schemas or not policy.strip():
        raise ValueError("Empty inventory or policy")
    return schemas, policy


def catalog(schemas, policy, core=None):
    if core is not None and core not in schemas:
        raise KeyError(core)
    shared = set() if core is None else {core}
    return Catalog(dict.fromkeys(schemas, ""), {t: {t} | shared for t in schemas},
                   schemas, length, policy)


def actions(path):
    """Extract ordered names only, including repetitions and empty tasks."""
    def arg(node, name):
        value, = [k.value for k in node.keywords if k.arg == name]
        return value

    tree = ast.parse(path.read_bytes())
    tasks, = [x.value for x in tree.body if isinstance(x, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id.startswith("TASKS") for t in x.targets)]
    rows = []
    for task in tasks.elts:
        if not isinstance(task, ast.Call) or task.func.id != "Task":
            raise ValueError("Unsupported task format")
        names = []
        for a in arg(task, "actions").elts:
            if not isinstance(a, ast.Call) or a.func.id != "Action":
                raise ValueError("Unsupported action format")
            names.append(ast.literal_eval(arg(a, "name")))
        rows.append(names)
    return rows


def prior(schemas, policy):
    """Singleton backoff, parameter hyperedges and lexical policy hyperedges."""
    fields, docs = defaultdict(list), {}
    events = []
    for name in sorted(schemas):
        fn = schemas[name]["function"]
        props = fn.get("parameters", {}).get("properties", {})
        for key in sorted(props):
            fields[key].append(name)
        events.append(dict(source="singleton", tools=[name]))
        docs[name] = " ".join([name, fn.get("description", ""), *sorted(props)])
    events += [dict(source="argument", key=k, tools=v) for k, v in sorted(fields.items())
               if len(v) > 1]

    def words(text):
        return Counter(re.findall(r"[a-z]{2,}", text.lower()))

    df = Counter(w for doc in docs.values() for w in words(doc))

    def vector(text):
        v = {w: (1 + log(n)) * (1 + log((1 + len(docs)) / (1 + df[w])))
             for w, n in words(text).items() if w in df}
        norm = sqrt(sum(x*x for x in v.values())) or 1
        return {w: x / norm for w, x in v.items()}

    vectors = {k: vector(v) for k, v in docs.items()}
    heading = ""
    for i, paragraph in enumerate(re.split(r"\n\s*\n", policy.strip())):
        if paragraph.startswith("#"):
            heading = paragraph
            continue
        q = vector(heading + " " + paragraph)
        scores = sorted(((sum(x * v.get(w, 0) for w, x in q.items()), k)
                         for k, v in vectors.items()), key=lambda p: (-p[0], p[1]))
        hits = [name for score, name in scores[:3] if score > 0 and score >= .35 * scores[0][0]]
        if hits:
            events.append(dict(source="policy", paragraph=i, tools=hits))
    return events


def dependency_prior(schemas):
    """Guess lookup prerequisites, without treating them as binding permissions."""
    def stem(word):
        return word.removesuffix("s")

    def keys(s):
        return set(schemas[s]["function"].get("parameters", {}).get("properties", {}))

    def entities(s):
        return {stem(x[:-3]) for x in keys(s) if x.endswith("_id")}

    reads = {"get", "lookup", "list", "find", "query", "search", "fetch", "check"}
    precursors = defaultdict(set)
    for a in sorted(schemas):
        verb = a.split("_")[0]
        if verb not in reads:
            continue
        desc = schemas[a]["function"].get("description", "")
        produces = {stem(x) for x in re.findall("[a-z]+", desc.lower())}
        for b in sorted(schemas):
            if a == b:
                continue
            common = keys(a) & keys(b)
            if (entities(b) & produces or any(k.endswith("_id") for k in common)
                    or len(common) >= 2):
                precursors[b].add(a)
    rows = []
    for target in sorted(schemas):
        direct = precursors[target]
        closure = {target} | direct | set().union(*(precursors[t] for t in direct))
        rows.append(dict(source="flow", target=target, direct=sorted(direct), tools=sorted(closure)))
    return rows

