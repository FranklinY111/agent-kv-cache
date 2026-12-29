"""CAR-bench declared scopes. Exact block-prefix ordering on development switches.

No simulator calls. The scheduler only illustrates dependencies in a supplied plan.
Run with python -B prefix_lab/scoped_nav.py from the project root.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from data import DATA, HEAD, LINKS, OUT, ROOT, SKILLS, TOOLS, WF, refs, registry, sha, write

try:
    from tokenizers import Tokenizer
except ModuleNotFoundError:
    sys.path.append(str(Path.home() / "Desktop/car-bench-main/.venv/Lib/site-packages"))
    from tokenizers import Tokenizer

SAVE = OUT / "scoped" / "nav"
TOKENIZER = ROOT / "CockpitAgent/trace_pilot/models/tokenizer.json"
PERMISSIONS = ROOT / "CockpitAgent/trace_pilot/simulator/car_bench_tools.json"
NAV = ("navigation-start", "navigation-replace-waypoint", "navigation-add-waypoint")
ROOT_BLOCK = "<|im_start|>system\nUse only the tools declared below. Follow the skill instructions.\n"
END_BLOCK = "<|im_end|>\n<|im_start|>user\n"


def inputs(names=NAV):
    scopes = {s: sorted(LINKS[s]) for s in names}
    available = sorted(set().union(*scopes.values()))
    return dict(roles={s: SKILLS[s] for s in names}, tools={t: TOOLS[t] for t in available},
                scopes=scopes)


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


@lru_cache(maxsize=640)
def encode(text):
    return tuple(tokenizer().encode(text, add_special_tokens=False).ids)


def tool_block(schema):
    return "TOOL\n" + json.dumps(schema, ensure_ascii=False, separators=(",", ":"),
                                 sort_keys=True, allow_nan=False) + "\n"


def role_block(role):
    return "SKILL\n" + role + "\n"


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def switches(task_ids):
    """Use adjacent, distinct, singleton skills only. Never join across excluded turns."""
    pairs, skipped, tasks = Counter(), Counter(), []
    records = refs(set(task_ids))
    assert len(records) == len(task_ids)
    for task in records.values():
        changes = []
        steps = [tuple(turn["skills"]) for turn in task["turns"]]
        for a, b in zip(steps, steps[1:]):
            if len(a) != 1 or len(b) != 1:
                skipped["not_both_singletons"] += 1
            elif a == b:
                skipped["same_singleton"] += 1
            else:
                pairs[a[0], b[0]] += 1
                changes.append((a[0], b[0]))
        tasks.append(changes)
    return pairs, dict(skipped), tasks


def optimize_order(scopes, lengths, transitions):
    """Maximize sum of switch counts times shared WHOLE-block prefix lengths.

    Every trie can be refined to binary. For each internal set S push every block
    in the intersection up to that node. This cannot lose a common whole block.
    Cross-child pairs then earn the token mass of that intersection. Directly
    tokenized prefixes may additionally match inside the first differing block.
    """
    weights = Counter()
    adj = {s: set() for s in scopes}
    for (i, j), w in transitions.items():
        if i != j and w > 0 and set(scopes[i]).intersection(scopes[j]):
            weights[tuple(sorted((i, j)))] += w
            adj[i].add(j)
            adj[j].add(i)
    pending, orders, parts = set(scopes), {}, []
    while pending:
        component = {min(pending)}
        fringe = set(component)
        while fringe:
            i = fringe.pop()
            fringe.update(adj[i] - component)
            component.update(adj[i])
        pending.difference_update(component)
        if len(component) == 1:
            orders[i] = sorted(scopes[i])
            continue
        names = sorted(component)
        if len(names) > 13:
            raise ValueError("Exact subset DP is intended for small connected components")
        n = len(names)

        @lru_cache(None)
        def members(mask):
            return tuple(names[i] for i in range(n) if mask & (1 << i))

        @lru_cache(None)
        def common(mask):
            return frozenset.intersection(*(frozenset(scopes[s]) for s in members(mask)))

        @lru_cache(None)
        def solve(mask):
            if not mask & (mask-1):
                return 0, 0
            size = sum(lengths[t] for t in common(mask))
            a, best = (mask-1) & mask, (-1, 0)
            while a:
                b = mask ^ a
                if a < b:
                    cross = sum(weights[tuple(sorted((i, j)))]
                                for i in members(a) for j in members(b))
                    score = solve(a)[0] + solve(b)[0] + size*cross
                    if score > best[0]:
                        best = score, a
                a = (a-1) & mask
            return best

        def materialize(mask, parent):
            blocks = parent + sorted(common(mask).difference(parent))
            _, a = solve(mask)
            if a:
                materialize(a, blocks)
                materialize(mask ^ a, blocks)
            else:
                orders[members(mask)[0]] = blocks

        full = (1 << n)-1
        optimum = solve(full)[0]
        materialize(full, [])
        parts.append(dict(skills=names, optimal_weighted_shared_block_tokens=optimum))
    return orders, parts


def mass(a, b, sizes):
    return sum(sizes[t] for t in a[:lcp(a, b)])


def compile_leaf(skill, role, order, blocks, role_first=False):
    if sorted(order) != sorted(LINKS[skill]):
        raise ValueError("Compilation altered the declared tool scope")
    tools = [blocks[t] for t in order]
    pieces = ([role_block(role)]+tools if role_first else tools+[role_block(role)])
    pieces = [ROOT_BLOCK, *pieces, END_BLOCK]
    tokens = encode("".join(pieces))
    # Prevent BPE merges across blocks from invalidating the additive DP model.
    assert tokens == sum((encode(p) for p in pieces), ()), skill
    return tokens


def evaluate(catalogs, orders, sizes, pairs):
    results = {}
    for method, catalog in catalogs.items():
        shared = extra = whole = 0
        for (a,b), w in pairs.items():
            length = lcp(catalog[a], catalog[b])
            shared += w*length
            extra += w*(len(catalog[b])-length)
            if method != "role_first":
                whole += w*mass(orders[method][a], orders[method][b], sizes)
        denom = sum(pairs.values())
        results[method] = dict(whole_tool_tokens_sum=whole, mean_lcp=shared/denom,
                               mean_rewritten=extra/denom, rewritten_sum=extra)
    return results


def savings(catalogs, tasks):
    """Resample tasks with eligible switches. No refitting in these intervals."""
    active = [row for row in tasks if row]
    method = "tools_dp"
    chosen = catalogs[method]
    draws = np.random.default_rng(42).integers(len(active), size=(5000,len(active)))
    denominator = np.array(list(map(len,active)))
    result = {}
    for key, control in catalogs.items():
        if key == method:
            continue
        diffs = np.array([sum(lcp(chosen[a],chosen[b])-lcp(control[a],control[b])
                           for a,b in row) for row in active])
        means = diffs[draws].sum(1)/denominator[draws].sum(1)
        result[key] = [float(diffs.sum()/denominator.sum()), *np.quantile(means, [.025,.975]).tolist()]
    return result


def check_star(pairs, scopes, sizes, optimum):
    """Independent exhaustive check when the observed graph is a star."""
    centers = set.intersection(*(set(edge) for edge in pairs)) if pairs else set()
    if len(centers) != 1:
        return None
    center, = centers
    if len(scopes[center]) > 8:
        return None
    winners, best = 0, -1
    for order in permutations(scopes[center]):
        score = 0
        for (a,b), w in pairs.items():
            other = b if a == center else a
            for tool in order:
                if tool not in scopes[other]:
                    break
                score += sizes[tool]*w
        if score > best:
            winners, best = 1, score
        elif score == best:
            winners += 1
    assert best == optimum
    return dict(center=center, optimum=best, optimal_center_orders=winners)


def static_report():
    data = inputs(tuple(sorted(SKILLS)))
    scopes = data["scopes"]
    split = json.loads((OUT/"split.json").read_bytes())
    assert set(split["dev"]).isdisjoint(split["pool"])
    assert sha(DATA/"supervision_1000.jsonl") == split["hashes"]["supervision_1000.jsonl"]
    train, skip_train, train_tasks = switches(split["dev"])
    blocks = {t:tool_block(v) for t,v in data["tools"].items()}
    sizes = {t:len(encode(v)) for t,v in blocks.items()}
    popularity = Counter(t for tools in scopes.values() for t in tools)
    by_frequency = {s:sorted(names, key=lambda t:(-popularity[t],t)) for s,names in scopes.items()}
    learned, parts = optimize_order(scopes, sizes, train)
    orders = {"role_first":scopes, "tools_alpha":scopes,
              "tools_by_skill_count":by_frequency, "tools_dp":learned}
    optimum = sum(p["optimal_weighted_shared_block_tokens"] for p in parts)
    exhaustive = check_star(train, scopes, sizes, optimum)
    held, skip_held, held_tasks = switches(split["pool"])
    permissions = json.loads(PERMISSIONS.read_bytes())
    shared = sorted(set.intersection(*(set(scopes[s]) for s in NAV)))
    private = {s:sorted(set(scopes[s])-set(shared)) for s in NAV}
    for t in inputs()["tools"]:
        spec = TOOLS[t]["function"]
        assert all(permissions[t][k] == spec[k] for k in ("description", "parameters"))
        assert permissions[t]["kind"] == ("read" if t in shared else "write")
    results = dict(
        source=dict(skills_revision=registry["revision"], tools_sha256=sha(WF/"tools.json"),
                    tokenizer_sha256=sha(TOKENIZER), permissions_sha256=sha(PERMISSIONS),
                    input_splits="prefix_lab/results/split.json", template=[ROOT_BLOCK,END_BLOCK]),
        scope="Declared CAR-bench leaf scopes. Offline static token accounting on singleton switches.",
        training_tasks=len(split["dev"]), held_tasks=len(split["pool"]),
        eligible_train_tasks=sum(map(bool,train_tasks)), eligible_held_tasks=sum(map(bool,held_tasks)),
        training_switches=sum(train.values()), held_switches=sum(held.values()),
        skipped_train=skip_train, skipped_held=skip_held,
        skills=len(scopes), declared_tool_union=len(blocks), available_tools=len(TOOLS),
        components=parts, star_exhaustion=exhaustive, examples={},
        navigation=dict(shared_reads=shared, private_writes=private,
                        common_schema_mass=sum(sizes[t] for t in shared),
                        common_template_prefix=len(encode(ROOT_BLOCK))),
        counts=[dict(previous=i, next=j, train=train[i,j], held=held[i,j])
                for i,j in sorted(train.keys() | held.keys())])
    for kind, roles in (("header", HEAD), ("full", SKILLS)):
        catalogs = {k:{s:compile_leaf(s, roles[s], o[s], blocks, k == "role_first")
                       for s in scopes} for k,o in orders.items()}
        assert all(len({len(c[s]) for c in catalogs.values()}) == 1 for s in scopes)
        samples = {}
        for branch in NAV[1:]:
            a = NAV[0]
            samples[branch] = {k:dict(first=len(c[a]), second=len(c[branch]),
                                      lcp=lcp(c[a], c[branch]),
                                      rewritten=len(c[branch])-lcp(c[a], c[branch]))
                               for k,c in catalogs.items()}
        metrics = dict(from_start=samples, train=evaluate(catalogs, orders, sizes, train),
                       held=evaluate(catalogs, orders, sizes, held),
                       max_tokens=max(map(len,catalogs["tools_dp"].values())),
                       over_8192=[s for s,x in catalogs["tools_dp"].items() if len(x)>8192])
        if kind == "header":
            metrics["held_dp_savings_ci95_by_task"] = savings(catalogs, held_tasks)
            for row in results["counts"]:
                a,b = row["previous"], row["next"]
                row["lcp"] = {k:lcp(c[a], c[b]) for k,c in catalogs.items()}
        assert metrics["train"]["tools_dp"]["whole_tool_tokens_sum"] == optimum
        results["examples"][kind] = metrics
    write(SAVE/"layout.json", dict(orders=learned, token_lengths=sizes,
                                   transition_counts="development only"))
    return results


@dataclass(frozen=True)
class Operation:
    name: str
    skill: str
    tool: str
    reads: tuple = ()
    writes: tuple = ()
    requires: tuple = ()
    provides: tuple = ()
    after: tuple = ()
    parallel_ok: bool = False


def schedule(ops, permissions):
    """Compile a known legal serial proposal into conservative planning waves.

    Inputs describe an illustrative snapshot, explicit control guards and
    dependency tokens. Nothing here verifies execution-time authorization.
    """
    nodes, sources, edges = {}, {}, {}
    for op in ops:
        kind = permissions.get(op.tool, {}).get("kind")
        if op.tool not in LINKS.get(op.skill, ()) or kind not in ("read", "write"):
            raise ValueError("Unknown or out-of-scope tool")
        if not op.reads or bool(op.writes) != (kind == "write"):
            raise ValueError("Missing or inconsistent resource contract")
        if op.name in nodes or set(op.after).difference(nodes) or set(op.requires).difference(sources):
            raise ValueError("Duplicate name or unmet prerequisite")
        before = set(op.after) | {sources[item] for item in op.requires}
        for prev in nodes.values():
            read_after_write = set(prev.writes).intersection(op.reads)
            write_conflicts = set(op.writes).intersection((*prev.reads, *prev.writes))
            if read_after_write or write_conflicts:
                before.add(prev.name)
        for item in op.provides:
            if item in sources:
                raise ValueError("Ambiguous producer")
            sources[item] = op.name
        nodes[op.name], edges[op.name] = op, before
    waves, done = [], set()
    while len(done) < len(nodes):
        ready = [o for name,o in nodes.items() if name not in done and edges[name] <= done]
        if not ready:
            raise ValueError("Dependency cycle")
        reads = [o for o in ready if o.parallel_ok and not o.writes]
        batch = [o.name for o in (reads or ready[:1])]
        done.update(batch)
        waves.append(batch)
    return dict(dependencies={k:sorted(v) for k,v in edges.items()}, waves=waves)


def schedule_demo():
    """One hand-specified plan to illustrate data/control/permission constraints."""
    permissions = json.loads(PERMISSIONS.read_bytes())
    role = "navigation-replace-waypoint"
    routes = "get_routes_from_start_to_destination"
    ops = [
        Operation("nav_status",role,"get_current_navigation_state",("route",),
                  provides=("active_route_and_neighbours",),parallel_ok=True),
        Operation("climate_status","climate-temperature","get_climate_settings",("cabin",),
                  provides=("climate_settings",),parallel_ok=True),
        Operation("resolve_new_stop",role,"get_location_id_by_location_name",("map","position","clock"),
                  after=("nav_status",),provides=("new_location_id",),parallel_ok=True),
        *[Operation(leg,role,routes,("map","traffic","clock"),
                    requires=("active_route_and_neighbours","new_location_id"),
                    provides=(leg+"_choices",),parallel_ok=True)
          for leg in ("leg_in","leg_out")],
        Operation("replace_proposal",role,"navigation_replace_one_waypoint",("route","map"),("route",),
                  requires=("active_route_and_neighbours","new_location_id","leg_in_choices","leg_out_choices")),
    ]
    result = schedule(ops, permissions)
    assert result["waves"] == [["nav_status","climate_status"],["resolve_new_stop"],
                               ["leg_in","leg_out"],["replace_proposal"]]
    hazard = Operation("refresh",role,"get_current_navigation_state",("route",),parallel_ok=True)
    assert schedule(ops+[hazard], permissions)["dependencies"]["refresh"] == ["replace_proposal"]
    for bad in ([ops[3]], [Operation("unknown",role,"missing",("map",))],
                [Operation("outside",role,"set_new_navigation",("route",),("route",))]):
        try:
            schedule(bad,permissions)
        except ValueError:
            continue
        raise AssertionError("Expected invalid plan to be refused")
    return dict(scope="Hand-declared plan with independent read snapshots. No calls or writes.",
                conditions=["Stop on unknown or inactive navigation, ambiguous stop or missing id.",
                            "Choose two valid adjoining legs before proposing a replace.",
                            "Execution would need fresh state and permission checks."],
                operations=[asdict(op) for op in ops], **result)


if __name__ == "__main__":
    report = static_report()
    schedule_example = schedule_demo()
    write(SAVE/"report.json", report)
    write(SAVE/"schedule.json",schedule_example)
    print(json.dumps(report["examples"]["header"]["held"],indent=2))
    print(schedule_example["waves"])
