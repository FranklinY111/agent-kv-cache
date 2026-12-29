"""A tiny, deterministic route-inspection example. No model or Habitat needed.
Run with Python 3.10+. Positions are cells; headings E, N, W, S. One turn of
90 degrees, a forward step or a scan costs one inspection unit on a detour.
Detours return to the same pose INCLUDING heading. The planned route step
x -> y is charged separately and equally for every method. This one-step
example assumes correct visibility forecasts, static landmarks, a reliable
reply before final verification, known geometry and sufficient other budgets.
No source of unobserved attributes is available to the search.
"""
from collections import deque
from itertools import combinations
from functools import lru_cache
from typing import NamedTuple
import json

DIRECTIONS = [(1,0), (0,1), (-1,0), (0,-1)]
X = (0,0,0)
Y = (1,0,0)
EMPTY = frozenset()
INF = float("inf")


def masks(values, max_size):
    seq = sorted(values)
    for n in range(min(max_size, len(seq)) + 1):
        for items in combinations(seq, n):
            yield frozenset(items)


def build_walks(cells, visible):
    """Unit-cost BFS over pose and coverage. Keep a shortest closed walk per set."""
    @lru_cache(None)
    def walks(start):
        todo = deque([(start, EMPTY, ())])
        seen = {(start, EMPTY)}
        closed = {}
        while todo:
            pose, have, actions = todo.popleft()
            if pose == start:
                closed.setdefault(have, actions)
            x, y, h = pose
            dx, dy = DIRECTIONS[h]
            candidates = [("L", (x,y,(h+1)%4), have), ("R", (x,y,(h-1)%4), have)]
            if (x+dx, y+dy) in cells:
                candidates.append(("F",(x+dx,y+dy,h),have))
            observed = visible.get(pose, EMPTY)
            if observed - have:
                candidates.append(("scan:"+"".join(sorted(observed)), pose, have | observed))
            for action, new_pose, new_seen in candidates:
                state = new_pose, new_seen
                if state not in seen:
                    todo.append((new_pose,new_seen,actions+(action,)))
                    seen.add(state)
        return closed
    return walks


def tour(closed, needed):
    return min(((len(seq), seq) for covered, seq in closed.items()
                if needed <= covered), default=(INF, ()))


class Plan(NamedTuple):
    early_actions: tuple
    stored: tuple
    estimated_revisit: tuple
    actual_joint_costs_if_reads_succeed: tuple
    feasible: bool


def choose(walks, requirements, initial, capacity, remaining, independent=False):
    options = []
    early, late = walks(X), walks(Y)
    for covered, actions in early.items():
        if len(actions) > remaining:
            continue
        for stored in masks(initial | covered, capacity):
            estimates, real = [], []
            for group in requirements:
                missing = group - stored
                joint = tour(late, missing)[0] if len(group) <= capacity else INF
                single = max((tour(late, {key})[0] for key in missing), default=0)
                estimates.append(single if independent and len(group) <= capacity else joint)
                real.append(joint)
            if len(actions) + max(estimates) <= remaining:
                rank = (len(actions), max(estimates), -len(stored), tuple(sorted(stored)), actions)
                plan = Plan(actions, tuple(sorted(stored)), tuple(estimates), tuple(real),
                            len(actions)+max(real) <= remaining)
                options.append((rank, plan))
    return min(options)[1] if options else None


def point_distance(cells, start, end):
    """Independent pose-only search, no memory states or coverage masks."""
    seen = set()
    todo = deque([(start, 0)])
    while todo:
        p, cost = todo.popleft()
        if p == end:
            return cost
        if p in seen:
            continue
        seen.add(p)
        x, y, angle = p
        for turn in (-1, 1):
            todo.append(((x, y, (angle + turn) % 4), cost+1))
        tx = x + (1, 0, -1, 0)[angle]
        ty = y + (0, 1, 0, -1)[angle]
        if (tx, ty) in cells:
            todo.append(((tx, ty, angle), cost+1))
    return INF


def crosscheck(cells):
    """Independently enumerate scan orders for singleton-visibility locations."""
    from itertools import permutations, product
    total = 0
    for h1, h2 in product(range(4), repeat=2):
        sites = {(0,0,h1):frozenset("a"), (1,2,h2):frozenset("b")}
        closed = build_walks(cells, sites)(Y)
        for text in ("a", "b", "ab"):
            need = set(text)
            required = [p for p, keys in sites.items() if keys & need]
            candidates = []
            for order in permutations(required):
                route = (Y,) + order + (Y,)
                value = len(order) + sum(point_distance(cells, p, q)
                                         for p, q in zip(route, route[1:]))
                candidates.append(value)
            assert min(candidates) == tour(closed, need)[0]
            total += 1
    return total


def budget_table(walks, shared):
    """Data used in tour.html. Columns: early cost, forecast, joint cost, retained."""
    rows = {}
    for mode, solver, sets in (("together", walks, ("ab", "c")),
                                ("sameview", shared, ("ab", "c")),
                                ("one", walks, ("a", "b", "c"))):
        rows[mode] = {}
        for r in range(6, 17):
            variants = []
            for naive in (False, True):
                p = choose(solver, [frozenset(g) for g in sets],
                           frozenset("c"), 2, r, naive)
                variants.append([len(p.early_actions), max(p.estimated_revisit),
                                 max(p.actual_joint_costs_if_reads_succeed),
                                 "".join(p.stored)] if p else None)
            rows[mode][str(r)] = variants
    return rows


def main():
    # A static attribute was needed at each of visits a and b for one possible
    # request, and at c for another. The old packet c cannot be reacquired.
    # These are pre-registered sites, not privileged future detections.
    cells = {(0,0),(1,0),(1,1),(1,2)}
    visits = [frozenset("ab"), frozenset("c")]
    saved, capacity, budget = frozenset("c"), 2, 12
    separate = {(0,0,1):frozenset("a"), (1,2,1):frozenset("b")}
    joint_view = dict(separate)
    joint_view[1,2,1] = frozenset("ab")
    walks = build_walks(cells, separate)
    shared = build_walks(cells, joint_view)
    costs = {k:tour(walks(Y),set(k)) for k in ("a","b","ab")}
    assert [costs[k][0] for k in ("a","b","ab")] == [7,9,14]
    full = choose(walks,visits,saved,capacity,budget)
    naive = choose(walks,visits,saved,capacity,budget,independent=True)
    control = choose(shared,visits,saved,capacity,budget)
    assert full.feasible and full.early_actions == ("L","scan:a","R")
    assert full.stored == ("a","c") and max(full.estimated_revisit) == 9
    assert naive.early_actions == () and not naive.feasible and max(naive.estimated_revisit) == 9
    assert control.early_actions == () and control.feasible and max(control.estimated_revisit) == 9
    abundant = choose(walks,visits,saved,capacity,14)
    assert abundant.feasible and not abundant.early_actions
    split = choose(walks,[frozenset(k) for k in "abc"],saved,capacity,budget)
    assert split.feasible and not split.early_actions
    assert choose(walks,visits,saved,capacity,11) is None
    assert choose(walks,visits,saved,1,budget) is None
    # Information that only a user can supply. The scanner cannot narrow H.
    only_c = choose(walks,[visits[1]],saved,capacity,11)
    assert only_c.feasible and not only_c.early_actions
    # A forecast is not a packet. With a failed scan the planned early read
    # cannot enter storage. The lost three actions must still be paid for.
    no_read = choose(build_walks(cells,{(1,2,1):frozenset("b")}),visits,
                     saved,capacity,budget-len(full.early_actions))
    assert no_read is None
    # An existing packet for a cannot be recovered later on this map.
    # The proposal pool includes a live observation in addition to the two
    # stored packets. Retain a and c at departure. The other can be rescanned.
    evict = choose(build_walks(cells,{(1,2,1):frozenset("b")}),visits,
                   frozenset("abc"),capacity,budget)
    assert evict.stored == ("a","c")
    results = {
        "assumptions": "Synthetic, one route step, return to same pose, unit actions, no VLM",
        "R": budget, "M": capacity, "subsets_from_y": costs,
        "joint": full._asdict(), "independent": naive._asdict(),
        "one_scan_sees_both": control._asdict(),
        "separate_user_choices": split._asdict(),
        "larger_budget": abundant._asdict(),
        "smaller_budget": None, "smaller_budget_if_user_chooses_c": only_c._asdict(),
        "on_failed_read": no_read, "retention_test": evict._asdict(),
        "independent_costs_crosschecked": crosscheck(cells),
        "budget_table": budget_table(walks, shared),
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

