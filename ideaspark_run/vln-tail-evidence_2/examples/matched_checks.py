"""Matched logical checks. Run with Python 3.10+. No images or real trajectories."""
from itertools import permutations, product
from fork_router import EPS, View, clarify, nearest, plan, update


def visible(v, x, y):
    """Swap only the predicted pair score. Preserve degenerate zero cases."""
    bx, by = v.bearing(x), v.bearing(y)
    return x != y and bx is not None and by is not None and abs(bx) <= v.fov / 2


def run(support, truth, intent, cameras, budget, *, ask_first=False,
        score=View.separates, force_miss=False, quantize=False,
        combine=set.intersection):
    """The controller receives no truth. The fixture answers executed calls only."""
    views = {v.call: v for v in cameras}
    calls = asked = 0
    if ask_first and len(support) > 1:
        support = clarify(support, intent)
        asked = 1
    while True:
        act = plan(support, list(views.values()), budget - calls,
                   can_ask=not asked, misses=int(force_miss), score=score, combine=combine)
        if act.skill == "Navigate":
            assert nearest(truth[intent]) == {act.argument}, "incorrect door"
            return 1, asked
        if act.skill == "Unresolved":
            return 0, asked
        if act.skill == "Ask":
            assert not asked
            support = clarify(support, intent)
            asked = 1
            continue
        assert act.skill == "View" and calls < budget
        view = views.pop(act.argument)
        calls += 1
        result = {}
        if not (force_miss and calls == 1):
            for d in support:
                angle = view.bearing(truth[d])
                if angle is not None and abs(angle) <= view.fov / 2:
                    result[d] = round(angle / (2*EPS)) * (2*EPS) if quantize else angle
        support = update(support, view, result)


def timing():
    # Each side and each private intent occurs equally often in each group.
    candidates = {"画": ((-2., 3.), (2., 3.)), "花瓶": ((-2., 4.), (2., 4.))}
    frames = [View("A", (0., 0.), 0.)]
    for same in (True, False):
        rows = []
        for i, j, intent in product(range(2), range(2), candidates):
            if (i == j) != same:
                continue
            truth = {"画": candidates["画"][i], "花瓶": candidates["花瓶"][j]}
            rows.append([run(candidates, truth, intent, frames, 1, ask_first=early)
                         for early in (True, False)])
        assert all(a[0] == b[0] == 1 for a,b in rows)
        q = [sum(row[col][1] for row in rows) for col in range(2)]
        assert q == [4, 0 if same else 4]
        print("同门" if same else "异门", "各 4 例均选对。先问、延迟问的总提问次数", *q)


def disagreement():
    # One view left, two valid intentions, each needs the opposite heading.
    candidates = {"画": ((-2., 3.), (2., 3.)), "花瓶": ((-2., -3.), (2., -3.))}
    views = [View("Retrieve(A)", (0.,0.), 0.), View("Observe(180°)", (0.,0.), 180.)]
    for limit in (1, 2):
        totals = [0, 0]
        questions = [0, 0]
        for i, j, intent in product(range(2), range(2), candidates):
            truth = {"画": candidates["画"][i], "花瓶": candidates["花瓶"][j]}
            for col, rule in enumerate((set.union, set.intersection)):
                ok, asked = run(candidates, truth, intent, views, limit, combine=rule)
                totals[col] += ok
                questions[col] += asked
        assert totals == ([4, 8] if limit == 1 else [8, 8])
        # With two reads, a union planner may discover a common exit before asking.
        assert questions == ([8, 8] if limit == 1 else [4, 8])
        print(f"视角预算 {limit} 次，各 8 例。并集、交集选对数", *totals, "提问数", *questions)


def geometry():
    # Exactly two of three views separate the candidates. Always lose the first
    # response. Permute camera IDs to average over deterministic tie-breaking.
    locations = ((-0.4, 3.), (0.4, 3.))
    for quantize in (True, False):
        totals = [0, 0]
        n = 0
        for order in permutations((0., -1., -6.)):
            frames = [View(name, (0., y), 0.) for name, y in zip("ABC", order)]
            for x in locations:
                n += 1
                for col, score in enumerate((visible, View.separates)):
                    ok, asked = run({"画": locations}, {"画": x}, "画", frames, 2,
                                    score=score, force_miss=True, quantize=quantize)
                    assert not asked
                    totals[col] += ok
        assert totals == ([8, 12] if quantize else [12, 12])
        print("方位量化" if quantize else "精确方位", f"共 {n} 例。可见性、方位区分规则选对数", *totals)


if __name__ == "__main__":
    timing()
    disagreement()
    geometry()
    print("均为刻意构造的逻辑检查，无法用来估计实际导航收益。")
