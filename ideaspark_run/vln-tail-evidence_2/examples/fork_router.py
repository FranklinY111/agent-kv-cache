"""A tiny, offline 2-D example of the fork rule. No model, dataset or network.

Inputs to plan() are public. The fixtures supply bearings only after a call.
Views have clear lines of sight in the fixtures and all exits are reachable.
View budgets below are the remaining inspection calls after movement reserves.
The separate question budget can pay for a single clarification.
"""
from dataclasses import dataclass
from itertools import permutations, product
from math import atan2, degrees, hypot
from typing import NamedTuple


Point = tuple[float, float]
DOORS = {"左": (-2.0, 2.0), "右": (2.0, 2.0)}
EPS = 4.0  # Degrees, an illustrative bound. Real observations need calibration.


@dataclass(frozen=True)
class View:
    call: str
    pos: Point
    yaw: float
    fov: float = 90.0

    def bearing(self, x):
        if self.pos == x:
            return None
        angle = degrees(atan2(x[0]-self.pos[0], x[1]-self.pos[1])) - self.yaw
        return (angle + 180.0) % 360.0 - 180.0

    def separates(self, x, y):
        bx, by = self.bearing(x), self.bearing(y)
        return (bx is not None and by is not None and abs(bx) <= self.fov/2
                and diff(bx, by) > 2*EPS)


def diff(a, b):
    return abs((a-b+180.0) % 360.0 - 180.0)


def nearest(x):
    distances = {k: hypot(x[0]-z[0], x[1]-z[1]) for k,z in DOORS.items()}
    return {k for k, d in distances.items() if d == min(distances.values())}


def best_first(points, views, budget, misses, score=View.separates):
    pairs = [(x,y) for x,y in product(points, repeat=2) if len(nearest(x) | nearest(y)) > 1]
    best = None
    first = set()
    for n in range(min(budget, len(views)) + 1):
        for seq in permutations(views, n):
            covered = sorted(min(misses + 1, sum(score(v,x,y) for v in seq))
                             for x,y in pairs)
            # No translation in this example, so travel is tied.
            key = (covered, -n)
            if best is None or key > best:
                best, first = key, set()
            if key == best and seq:
                first.add(seq[0].call)
    return first


class Choice(NamedTuple):
    skill: str
    argument: str = ""


def plan(candidates, views, budget, can_ask=True, misses=0, score=View.separates,
         combine=set.intersection):
    if not candidates or not all(candidates.values()):
        return Choice("Unresolved")
    exits = set().union(*(nearest(x) for xs in candidates.values() for x in xs))
    if len(exits) == 1:
        return Choice("Navigate", next(iter(exits)))
    starts = [best_first(points, views, budget, misses, score) for points in candidates.values()]
    selected = combine(*starts)
    if selected:
        return Choice("View", min(selected))
    if len(candidates) > 1 and can_ask:
        return Choice("Ask", "你指的是画还是花瓶？")
    return Choice("Unresolved")


def update(candidates, v, measurements):
    """A valid measured bearing restricts support. A missing one rejects nothing."""
    return {d: tuple(x for x in xs if measurements.get(d) is None or v.bearing(x) is None
                     or diff(v.bearing(x), measurements[d]) <= EPS)
            for d, xs in candidates.items()}


def clarify(candidates, reply):
    return {reply: candidates[reply]} if reply in candidates else candidates


def demo():
    north = View("Retrieve(帧甲)", (0.,0.), 0.)
    backup = View("Retrieve(帧乙)", (0.,-1.), 0.)
    south = View("Observe(向后)", (0.,0.), 180.)
    shared = {"画": ((-2.,3.), (2.,3.)), "花瓶": ((-2.,4.), (2.,4.))}
    separate = {"画": shared["画"], "花瓶": ((-2.,-3.), (2.,-3.))}
    assert plan(shared, [north, south], 1) == Choice("View", north.call)
    print("共同视角可用 →", north.call)
    for i,j in product(range(2), repeat=2):
        response = {"画": north.bearing(shared["画"][i]), "花瓶": north.bearing(shared["花瓶"][j])}
        after = update(shared, north, response)
        next_choice = plan(after, [south], 0)
        targets = ["左右"[i], "左右"[j]]
        if i == j:
            assert next_choice == Choice("Navigate", targets[0])
        else:
            assert next_choice.skill == "Ask"
            for d, target in zip(("画","花瓶"), targets):
                assert plan(clarify(after,d), [], 0) == Choice("Navigate",target)
            assert plan(after, [], 0, can_ask=False).skill == "Unresolved"
        print(f"  画靠{targets[0]}、花瓶靠{targets[1]} →", *next_choice)
    assert plan(separate, [north,south], 1).skill == "Ask"
    print("两种意图各需不同视角 → 先 Ask")
    for d, v in (("画",north), ("花瓶",south)):
        pick = plan(clarify(separate,d), [north,south], 1, can_ask=False)
        assert pick == Choice("View", v.call)
        print(f"  用户选择{d} →", pick.argument)
    # Archive miss. Do not prune a point on silence. Remove the spent view.
    silent = update(shared, north, {})
    assert silent == shared
    assert plan(silent, [backup], 1, misses=1) == Choice("View", backup.call)
    print("帧甲无有效返回 → 保留全部候选，改查帧乙")
    # An empty support, tied nearest door or inconsistent bearing cannot prove a route.
    assert plan({"画": ()}, [], 0).skill == "Unresolved"
    assert plan({"画": ((0.,3.),)}, [north], 1).skill == "Unresolved"
    assert plan(update(shared,north,{"画": 0.}), [], 0).skill == "Unresolved"
    assert diff(-179.,179.) == 2.
    # Both frames contain both locations. Only one view resolves which side.
    narrow = {"画": ((-0.4, 3.), (0.4, 3.))}
    far = View("Retrieve(A)", (0., -6.), 0.)
    close = View("Retrieve(B)", (0., 0.), 0.)
    x, y = narrow["画"]
    for v in (far, close):
        assert all(abs(v.bearing(point)) <= v.fov/2 for point in (x,y))
    assert not far.separates(x,y) and close.separates(x,y)
    assert plan(narrow, [far,close], 1) == Choice("View",close.call)
    print("均能看到两处候选，方位差分别为",
          *(f"{diff(v.bearing(x),v.bearing(y)):.2f}°" for v in [far,close]),
          "→ 选能区分两边的帧 B")
    print("几何例子通过。结果只说明规则在这些输入下的行为，不代表导航成功率。")


if __name__ == "__main__":
    demo()

