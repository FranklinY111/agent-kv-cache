"""Toy geometry for a strong baseline. No model, image perception, or simulator.
All units are metres. Inputs are ordered odometry samples and already associated
door openings in one rigid local submap. The projection helper shows a rigid
map correction, not a SLAM implementation. See the accompanying research note.
"""
from dataclasses import asdict, dataclass
from math import cos, sin, pi, hypot
from typing import Optional
import json

Point = tuple[float, float]


@dataclass(frozen=True)
class Gate:
    instance_id: str
    center: Point
    # Oriented toward the corridor, normalized in the calculation.
    normal: Point
    half_width: float
    submap: str = "S1"


@dataclass(frozen=True)
class Sample:
    t: int
    xy: Point
    reliable: bool = True


@dataclass(frozen=True)
class Event:
    event_id: str
    instance_id: str
    direction: str
    interval: tuple[int, int]
    submap: str
    local_crossing: Point
    evidence_type: str = "two_sided_track"


class CrossingMonitor:
    """Require confirmed samples on both sides and an actual opening intersection.

    The dead band avoids repeated counting around the plane. A confidence gap,
    nonconsecutive time, or a large discontinuity invalidates the pending event.
    The chosen numeric values belong only to this synthetic test.
    """
    def __init__(self, gate, margin=0.12, max_step=0.8):
        self.g = gate
        self.margin, self.max_step = margin, max_step
        size = hypot(*gate.normal)
        if size == 0 or gate.half_width <= 0 or margin <= 0 or max_step <= 0:
            raise ValueError("invalid gate or margin")
        self.n = tuple(v / size for v in gate.normal)
        self.side = 0
        self.last: Optional[Sample] = None
        self.proof = None
        self.seq = 0

    def distance(self, xy):
        return sum(v * (z - c) for v, z, c in zip(self.n, xy, self.g.center))

    def update(self, s: Sample) -> Optional[Event]:
        last = self.last
        if not s.reliable:
            self.side, self.proof, self.last = 0, None, None
            return None
        d = self.distance(s.xy)
        now = (1 if d >= self.margin else -1 if d <= -self.margin else 0)
        self.last = s
        if (last is None or s.t != last.t + 1 or
                hypot(*(b - a for a, b in zip(last.xy, s.xy))) > self.max_step):
            self.side, self.proof = now, None
            return None
        before = self.distance(last.xy)
        if self.side and self.side * before >= 0 and self.side * d < 0:
            f = before / (before - d)
            hit = tuple(a + f * (b-a) for a, b in zip(last.xy, s.xy))
            inside = hypot(*(a-b for a, b in zip(hit, self.g.center))) <= self.g.half_width
            self.proof = ((last.t, s.t), hit) if inside else None
        if not now:
            return None
        event = None
        if self.side and self.side != now and self.proof is not None:
            interval, loc = self.proof
            self.seq += 1
            event = Event(f"{self.g.submap}/{self.g.instance_id}/{self.seq}",
                          self.g.instance_id, "out" if now > 0 else "in", interval,
                          self.g.submap, loc)
        self.side, self.proof = now, None
        return event


def project(event, tx, ty, angle):
    x, y = event.local_crossing
    c, s = cos(angle), sin(angle)
    return tx+c*x-s*y, ty+s*x+c*y


def replay(track, gates, missing=()):
    result = []
    monitors = [CrossingMonitor(g) for g in gates]
    for t, p in enumerate(track):
        for m in monitors:
            event = m.update(Sample(t, p, t not in missing))
            if event:
                result.append(event)
    return result


def self_test():
    gates = [Gate(name, (x, 0), (0, 1), 0.36)
             for name, x in (("A", 0), ("B", 1), ("E", 2))]
    def trip(a, b):
        # Same set of visited points, different order. Observations at the
        # end can have the same pose and orientation in a static world.
        return ([(0.5,-.3), (a,-.3), (a,0), (a,.3), (.5,.3), (b,.3),
                 (b,0), (b,-.3), (.5,-.3), (1,-.3), (1.5,-.3), (2,-.3),
                 (2,0), (2,.3), (1.5,.3), (1,.3), (.5,.3), (.5,.4)])
    paths = trip(0,1), trip(1,0)
    routes = [replay(path, gates) for path in paths]
    assert set(paths[0]) == set(paths[1]) and paths[0][-2:] == paths[1][-2:]
    assert [[e.instance_id for e in line] for line in routes] == [list("ABE"), list("BAE")]
    assert all([e.direction for e in line] == ["out","in","out"] for line in routes)
    assert ["C" if line[0].instance_id == "A" else "D" for line in routes] == ["C","D"]
    # Jitter, crossing outside the aperture, pose gaps and no stable initial side.
    assert not replay([(0,d) for d in [-.2,.02,-.04,.05,-.3]], gates)
    assert not replay([(.5,-.3),(.5,.3)], gates)
    assert not replay([(0,-.2),(0,0),(0,.2)], gates, missing=(1,))
    assert not replay([(0,-1),(0,1)], gates)
    assert not replay([(0,0),(0,.2)], gates)
    repeat = replay([(0,d) for d in [-.25,.2,-.23,.21]], gates)
    assert len({e.event_id for e in repeat}) == 3 and len({e.instance_id for e in repeat}) == 1
    event = routes[1][0]
    assert project(event, 4, 5, pi/2) == (4.0, 6.0)
    assert event.local_crossing == (1.0, 0.0)
    print(json.dumps({"synthetic": True, "checks": "passed",
          "ordered_routes": [[asdict(e) for e in line] for line in routes]}, indent=2))


if __name__ == "__main__":
    self_test()

