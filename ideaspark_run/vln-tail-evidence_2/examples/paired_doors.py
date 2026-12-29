"""A symbolic observability check, not a VLN benchmark or a trained agent.

Run with Python 3.10+. The agent may see ONLY a returned transcript, never the
World objects, fixture keys, precomputed equivalence classes or scoring output.
"""
from dataclasses import dataclass
from itertools import combinations, product
import json

COLORS = ("蓝", "黄")
SIDES = ("左", "右")
# These are five legal information operations. The first two implement Retrieve.
OPS = ("Retrieve.index", "Retrieve.raw", "Observe", "Explore", "Ask")
# Offline fixtures: source(s) of the sign-to-door relation and whether user intent is public.
CASES = {
    "当前证据充分": (("now",), True),
    "回查可解": (("Retrieve.index", "Retrieve.raw"), True),
    "索引漏检": (("Retrieve.raw",), True),
    "转头可解": (("Observe",), True),
    "移步可解": (("Explore",), True),
    "用户意图缺失": (("now",), False),
    "意图和位置均缺": (("Retrieve.index", "Retrieve.raw"), False),
    "多源可替代": (("Retrieve.raw", "Explore"), True),
    "全程缺少位置证据": ((), True),
}


@dataclass(frozen=True)
class World:
    sources: tuple[str, ...]
    public_intent: bool
    blue_on: int
    wants: int

    def correct_door(self):
        return SIDES[self.blue_on ^ self.wants]

    def reveal(self, op):
        if op == "Ask":
            return "我指的是" + COLORS[self.wants] + "牌的办公室。"
        if op in self.sources:
            return f"左门通往{COLORS[self.blue_on]}牌办公室，右门通往{COLORS[1 - self.blue_on]}牌办公室。"
        return "未取得门与标牌的对应关系。"

    def transcript(self, ops=()):
        assert all(op in OPS for op in ops)
        instruction = "去" + (COLORS[self.wants] + "牌的" if self.public_intent else "我想去的那间") + "办公室。"
        public = dict(instruction=instruction, view=self.reveal("now"),
                      candidates=list(SIDES), calls=[(op, self.reveal(op)) for op in ops])
        return json.dumps(public, ensure_ascii=False, sort_keys=True)


def possible_doors(world, ops, pool):
    """Exhaustive evaluator. A matched transcript must allow the same agent reactions."""
    transcript = world.transcript(ops)
    return {w.correct_door() for w in pool if w.transcript(ops) == transcript}


def minimal_sets(trials, pool):
    """Find all inclusion-minimal sets sufficient for a door choice, never a training label."""
    out = []
    for k in range(len(OPS) + 1):
        for ops in combinations(OPS, k):
            if any(set(a).issubset(ops) for a in out):
                continue
            if all(len(possible_doors(w, ops, pool)) == 1 for w in trials):
                out.append(ops)
    return out


def main():
    groups = {name: [World(src, intent, a, b) for a, b in product(range(2), repeat=2)]
              for name, (src, intent) in CASES.items()}
    pool = [w for group in groups.values() for w in group]
    results = {name: minimal_sets(trials, pool) for name, trials in groups.items()}
    # Same current input, different unseen sources. No first-call oracle labels.
    assert len({groups[k][0].transcript() for k in ("回查可解", "索引漏检", "转头可解", "移步可解")}) == 1
    # A miss alone proves neither absence nor the need to ask.
    for k in ("索引漏检", "移步可解"):
        assert len(possible_doors(groups[k][0], ("Retrieve.index",), pool)) == 2
    assert results["索引漏检"] == [("Retrieve.raw",)]
    assert results["多源可替代"] == [("Retrieve.raw",), ("Explore",)]
    assert results["当前证据充分"] == [()]
    assert results["全程缺少位置证据"] == []
    # Same public world until a legal question; the answer is an attribute, never a direction.
    pair = groups["用户意图缺失"][:2]
    assert pair[0].transcript(OPS[:-1]) == pair[1].transcript(OPS[:-1])
    assert pair[0].correct_door() != pair[1].correct_door()
    assert pair[0].transcript(OPS) != pair[1].transcript(OPS)
    mixed = groups["意图和位置均缺"]
    assert results["意图和位置均缺"] == [("Retrieve.index", "Ask"), ("Retrieve.raw", "Ask")]
    # A submission is supported only if it is correct in every compatible world.
    for w in mixed:
        for ops in [(), ("Retrieve.index",), ("Ask",)]:
            assert possible_doors(w, ops, pool) == set(SIDES)
        for ops in [("Retrieve.index", "Ask"), ("Ask", "Retrieve.index")]:
            assert possible_doors(w, ops, pool) == {w.correct_door()}
    print(f"符号自检通过：{len(groups)} 类，{len(pool)} 个构造世界。没有运行 VLN 或估计自然频率。")
    for k, vals in results.items():
        print(k, " / ".join(" + ".join(x) or "直接 Navigate" for x in vals) or "证据不足，保留未知")


if __name__ == "__main__":
    main()

