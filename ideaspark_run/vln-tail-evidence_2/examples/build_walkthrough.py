"""Regenerate the data in the self-contained, offline HTML walkthrough."""
from pathlib import Path
from itertools import product
import json
from fork_router import View, best_first, clarify, nearest, plan, update

PAINT, VASE = '帆船画', '蓝纹花瓶'
FRONT = View("Retrieve(A)", (0., 0.), 0.)
RETRY = View("Retrieve(B)", (0., -1.), 0.)
BACK = View("Observe(180°)", (0., 0.), 180.)
SIDE = View("Explore(P)", (1., -1.), -10.)
SCENES = [
    ("共享视角", "一张旧帧能看清两处图案。", [FRONT], 1),
    ("只能看一次", "旧帧能查画，花瓶需要原地转向。只能选其中一个视角。", [FRONT, BACK], 1),
    ("可以看两次", "与前一幕使用相同场景。这次取景预算足够查画和花瓶。", [FRONT, BACK], 2),
    ("首次漏检", "旧帧 A 给不出有效框，还有一次回查机会。", [FRONT, RETRY], 2),
    ("移步补看", "只剩一个已走过的侧方取景点可用。", [SIDE], 1),
    ("证据用尽", "唯一可查的旧帧没有有效返回。", [FRONT], 1),
]


def trace(k, i, j, user, combine):
    _, _, cameras, budget = SCENES[k]
    views = {v.call: v for v in cameras}
    pts = {PAINT: ((-2., 3.), (2., 3.)), VASE: ((-2., 4.), (2., 4.))}
    if k in (1, 2):
        pts[VASE] = ((-2., -3.), (2., -3.))
    truth = {PAINT: pts[PAINT][i], VASE: pts[VASE][j]}
    ask = True
    steps = []
    misses = int(k == 3)
    for _ in range(6):
        choices = list(views.values())
        action = plan(pts, choices, budget, can_ask=ask, misses=misses, combine=combine)
        first = {d: sorted(best_first(xs, choices, budget, misses)) for d,xs in pts.items()}
        status = {d: sorted({z+"门" for x in xs for z in nearest(x)}) for d,xs in pts.items()}
        item = dict(candidates=status, first=first, skill=action.skill, budget=budget)
        steps.append(item)
        if action.skill == 'Navigate':
            assert nearest(truth[user]) == {action.argument}
            item.update(label='Navigate', result='走'+action.argument+'门',
                        why='所有剩余位置都指向同一扇门，当前路段可以执行。')
            return steps
        if action.skill == 'Unresolved':
            item.update(label='未解决', result='保留未知，计入失败',
                        why='还有不同的出口可能，现有工具和预算无法继续区分。')
            return steps
        if action.skill == 'Ask':
            item.update(label='Ask', result='用户回答“'+user+'”',
                        why='仍可能走向不同的门，两个意图没有共同首选视角。询问用户指哪件物品。')
            assert ask
            pts = clarify(pts, user)
            ask = False
            continue
        v = views.pop(action.argument)
        answer = {}
        if not (v == FRONT and k in (3, 5)):
            answer = {d: v.bearing(truth[d]) for d in pts if abs(v.bearing(truth[d])) <= v.fov / 2}
        seen = '，'.join(d+'靠'+next(iter(nearest(truth[d])))+'门' for d in answer)
        why = ('所有意图都能先用这个视角排除部分位置。' if all(v.call in fs for fs in first.values())
               else '至少有一种意图首选这个视角，按固定工具顺序打破并列。')
        if len(pts) == 1:
            why = '指代明确后，还需要确定它在哪边。'
        item.update(label=action.argument, result=seen or '没有有效返回，保留所有候选位置', why=why)
        budget -= 1
        pts = update(pts, v, answer)
    raise AssertionError('Expected a bounded trace')


def main():
    cases = []
    for k,(label, text, _, _) in enumerate(SCENES):
        outcomes = {}
        for i,j,u in product(range(2), repeat=3):
            outcomes[f'{i}{j}{u}'] = [trace(k,i,j,(PAINT,VASE)[u], rule)
                                        for rule in (set.intersection,set.union)]
        cases.append(dict(label=label, text=text, outcomes=outcomes))
    path = Path(__file__).with_name("岔口演示.html")
    html = path.read_text(encoding="utf-8")
    start, end = '/*DATA*/', '/*END*/'
    html = html.split(start)[0] + start + json.dumps(cases, ensure_ascii=False, separators=(',', ':')) + end + html.split(end)[1]
    path.write_text(html, encoding="utf-8")
    print(f"{len(cases)*16} traces, precomputed with the 2D rule.")


if __name__ == "__main__":
    main()
