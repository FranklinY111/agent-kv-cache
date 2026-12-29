"""New scripted diagnostic. Compare catalog layouts with live routing and simulation.
Run with python -B mas_review_validation.py results/new_trial. No overwriting.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import random
import re
import sys
from statistics import median

import mas_kv_experiment as m

H,L,B,N=m.HVAC,m.LIGHT,m.BODY,m.NAV


def cases():
    def edit(text,role,key,value):
        return dict(user=text,expect_kind='memory_update',expect_pref=(role,key,value))

    def control(text,domains,**state):
        return dict(user=text,expect_kind='control',expect_domains=domains,expect_state=state)

    return [
        dict(episode_id='new_a',title='风量和车窗',turns=[
            edit('记住我的风量偏好是4档',H,'风量','4'),
            edit('记住我的车窗偏好是25%',B,'车窗','25'),
            control('把主驾车窗打开25%，空调风量设成1档',(H,B),driver_window=25,fan_level=1),
            control('主驾车窗关到0%，把风量恢复成我的偏好',(H,B),driver_window=0,fan_level=4),
            control('把氛围灯换成橙色，主驾车窗设为我的偏好',(L,B),ambient_color='ORANGE',driver_window=25),
            dict(user='忘记我的车窗偏好',expect_kind='memory_delete'),
            dict(user='主驾车窗按我的偏好设置',expect_kind='clarify_missing'),
            dict(user='先别动，取消刚才的操作',expect_kind='stop'),
        ]),
        dict(episode_id='new_b',title='温度和灯色',turns=[
            edit('记住我的主驾温度偏好是26度',H,'温度','26'),
            edit('记住我的氛围灯偏好是紫色',L,'灯色','紫'),
            control('主驾温度调到22度，氛围灯换成绿色，主驾车窗打开25%',(H,L,B),
                    driver_c=22,ambient_color='GREEN',driver_window=25),
            control('主驾车窗关到0%，氛围灯恢复成我的偏好颜色',(L,B),driver_window=0,ambient_color='PURPLE'),
            control('把主驾温度设成我的偏好，氛围灯换成蓝色',(H,L),driver_c=26,ambient_color='BLUE'),
            control('把空调风量设为3档，同时按最短路线导航去首都机场',(H,N),
                    fan_level=3,navigation_active=True,nav_label='最短:首都机场'),
            control('把氛围灯换成上次的颜色，同时把风量改成5档',(H,L),ambient_color='BLUE',fan_level=5),
            dict(user='停止，不要操作车辆',expect_kind='stop'),
        ])
    ]


class Trial(m.SingleLLMMultiAgentRuntime):
    """Change only the rendered skill/tool directory. Preserve the native control loop."""
    def _compile_prompt(self,role,*args,**kwargs):
        prompt,ids,grammar,n=super()._compile_prompt(role,*args,**kwargs)
        if role in m.ACTIVE_SUBAGENTS and (self.arm=='compact' or (self.arm=='body_directory' and role!=B)):
            cat=m.build_domain_catalog(role)
            assert prompt.count(cat)==1
            prompt=prompt.replace(cat,'',1)
            ids=m.TOKENIZER.encode(prompt,add_special_tokens=False).ids
        return prompt,ids,grammar,n


def score(spec,report):
    counts=Counter()
    for script,episode in zip(spec,report['episodes'],strict=True):
        for task,t in zip(script['turns'],episode['turns'],strict=True):
            expected=task['expect_kind']
            if expected=='control':
                # In addition to response and projected state, check all intended action labels.
                domains=set(task['expect_domains'])
                labels={q['role']:q['text'] for q in t['requests'][2:]}
                targets={}
                for key,val in task['expect_state'].items():
                    if key=='driver_c':
                        targets[H]='温度'+str(val)
                    if key=='fan_level':
                        targets[H]='风量'+str(val)
                    if key=='ambient_color':
                        targets[L]='灯色'+next(c for c,v in m.COLOR_MAP.items() if v==val)
                    if key=='driver_window':
                        targets[B]='车窗'+str(val)
                    if key=='nav_label':
                        targets[N]=val
                assert domains==targets.keys()
                ok=t['passed'] and all(labels.get(r)==v for r,v in targets.items())
                counts.update(controls=1,control_ok=int(ok))
            elif expected=='memory_delete':
                ok=t['passed'] and t['mem_tag']=='忘记车窗'
            else:
                ok=t['passed'] and not t['tools_called']
            t['review_ok']=ok
            counts.update(turns=1,passed=int(ok))
    counts.update(ms=report['latency_and_parallelism']['total_dialogue_wall_ms'],
                  recomputed=report['kv_cache']['total_recomputed_tokens'])
    return counts


def coverage(runs, spec):
    """Offline check of explicit domain cues on the scripted controls only.

    No extra domains are dispatched. Repetitions of a script are correlated.
    """
    counts = Counter()
    mismatches = []
    for run in runs:
        for script, episode in zip(spec, run['report']['episodes'], strict=True):
            for task, turn in zip(script['turns'], episode['turns'], strict=True):
                assert task['user'] == turn['user']
                if task['expect_kind'] != 'control':
                    continue
                cues = {role for role, pattern in m.DOMAIN_CLAUSE_CUES.items()
                        if re.search(pattern, turn['user'])}
                dispatched = set(m.ROUTE_TARGETS.get(turn['route_tag'], ()))
                missing = cues - dispatched
                counts.update(controls=1, passed=int(turn['review_ok']),
                              cues_match=int(cues == set(task['expect_domains'])))
                if missing:
                    counts.update(flagged=1, flagged_passed=int(turn['review_ok']),
                                  flagged_with_writes=int(bool(turn['tools_called'])))
                    mismatches.append(dict(arm=run['arm'], rep=run['rep'],
                        episode=episode['episode_id'], turn=turn['turn'], text=turn['user'],
                        route=turn['route_tag'], missing=sorted(missing), tools=turn['tools_called']))
    return dict(counts=counts, mismatches=mismatches)


def run(folder):
    folder.mkdir(parents=True,exist_ok=False)
    spec=cases()
    m.write(folder/'cases.json',spec)
    # Keep the extra navigation label in the external score only.
    runtime_cases=m.json.loads(m.dump(spec))
    for ep in runtime_cases:
        for t in ep['turns']:
            t.get('expect_state',{}).pop('nav_label',None)
    modes=['directory','compact','body_directory']
    rng=random.Random(314159)
    rng.shuffle(modes)
    results=[]
    with m.server(folder,slots=7,metrics=True) as api,ThreadPoolExecutor(max_workers=7) as pool:
        rt=Trial(api,pool,m.City.load(),api.template('SYSTEM_BLOCK','USER_BLOCK'),m.ARCH_CONFIGS[-1])
        for rep in range(3):
            for arm in modes[rep:]+modes[:rep]:
                rt.arm=arm
                report=rt.run_all_episodes(runtime_cases)
                counts=score(spec,report)
                results.append(dict(arm=arm,rep=rep,stats=counts,report=report))
                m.write(folder/'runs.json',results)
                print(rep,arm,counts,flush=True)
    m.write(folder/'medians.json',{arm:{k:median(x['stats'][k] for x in results if x['arm']==arm)
                                       for k in results[0]['stats']} for arm in modes})
    m.write(folder/'coverage.json', coverage(results, spec))


if __name__=='__main__':
    run(Path(sys.argv[1]))
