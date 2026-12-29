"""Diagnostic only. Predict TRACE skill sets, then ordered tool names. No gold at inference."""
import time,itertools,argparse,statistics
from data import OUT,SKILLS,HEAD,TOOLS,sample,SEEDS,dev_stats,write,lines,dump
from native import server

CODE=list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789')+list('甲乙丙丁戊己庚辛')
S=dict(zip(CODE,sorted(SKILLS)))
T=dict(zip(CODE,TOOLS))
gloss="氛围灯 日程 内外循环 空调开关 风向 风量 座椅加热 方向盘加热 温度 除雾除霜 联系人查询 续航里程估算 充电行程规划 外部车灯 增加途经点 更改终点 天气条件导航 删除终点 删除途经点 替换途经点 新建导航 导航状态 打电话 兴趣点搜索 阅读灯 邮件 天窗 遮阳帘 后备厢 侧窗".split()
assert len(gloss)==len(S)
ROUTE='你负责给座舱请求选技能。只选择最后一轮明确需要的全部技能，可选多项。只输出技能编号，用英文逗号分隔。\n'+'\n'.join(f'{k} {name} {label}' for (k,name),label in zip(S.items(),gloss))
PLAN='你是座舱工具规划器。结合前文，仅为最后一轮请求规划所有必要工具，含前置查询，按调用顺序输出工具编号，允许重复。不要输出解释。下列技能仅作提示，工具均可选。\n'
MENU='工具编号表\n'+'\n'.join(f'{k} {name}' for k,name in T.items())+'\n'
def grammar(index):
    return 'root ::= id ("," id)*\nid ::= '+' | '.join('"'+k+'"' for k in index)
def prompt_user(c,t):
    return '\n'.join(['先前请求 '+u for u in c['user_turns'][:t]]+['本轮请求 '+c['user_turns'][t]])
def parse(text,index):
    return [index[k] for k in text.split(',') if k in index]
def run(seed,role):
    folder=OUT/str(seed)
    cases=sample(seed)
    dest=folder/role
    dest.mkdir(exist_ok=True,parents=True)
    if role!='router':
        routed={(r['id'],r['turn']):r['output'] for r in lines(folder/'router'/'responses.jsonl')}
    freq,trans=dev_stats()
    idx=S if role=='router' else T
    gram=grammar(idx)
    with server(dest) as api, (dest/'responses.jsonl').open('w',encoding='utf8') as f:
        check=api.template('S','U')
        write(dest/'format.json',dict(template=check,grammar=gram,index=idx))
        api.run(api.tokens(check),gram,n=3)
        start=time.perf_counter()
        for i,c in enumerate(cases):
            api.erase()
            prev=[]
            for t in range(len(c['user_turns'])):
                tick=time.perf_counter()
                if role=='router':
                    sys=ROUTE
                    order=[]
                else:
                    from ordering import order_skills
                    names=tuple(sorted(set(routed[c['case_id'],t])))
                    order=order_skills(role,prev,names,freq,trans,HEAD)
                    assert sorted(order)==list(names)
                    headers=''.join(HEAD[n] for n in order)
                    sys=PLAN+(headers+MENU if role=='early' else MENU+headers)
                ids=api.tokens(api.template(sys,prompt_user(c,t)))
                prep=(time.perf_counter()-tick)*1000
                r=api.run(ids,gram,n=16 if role=='router' else 32)
                assert t!=0 or r['cache_n']==0
                prev=order
                r.update(id=c['case_id'],turn=t,output=parse(r['text'],idx),order=order,prep_ms=prep,
                         truncated=r['text'].endswith(',') or r['predicted_n']>=(16 if role=='router' else 32))
                f.write(dump(r)+'\n')
            f.flush()
            if i%50==0 or i==499:print(seed,role,i+1,round(time.perf_counter()-start,1),flush=True)
    rows=list(lines(dest/'responses.jsonl'))
    write(dest/'totals.json',dict(n=len(rows),sum={k:sum(r[k] for r in rows) for k in
        ['input_n','cache_n','prompt_n','predicted_n','prompt_ms','predicted_ms','ttft_ms','wall_ms','prep_ms','truncated']}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=SEEDS[0])
    p.add_argument('roles',nargs='+',choices=['router','early','alpha','frequency','joint'])
    a=p.parse_args()
    for role in a.roles: run(a.seed,role)
