"""Train-only sparse retrieval and multi-domain routing. No additional inference model."""
from data import LINKS,OUT,SEEDS,split,refs,sample,lines,dump,write,SKILLS
from collections import Counter,defaultdict
from math import log,sqrt
import re,time
from probe import gloss,S

def domain(s):
    if s.startswith('climate-'):return '温控'
    if s.startswith('navigation-') or s=='poi-search':return '导航'
    if s.startswith('ev-'):return '能源'
    if s in ('sunroof','sunshade','windows-open-and-position','trunk-door'):return '车身'
    if s in ('ambient-light-color','reading-lights-control','exterior-lights-control'):return '照明'
    if s in ('contacts-lookup','calendar-read','place-phone-call','send-email'):return '通信日程'
    raise ValueError(s)
D={s:domain(s) for s in SKILLS}
# Aliases are retrieval metadata, never a replacement for the TRACE instructions.
ALIASES=dict(zip(S.values(),[
 '颜色 氛围 车漆','日历 会议 安排 日程','循环 通风模式','空调 制冷 压缩机','风向 出风 吹脚 吹脸','风量 风速 风机 档',
 '座椅加热 座椅座垫','方向盘加热','温度 度 冷 热 温控','除雾 除霜 前挡','联系 电话 邮箱 号码',
 '电量 续航 里程 充电 多远','补能 充电 电站 规划','雾灯 近光 远光 大灯','途经点 插入 顺路 增加',
 '改成终点 换终点 改目的地','天气 降雨 下雨 导航','删除终点 删除目的地','删除途经点 删中途点','替换途经点 换中途点',
 '导航 路线 去 往 最快 最短','导航状态 剩余 路线','拨打 打电话','附近 沿途 周边 兴趣点 搜索','阅读灯 有人座位',
 '邮件 收件人 发送','天窗','遮阳帘','后备厢 尾门','侧窗 车窗 窗户 开度'
]))
def norm(x):
    return re.sub(r'[^\w%]','',x.casefold())
def bow(x):
    x=re.sub(r'\d+(?:\.\d+)?','#',norm(x))
    return Counter(x[i:i+n] for n in [1,2,3] for i in range(len(x)-n+1))
class Index:
    def __init__(self,docs):
        self.df=Counter()
        bags=[bow(t) for t in docs]
        for b in bags:self.df.update(b.keys())
        self.N=len(docs)
        self.postings=defaultdict(list)
        for i,b in enumerate(bags):
            for t,w in self.vec(b).items():self.postings[t].append((i,w))
    def vec(self,b):
        z={t:(1+log(c))*(1+log((self.N+1)/(1+self.df[t])))*(.5 if len(t)==1 else 1) for t,c in b.items()}
        scale=sqrt(sum(w*w for w in z.values())) or 1.
        return {t:w/scale for t,w in z.items()}
    def query(self,text):
        scores=Counter()
        for t,w in self.vec(bow(text)).items():
            for i,v in self.postings.get(t,()):scores[i]+=w*v
        return scores
class Catalog:
    def __init__(self,exclude=None):
        dev=refs(set(split()[0]))
        self.rows=[(norm(t['input']),tuple(sorted(t['skills']))) for r in dev.values()
                   if r['title']!=exclude for t in r['turns']]
        self.index=Index([q for q,_ in self.rows])
        self.names=list(S.values())
        self.alias=Index([label+' '+ALIASES[s] for label,s in zip(gloss,self.names)])
    def query(self,text):
        q=norm(text)
        scores=self.index.query(text)
        best={}
        exact=False
        for i,val in scores.items():
            match,bundle=self.rows[i]
            if match==q:
                exact=True
                continue
            best[bundle]=max(best.get(bundle,0),val)
        sparse=self.alias.query(text)
        prior={s:sparse[i] for i,s in enumerate(self.names)}
        per_skill={s:max((v for k,v in best.items() if s in k),default=0) for s in self.names}
        ranked=sorted(self.names,key=lambda s:(-per_skill[s]-.24*prior[s],s))
        def cost(k):
            return best[k]+.16*sum(prior[s] for s in k)/sqrt(len(k))
        candidates=sorted(best,key=lambda k:(-cost(k),k))[:3]
        if not candidates:candidates=[(ranked[0],)]
        flat=list(candidates[0])
        # Soft multi-domain routing. Retain every domain of a plausible set,
        # score other domains using the alias and query similarities.
        ds={d:max(per_skill[s]+.24*prior[s] for s in self.names if D[s]==d) for d in set(D.values())}
        dom=sorted(ds,key=lambda d:(-ds[d],d))
        keep={D[s] for s in flat}|{d for d in dom if ds[d]>=.88*ds[dom[0]]}
        # Backoff: include a high confidence literal match unless the bundle already covers it.
        extra=[s for s in ranked if D[s] in keep and s not in flat and prior[s]>=.46
               and per_skill[s]>=.88*max(per_skill.values())]
        soft=sorted(flat+extra[:max(0,4-len(flat))])
        return dict(flat=flat,hard1=[s for s in flat if D[s]==dom[0]],soft=soft,
                    candidates=candidates,top3=ranked[:3],top5=ranked[:5],
                    domains=sorted(keep),match=best.get(candidates[0],0),
                    gap=cost(candidates[0])-cost(candidates[1]) if len(candidates)>1 else 1,
                    exact_excluded=exact)
def make(seed,index):
    folder=OUT/str(seed)
    with (folder/'retrieval.jsonl').open('w',encoding='utf8') as f:
        for c in sample(seed):
            for t,user in enumerate(c['user_turns']):
                start=time.perf_counter()
                r=index.query(user)
                r.update(retrieval_ms=(time.perf_counter()-start)*1000,id=c['case_id'],turn=t)
                f.write(dump(r)+'\n')
if __name__=='__main__':
    index=Catalog()
    write(OUT/'roles.json',{d:{s:LINKS[s] for s in D if D[s]==d} for d in sorted(set(D.values()))})
    for seed in SEEDS:make(seed,index)
