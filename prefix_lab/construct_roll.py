"""Offline construction under a frozen recurrent router.

The exact DP has a first-order ownership trace. Here the visible reads also
change which future requests will stay on the current leaf. Score candidate
edits by a causal rollout with *exactly the same routing law* as the control.
No extra model or reading of execution history is required at dispatch time.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from itertools import combinations,product
from time import perf_counter
import numpy as np
from numba import njit

from construct_data import book,make_plan,stream,read
from construct_dp import mask,bits,indicators,entering,solve
from construct_fit import Builder
from construct_select import PL
from construct_score import quick,dispatch,replay
from integrated_kv import lcp

NAMES = ('risk','width','static','fresh','blocked','switch','copies')
BASE = ('balanced','semantic','joint','traffic','accuracy','matched','semantic_lift','fixed_core',
        'history_off','history_on','no_reads','no_miss','no_resident','without_lifts')


@njit(cache=True)
def _run(cases, lengths, overlap, head, close, top, y, prior, cold, lp, hp, shift,
         delta, mode, beta):
    """Vectorized control search. Exact order by descending multiplicity, then tool id."""
    batch,n,_ = cases.shape
    scores = np.zeros((batch,7))
    low = (1<<shift)-1
    for b in range(batch):
        owner = np.empty(n,np.int64)
        menu = cases[b,:,1]
        k = 0
        counts = np.zeros(n,np.int64)
        widths = np.zeros(n,np.int64)
        size = np.full(n,head+close,np.int64)
        order = np.empty((n,n),np.int64)
        for j in range(n):
            own = cases[b,j,0]
            if not own:break
            k += 1
            for t in range(n):
                if (own>>t)&1: owner[t]=j
                counts[t]+=(menu[j]>>t)&1
        for j in range(k):
            for t in range(n):
                if not ((menu[j]>>t)&1):continue
                pos = widths[j]
                size[j] += lengths[t]
                widths[j] += 1
                while pos and counts[order[j,pos-1]]<counts[t]:
                    order[j,pos]=order[j,pos-1]
                    pos-=1
                order[j,pos]=t
        dist = np.empty((k+1,k),np.int64)
        for j in range(k):
            dist[k,j] = size[j]
            for i in range(k):
                hit = head
                length = min(widths[i],widths[j])
                matched = 0
                for p in range(length):
                    u,v = order[i,p],order[j,p]
                    if u!=v:
                        hit += overlap[u,v]
                        break
                    hit += lengths[u]
                    matched+=1
                if matched==length and widths[i]==widths[j]: hit += close
                dist[i,j]=size[j]-hit
        prev = k
        misses = width = total = fresh = lost = switches = 0
        for h in range(len(top)):
            if cold[h]:prev=k
            t = top[h]
            a = owner[t]
            dest = a
            keep = False
            if mode and prev<k and (menu[prev]>>t)&1:
                m0,m1 = menu[a],menu[prev]
                best = lp[h,m0&low]+hp[h,m0>>shift]
                old = lp[h,m1&low]+hp[h,m1>>shift]
                if best-old<=delta:
                    keep=True
                    dest=prev
            if mode==2 and not keep and counts[t]>1:
                score = -1.e9
                for j in range(k):
                    m = menu[j]
                    if not ((m>>t)&1):continue
                    q = lp[h,m&low]+hp[h,m>>shift]
                    q += .15*(j==a)
                    q -= .02*widths[j]
                    q -= beta*dist[prev,j]/1000.
                    if q>score:
                        dest=j
                        score=q
            misses += 1-((menu[dest]>>y[h])&1)
            width += widths[dest]
            total += size[dest]
            amount = dist[prev,dest]
            fresh += amount
            if amount:
                lost += prior[h]
                switches += int(prev!=k)
            prev = dest
        scores[b,0]=misses
        scores[b,1]=width
        scores[b,2]=total
        scores[b,3]=fresh
        scores[b,4]=lost
        scores[b,5]=switches
        scores[b,6]=widths.sum()-n
    return scores/len(top)


def params(p):
    return (p.get('stay_delta',0.), {'owner_only':0,'owner_sticky':1,'cache_aware':2}[p['mode']],
            p.get('kv_beta',0.))


def canon(pairs):
    # Preserve the prior deterministic tie-break among group indices.
    return tuple(sorted(pairs,key=lambda z:z[0]&-z[0]))


def encode_plan(plan):
    return canon([(mask(a),mask(v)) for a,v in zip(plan['cores'],plan['orders'])])


def visible_menu(c,case):
    counts = np.zeros(c.n,int)
    for own,v in case:
        counts[list(bits(v))] += 1
    return [sorted(bits(v),key=lambda j:(-counts[j],j)) for own,v in case]


def decode(c,case,policy):
    menu = visible_menu(c,case)
    return make_plan(c,[list(bits(a)) for a,v in case],[c.path(row) for row in menu],original=policy)


def rerank(c,plan,t,mesh=0.05):
    """Exact block-level order update for the induced visitation trace."""
    dest = dispatch(plan,t,'original')
    k = len(plan['cores'])
    arc = np.zeros((k,k))
    it = np.flatnonzero(~t.start)
    np.add.at(arc,(dest[it-1],dest[it]),1)
    cold = np.bincount(dest[t.start],minlength=k)
    price = entering(cold,arc)+mesh*cold.sum()
    shared = [mask(j for j,i in enumerate(c.reads) if i in v) for v in plan['orders']]
    size = c.tool_sizes[c.reads]
    r = solve([1<<i for i in range(k)],shared,np.zeros(k),price,size)
    paths = [None]*k
    for s,blocks,j in r.paths():
        v = [c.reads[i] for i in blocks]+[i for i in plan['orders'][j] if i not in c.reads]
        paths[j]=c.path(v)
    return make_plan(c,plan['cores'],paths,original=plan['original'])


class Replay:
    def __init__(self,c,t):
        self.c,self.t = c,t
        shift = c.n//2
        lo = np.ascontiguousarray(t.prob[:,:shift] @ indicators(shift).T)
        hi = np.ascontiguousarray(t.prob[:,shift:] @ indicators(c.n-shift).T)
        match = np.array([[lcp(c.ids[x],c.ids[y]) for y in c.tools] for x in c.tools])
        assert all(lcp(c.ids[x],c.ids['end'])==0 for x in c.tools)
        self.args = (c.tool_sizes,match,c.head_size,c.size['end'],t.top,t.y,
                     t.prior,t.start,lo,hi,shift)
        self.memo = {}

    def run(self,cases,policy):
        cases = list(cases)
        new = list(dict.fromkeys(a for a in cases if a not in self.memo))
        p = params(policy)
        if self.memo and p!=self.p:
            raise ValueError('Each search has one fixed routing policy')
        self.p = p
        for j in range(0,len(new),1024):
            todo = new[j:j+1024]
            block = np.zeros((len(todo),self.c.n,2),np.int64)
            for i,key in enumerate(todo):
                block[i,:len(key),:] = key
            m = _run(block,*self.args,*p)
            self.memo.update(zip(todo,m))
        return np.asarray([self.memo[k] for k in cases])

    def verify(self,key,policy):
        x = decode(self.c,key,policy)
        rows = replay(self.c,x,self.t,'original')
        a = self.run([key],policy)[0]
        y = np.array([1-rows['covered'].mean(),*[rows[k].mean() for k in
                     ('width','static','fresh_static','lost_history','switch')]])
        np.testing.assert_allclose(y,a[:6],rtol=1.e-9,atol=1.e-8)
        return x


class Search:
    def __init__(self,d,f,policy=None):
        saved = read(PL/d/f'fold{f}.json')
        self.old = saved['plans']
        self.policy = policy or self.old['balanced']['original']
        self.price = saved['profile']
        self.b = b = Builder(d,f)
        self.c = c = b.cat
        self.train = Replay(c,b.train)
        self.cal = stream(d,f,'cal')
        self.n = b.n
        self.read = mask(c.reads)
        self.allow = (b.width<=6)&(b.volume<=2560-c.head_size-c.size['end'])
        self.primary = (b.width<=4)&(b.bottom>=0)&self.allow
        self.cap = 2560
        self.variants = [mask(c.reads[i] for i in bits(s)) for s in range(1<<len(c.reads))]
        # Independent functional targets. No task labels enter admissibility.
        base = b.diagnostics(self.old['semantic'])
        self.min_coh = .75*base['coherence']
        self.min_recall = .8*base['affinity_recall']
        s = np.maximum(0,b.sim-b.tau)
        np.fill_diagonal(s,0.)
        self.recall = ((b.x@s*b.x).sum(1)/s.sum())
        pair = b.width*(b.width-1)
        self.pairs = pair
        self.sums = b.quality*pair
        self._valid = {}
        self._menus = {}
        self.usable = (b.width<=4)&(b.bottom>=0.)&self.allow
        self.graph_options = {s for s in np.flatnonzero(self.usable).tolist() if s}
        self.core_price = b.med
        self.geotypes = {}
        self.touched = set()

    def valid(self,cores):
        if cores not in self._valid:
            check = all(self.primary[a] for a in cores)
            check = check and sum(self.sums[a] for a in cores)>=self.min_coh*sum(self.pairs[a] for a in cores)
            check = check and sum(self.recall[a] for a in cores)>=self.min_recall
            self._valid[cores] = bool(check)
        return self._valid[cores]

    def menus(self,a):
        if a not in self._menus:
            self._menus[a] = [a|r for r in self.variants if not r&a and self.allow[a|r]]
        return self._menus[a]

    def seeds(self):
        out = set()
        for k in BASE:
            case = encode_plan(self.old[k])
            if not self.valid(tuple(a for a,v in case)):continue
            if all(self.allow[v] for a,v in case):out.add(case)
            basic = tuple((a,a) for a,v in case)
            out.add(basic)
            # Shared read trunk, driven only by training demand.
            rank = sorted(self.c.reads,key=lambda i:-self.b.flow['freq'][i])
            for top in (2,3):
                extra = mask(rank[:top])
                out.add(tuple((a,a|extra if self.allow[a|extra] else a) for a,v in case))
        if not out:raise ValueError('No admissible starting point')
        return sorted(out)

    def neighbors(self,case,structural=True):
        # Re-optimize one *entire* read bundle, including a complete removal.
        for i,(a,v) in enumerate(case):
            for z in self.menus(a):
                if z!=v:
                    yield case[:i]+((a,z),)+case[i+1:]
        # Coordinated moves on the whole family address non-additive gains.
        for r in self.c.reads:
            b = 1<<r
            yield tuple((a,v|b if self.allow[v|b] else v) for a,v in case)
            yield tuple((a,(v&~b)|a) for a,v in case)
        if not structural:return
        # Merge, split, migrate, exchange. Repartition a pair of cores exactly
        # subject to per-core and partition-level semantic requirements.
        for i,(a,v) in enumerate(case):
            for j in range(i,len(case)):
                a2,v2 = case[j] if j!=i else (0,0)
                both = a|a2
                if both.bit_count()<2:continue
                fixed = tuple(x for l,x in enumerate(case) if l!=i and l!=j)
                g = both
                while g:
                    h = both^g
                    if g<h or g not in self.graph_options or (h and h not in self.graph_options):
                        g = (g-1)&both
                        continue
                    if {a,a2}!={g,h}:
                        changed = [g]+([h] if h else [])
                        cs = tuple(sorted([x for x,m in fixed]+changed))
                        if self.valid(cs):
                            def inherit(u):
                                primary = v if (u&a).bit_count()>=(u&a2).bit_count() else v2
                                merged = u|(primary&self.read)
                                return merged if self.allow[merged] else u
                            yield canon(fixed+tuple((u,inherit(u)) for u in changed))
                    g = (g-1)&both

    def diverse(self,cases,values):
        # Evaluate finite risk prices on the very same rollouts. Select only
        # training incumbents, then expose this bounded list to calibration.
        risk,width,res,fresh,blocked,switch,copies = values.T
        base = fresh+self.price*res+copies*self.core_price
        common = base + self.c.full_len*np.maximum(0,width-4.)
        picked = []
        for h,m,w in product((0.,1.),(.5,1.5,4.,12.),(.25,.75,1.5)):
            loss = common + h*blocked+m*self.c.full_len*risk+w*self.core_price*width
            idx = int(np.argmin(loss))
            picked.append(cases[idx])
        return list(dict.fromkeys(picked))

    def search(self,depth=24):
        start = perf_counter()
        seeds = self.seeds()
        source = seeds
        rounds = []
        last = []
        for r in range(depth+1):
            pool = (set(last)|set(source)) - set(self.train.memo)
            new = sorted(pool)
            if not new:break
            self.train.run(new,self.policy)
            cases = list(self.train.memo)
            scores = np.asarray(list(self.train.memo.values()))
            leaders = self.diverse(cases,scores)
            parents = [key for key in leaders if key not in self.touched]
            rounds.append(dict(step=r,evaluated=len(new),retained=len(leaders),parents=len(parents),
                               elapsed=perf_counter()-start))
            if not parents or r==depth:break
            self.touched.update(parents)
            source = set(z for case in parents for z in self.neighbors(case))
            last = leaders
        leaders = list(dict.fromkeys(leaders+seeds))
        return leaders,rounds

    def run(self):
        leaders,logs = self.search()
        plans,results = {},{}
        def add(key,plan,category):
            train = quick(self.c,plan,self.b.train,'original')
            cal = quick(self.c,plan,self.cal,'original')
            plans[key] = plan
            results[key] = dict(train=train,cal=cal,shape=self.b.diagnostics(plan),category=category)
        for j,case in enumerate(leaders):
            p = self.train.verify(case,self.policy)
            add(f'f{j}',p,'frequency')
            alt = rerank(self.c,p,self.b.train)
            if p['orders']!=alt['orders']:add(f't{j}',alt,'tree')
        candidates = list(plans)
        for k in ('balanced','joint','traffic','accuracy','semantic','semantic_lift'):
            add('old_'+k,dict(self.old[k],original=self.policy),'old')
        def met(k):return results[k]['cal']
        def rank(k,h):
            m = met(k)
            return (m['prefill' if h else 'fresh_static']+self.price*m['static'],-m['covered'],m['width'],k)
        baseline = met('old_balanced')
        under = [k for k in candidates if met(k)['width']<=4.]
        if not under:
            raise ValueError('No compact candidate')
        best = max(met(k)['covered'] for k in under)
        feasible = [k for k in under if met(k)['covered']>=best-.01]
        like = [k for k in candidates if met(k)['width']<=baseline['width']+.10 and
                met(k)['covered']>=baseline['covered']-.005]
        same = like+['old_balanced']
        chosen = dict(roll=min(feasible,key=lambda k:rank(k,True)),
                      fast=min(feasible,key=lambda k:rank(k,False)),
                      accuracy=min(under,key=lambda k:(-met(k)['covered'],rank(k,True))),
                      matched=min(same,key=lambda k:rank(k,True)))
        used = {n:plans[k] for n,k in chosen.items()}
        used.update({k:v for k,v in plans.items() if k.startswith('old_')})
        return dict(domain=self.b.domain,fold=self.b.fold,law=self.policy,profile=self.price,
                    geometry=[self.min_coh,self.min_recall],rounds=logs,verified=len(leaders),
                    selected=chosen,plans=used,scores=results,admissible=len(feasible),
                    match_available=len(like),training_evaluations=len(self.train.memo))
