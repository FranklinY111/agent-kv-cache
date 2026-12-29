"""Joint compilation. All program synthesis sees only the training users.

Optimization is exact for a given finite leaf family, a first-order dispatch
trace, and whole-block LCPs. Post-fit calibration and real BPE are audited
separately.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from itertools import combinations
from time import perf_counter
import numpy as np

from construct_data import (book, links, stream, source, make_plan, old_plan, signatures,
                            extract_latent_space, OPEN)
from construct_dp import bits, mask, indicators, solve


@dataclass(frozen=True)
class Prices:
    # Express a miss in full cold catalogs and width in median schema tokens.
    miss: float = 4.
    width: float = .5
    history: float = 1.
    coherence: float = 4.
    # Price for keeping one copy in the trie, in episode-equivalent loads.
    rent: float = .05
    rule: float = 1.
    resident: float = 0.
    # Physical and exposure limits. Match prior core & menu size ceilings.
    max_core: int = 4
    max_menu: int = 6
    budget: int = 2560
    # Progressively tighter floors. Levels 3 and 4 also ban negative pairs.
    floor: int = 1
    replicate: bool = True
    shared: bool = True


class Builder:
    def __init__(self,d,f,*,train=None):
        self.domain,self.fold = d,f
        self.train = stream(d,f,'train') if train is None else train
        self.flow = self.train.flow()
        self.space = extract_latent_space(d,f)
        self.score = links(d,f,self.space)
        self.cat = c = book(d)
        assert self.space['pack']['names'] == c.names
        self.n = c.n
        self.sim = self.space['sim_func']
        self.inputs = self.train.idx
        # Frequency-independent geometry, so rare functions cannot disappear.
        self.tau = float(np.quantile(self.sim[np.triu_indices(c.n,1)],.75))
        self.strong = float(np.quantile(self.sim[np.triu_indices(c.n,1)],.90))
        self.low = float(np.quantile(self.sim[np.triu_indices(c.n,1)],.25))
        self.ref = old_plan(c,f)
        self.audit = signatures(d)
        self._candidates = {}
        self._plans = {}
        self.med = float(np.median(c.tool_sizes))
        x = self.x = indicators(c.n)
        width = x.sum(1)
        self.width = width
        self.volume = x @ c.tool_sizes
        self.freq = x @ self.flow['freq']
        self.weights = self.flow['freq'] / self.flow['count']
        self.quality = ((x @ self.sim * x).sum(1) - width) / np.maximum(1.,width*(width-1))
        self.quality[width<=1] = 1.
        self.bottom = np.ones(len(width))
        ix = np.arange(len(width))
        for i,j in combinations(range(c.n),2):
            rows = (ix & (1<<i) > 0) & (ix & (1<<j) > 0)
            self.bottom[rows] = np.minimum(self.bottom[rows],self.sim[i,j])
        # Cross-entropy-free empirical exclusion loss. Axis 0 = prediction.
        self.confusion = x @ self.flow['mistakes']

    def prices(self,c,p):
        if min(p.miss,p.width,p.coherence,p.history,p.rent,p.rule,p.resident) < 0:
            raise ValueError("Negative objective weights")
        rent = p.rent * self.flow['cold'].sum()
        return self.flow['incoming'] + rent

    def family(self,c,p,fixed=None,lock=False):
        """Enumerate all feasible core, replicated-read and raw-section combinations."""
        key = (c.adaptive,p.max_core,p.max_menu,p.budget,p.floor,p.replicate,
               tuple(tuple(g) for g in fixed['cores']) if fixed is not None else None,
               tuple(tuple(g) for g in fixed['orders']) if lock else None)
        if key in self._candidates:
            return self._candidates[key]
        if fixed is not None:
            cs = np.array([mask(row) for row in fixed['cores']])
        else:
            valid = (self.width>=1) & (self.width<=p.max_core)
            if p.floor:
                floor = {1:0.,2:self.tau,3:self.tau,4:self.strong}[p.floor]
                valid &= (self.bottom>=(self.low if p.floor<3 else 0.)) & (self.quality>=floor)
            cs = np.flatnonzero(valid)
        if lock:
            vs = np.array([mask(row) for row in fixed['orders']])
            if not np.all((cs & vs) == cs) or ((vs ^ cs) & ~mask(c.reads)).any():
                raise ValueError('Illegal fixed visibility')
        else:
            extra = np.array([mask(c.reads[i] for i in bits(j)) for j in
                              range(1<<len(c.reads) if p.replicate else 1)])
            own, read = np.broadcast_arrays(cs[:,None],extra[None,:])
            ok = ((own & read)==0) & (self.width[own|read]<=p.max_menu)
            cs,vs = own[ok], (own|read)[ok]
        assert np.all(self.width[cs] <= p.max_core) and np.all(self.width[vs] <= p.max_menu)
        # A document can be anchored by the tool with strongest training evidence.
        # This enforces a global inventory, not policy correctness for each request.
        if c.adaptive:
            inc = indicators(len(c.docs))
            units = np.arange(len(inc))
            anchor = np.zeros(c.n, np.int64)
            for j,t in enumerate(self.score.argmax(0)):
                anchor[t] |= 1 << j
            # Give each primary tool at least its most relevant indivisible section.
            anchor |= (1 << self.score.argmax(1))
            need = np.zeros(len(self.x),np.int64)
            for i,a in enumerate(anchor):
                if a: need[self.x[:,i]>0] |= a
            # Include anchors of every visible tool, even on a read replica.
            good = (need[vs,None] & units[None,:]) == need[vs,None]
            i,ds = np.nonzero(good)
            cs,vs = cs[i],vs[i]
            sizes = inc @ [c.size[k] for k in c.sections]
            base = c.head_size + c.size['end'] + c.size[OPEN] + sizes[ds]
        else:
            ds = np.full(len(cs),mask(c.docs),np.int64)
            base = np.full(len(cs), c.head_size + c.size['end'])
        ok = base + self.volume[vs] <= p.budget
        if fixed is not None and set(cs[ok]) != {mask(row) for row in fixed['cores']}:
            raise ValueError("Fixed comparator does not fit the same hard constraints")
        cs,vs,ds = cs[ok],vs[ok],ds[ok]
        # Private tools cannot appear under two owners. Their relative order
        # after the movable prefix does not affect the typed-block optimum.
        cm = np.zeros(len(vs),np.int64)
        if c.adaptive:
            cm |= ds | (1 << len(c.docs))
        for j,t in enumerate(c.reads):
            cm |= ((vs >> t) & 1) << c.movable.index(f't{t}')
        fixed_vol = self.volume[cs & ~mask(c.reads)] + c.size['end']
        volume = base[ok] + self.volume[vs]
        del base
        # Avoid an [options,n] materialization for large catalogs.
        miss = self.freq[cs].copy()
        for i in range(c.n):
            miss -= self.confusion[cs,i] * ((vs >> i) & 1)
        assert (miss>=0).all()
        dloss = np.zeros(len(cs))
        if c.adaptive:
            # Expected omitted weak relevance to the predicted primary, not
            # an estimate of the probability of a safety violation.
            weights = self.x @ (self.score * self.flow['freq'][:,None])
            for i in range(len(c.docs)):
                dloss += weights[cs,i]*(1-((ds>>i)&1))
        result = dict(core=cs,visible=vs,docs=ds,common=cm,private=fixed_vol,volume=volume,
                      miss=miss,doc_loss=dloss)
        self._candidates[key] = result
        return result

    def fit(self,p=Prices(),*,adaptive=False,fixed=None,lock=False):
        start = perf_counter()
        c = book(self.domain,adaptive)
        a = self.family(c,p,fixed,lock)
        price = self.prices(c,p)
        q = self.flow['count']
        cs,vs = a['core'],a['visible']
        # Units are total token equivalents over the training trajectories.
        sem = ((self.tau-self.quality[cs]) * (self.width[cs]-1) * self.med * q / self.n)
        terms = dict(private=price[cs]*a['private'], lost=p.history*self.flow['lost'][cs],
                     exclusion=p.miss*c.full_len*a['miss'],
                     width=p.width*self.med*(self.freq[cs]+self.width[cs])*(self.width[vs]-1),
                     resident=p.resident*self.freq[cs]*a['volume'],
                     affinity=p.coherence*sem,
                     omission=p.rule*c.all_docs*a['doc_loss'])
        if p.shared:
            common = a['common']
            size,req,ban = c.lengths,c.required,c.forbidden
        else:
            # Same legal leaves. Pretend that nothing beyond the root can be shared.
            common = np.zeros_like(a['common'])
            size,req,ban = [],None,None
            terms['unshared'] = price[cs]*(indicators(len(c.movable)) @ c.lengths)[a['common']]
        costs = sum(terms.values())
        dp = solve(cs,common,costs,price,size,required_before=req,forbidden_before=ban)
        paths, cores, rows = [],[],[]
        for s, blocks, k in sorted(dp.paths(),key=lambda v: min(bits(v[0]))):
            core = list(bits(s))
            cores.append(core)
            rows.append(k)
            if p.shared:
                order = [c.movable[j] for j in blocks]
                path = [*c.root, *order, *[f't{i}' for i in core if i not in c.reads], 'end']
            else:
                order = core+list(bits(int(vs[k])^s))
                path = c.path(order,list(bits(a['docs'][k])))
            assert set(path) == set(c.path(list(bits(vs[k])),list(bits(a['docs'][k]))))
            assert len(path)==len(set(path)) and c.volume(path)<=p.budget
            paths.append(path)
        root = c.head_size*price[-1]
        breakdown = {k:float(term[rows].sum()/q) for k,term in terms.items()}
        breakdown['root'] = float(root/q)
        breakdown['promoted'] = float((dp.value - costs[rows].sum())/q)
        certificate = dict(value=float((dp.value+root)/q),parts=breakdown,
                           states=dp.states,options=dp.nrows,bytes=dp.bytes,
                           seconds=dp.seconds,elapsed=perf_counter()-start,
                           inputs=len(self.inputs),calibration_used=False,
                           exclusions=int(a['miss'][rows].sum()),
                           bridge='shared' if p.shared else 'no-sharing objective')
        plan = make_plan(c,cores,paths,params=asdict(p),solver=certificate)
        # Independent recomputation from the tree's emitted paths.
        audited = self.verify(plan,c,p)
        if not np.isclose(certificate['value'],audited['objective'],rtol=1.e-9,atol=1.e-6):
            raise AssertionError((certificate['value'],audited))
        certificate['independent'] = audited
        return plan

    def verify(self,plan,c,p):
        """No DP arrays. Sum costs directly over incoming calls, cuts and trie edges."""
        t = self.train
        k = len(plan['cores'])
        owner = np.empty(c.n,int)
        available = np.zeros((k,c.n),bool)
        lengths, raw, omitted, cohesion, footprint = [], [], [], 0., set()
        for j,(core,order,units,path) in enumerate(zip(plan['cores'],plan['orders'],plan['docs'],plan['paths'])):
            owner[core] = j
            available[j,order] = True
            lengths.append(c.volume(path))
            raw.append(len(order))
            omitted.append(set(c.docs)-set(units))
            if len(core)>1:
                similarity = np.mean([self.sim[i,jj] for i,jj in combinations(core,2)])
                cohesion += (self.tau - similarity)*(len(core)-1)*self.med/self.n
            for h,b in enumerate(path):
                # Last marker is a private leaf continuation in the analytic cost.
                scope = j if b=='end' or (not p.shared and h>=len(c.root)) else -1
                footprint.add((scope,tuple(path[:h+1])))
        trie = sum(c.size[row[-1]] for _,row in footprint)
        dest = owner[t.top]
        prev = np.roll(dest,1)
        switched = (prev != dest) | t.start
        dist = np.zeros((k+1,k))
        for i,x in enumerate(plan['paths']):
            for j,y in enumerate(plan['paths']):
                if i == j:
                    continue
                prefix = []
                for u,v in zip(x,y):
                    if u!=v or u=='end' or (not p.shared and len(prefix)==len(c.root)):
                        break
                    prefix.append(u)
                dist[i,j] = lengths[j]-c.volume(prefix)
        dist[-1,:] = lengths
        fresh = dist[np.where(t.start,-1,prev),dest].sum()
        blocked = t.prior[switched].sum()
        risk = (~available[dest,t.y]).sum()
        om = sum(self.score[a,b] for a,j in zip(t.top,dest) for b in omitted[j])
        w = (np.asarray(raw)[dest]-1).sum()
        smooth = (np.asarray(raw)[owner]-1).sum()
        resident = np.asarray(lengths)[dest].sum()
        opening = p.rent*t.start.sum()*trie
        value = (fresh + opening + p.history*blocked + p.miss*c.full_len*risk
                 + p.width*self.med*(w+smooth) + p.rule*c.all_docs*om
                 + p.resident*resident)/len(t.y)+p.coherence*cohesion
        return dict(objective=float(value),fresh_blocks=int(fresh),trie_blocks=int(trie),
                    history_lost=int(blocked),miss=int(risk),width=int(w+len(t.y)))

    def semantic(self):
        # A purely functional baseline, independent of call transition weights.
        c = self.cat
        valid = (self.width>=1) & (self.width<=4) & (self.bottom>=self.low)
        valid &= (self.volume + c.head_size+c.size['end'] <= 2560)
        cs = np.flatnonzero(valid)
        costs = (self.tau-self.quality[cs]) * (self.width[cs]-1)
        r = solve(cs,np.zeros(len(cs),int),costs,np.zeros(1<<c.n),[])
        cores = [list(bits(s)) for s,_,_ in r.paths()]
        return make_plan(c,cores,[c.path(row) for row in cores])

    def diagnostics(self,plan):
        groups,orders = plan['cores'],plan['orders']
        def pairs(gs):
            return [pair for g in gs for pair in combinations(g,2)]
        pi, pe = pairs(groups),pairs(orders)
        def score(links,items):
            return float(np.mean([links[i,j] for i,j in items])) if items else None
        a = {k:score(v,pi) for k,v in self.audit.items()}
        sim = self.sim
        neg = sum(sim[i,j]<0 for i,j in pi)
        single = sum(len(core)==1 for core in groups)
        cm = np.zeros((self.n,self.n),bool)
        for g in groups:
            cm[np.ix_(g,g)] = True
        np.fill_diagonal(cm, False)
        positive = np.maximum(0,sim-self.tau)
        np.fill_diagonal(positive,0)
        affinity_recall = float(positive[cm].sum()/positive.sum())
        return dict(k=len(groups),singleton=single,internal_pairs=len(pi),
                    coherence=score(sim,pi),visible=score(sim,pe),negative=int(neg),
                    affinity_recall=affinity_recall,**a,
                    copies=sum(map(len,orders))-self.n,peak=max(plan['dist'][-1]),
                    document_count=sum(map(len,plan['docs'])),trie=plan['trie'])
