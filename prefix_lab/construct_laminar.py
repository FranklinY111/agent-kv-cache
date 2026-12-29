"""Scalable backend. A prefix occurrence is a set of leaves, not a pairwise edge.

The occurrences in a physical trie are laminar. An admissible collection of
nested/disjoint sets induces a serialization by sorting larger sets first.
This module chooses *where* to place each typed block. A non-replicable
block has one occurrence even when multiple scopes require it.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
import networkx as nx
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from construct_dp import mask,bits


def crosses(s,t):
    return bool((s & t) and (s & ~t) and (t & ~s))


def clusters(affinity):
    """Deterministic average-link proposals, with no requested cluster count."""
    n = len(affinity)
    nodes = [(j,) for j in range(n)]
    while len(nodes)>1:
        _,i,j = min((-affinity[np.ix_(x,y)].mean(),i,j)
                    for i,x in enumerate(nodes) for j,y in enumerate(nodes) if i<j)
        merged = nodes[i]+nodes[j]
        nodes = [x for k,x in enumerate(nodes) if k not in (i,j)]+[merged]
        yield mask(merged)


def candidate_sets(n,demands,matrices,small=2):
    sets = {mask(x) for k in range(1,small+1) for x in combinations(range(n),k)}
    sets.add((1<<n)-1)
    sets.update(demands)
    for a in matrices:
        sets.update(clusters(a))
        for i,row in enumerate(a):
            order = np.argsort(-row,kind='stable')
            others = [int(j) for j in order if j!=i and row[j]>0]
            for k in (1,2,3,4,6,8):
                sets.add(mask([i]+others[:k]))
    return sets


@dataclass
class BlockProblem:
    demand: list           # One mask of required leaves per content block
    sizes: np.ndarray      # Exact token lengths
    single: np.ndarray     # Whether replication in different trie nodes is prohibited
    cold: np.ndarray       # Cold starts per leaf
    flow: np.ndarray       # Directed switches, from row to column
    carrying: np.ndarray   # (block,leaf) resident and scope penalty per token
    rent: float
    capacity: int          # Available for the blocks, excluding mandatory root and footer

    def __post_init__(self):
        self.n = len(self.cold)
        self.b = len(self.demand)
        self.all = (1<<self.n)-1
        self.mandatory = np.array([[bool(s & (1<<i)) for i in range(self.n)] for s in self.demand])
        if self.sizes.shape!=(self.b,) or self.single.shape!=(self.b,) or self.carrying.shape!=(self.b,self.n):
            raise ValueError("Block dimensions")
        if not self.b or self.n<1 or self.flow.shape!=(self.n,self.n) or self.rent<0:
            raise ValueError("Invalid workload")
        if not all(np.isfinite(a).all() and (a>=0).all() for a in
                   (self.sizes,self.cold,self.flow,self.carrying)):
            raise ValueError("Invalid costs")
        if any(not 0<s<=self.all for s in self.demand) or min(self.sizes)<=0:
            raise ValueError("Empty or invalid declaration")
        if max(self.sizes@self.mandatory)>self.capacity:
            raise ValueError("An indivisible skill does not fit")
        self._rate = {}

    def rate(self,s):
        if s not in self._rate:
            active = np.zeros(self.n,bool)
            active[list(bits(s))] = True
            v = self.cold[active].sum()+self.flow[np.ix_(~active,active)].sum()+self.rent
            other = self.carrying[:,active].sum(1)
            self._rate[s] = self.sizes*(v+other)
        return self._rate[s]

    def lower_bound(self):
        """Unrestricted minimum per block. Ignore crossings and capacity.

        Multiple disjoint copies can be unioned without increasing the
        relaxed cost. An s-t cut thus suffices even for replicable blocks.
        """
        n = self.n
        lb, relaxed = 0., []
        for b in range(self.b):
            g = nx.DiGraph()
            extra = self.cold + self.carrying[b]
            huge = 1.+float(extra.sum()+self.flow.sum())
            for i in range(n):
                g.add_edge('source',i,capacity=float(extra[i]))
                if self.mandatory[b,i]:
                    g.add_edge(i,'sink',capacity=huge)
                for j in np.flatnonzero(self.flow[i]):
                    if i!=j:
                        g.add_edge(i,int(j),capacity=float(self.flow[i,j]))
            w,(_,group) = nx.minimum_cut(g,'source','sink',flow_func=nx.algorithms.flow.edmonds_karp)
            s = mask(i for i in group if i!='sink')
            assert s & self.demand[b] == self.demand[b]
            val = (float(w)+self.rent)*self.sizes[b]
            if not np.isclose(val,self.rate(s)[b],atol=1.e-5):
                raise ValueError(('check cut',val,s,self.rate(s)[b]))
            lb += val
            relaxed.append(s)
        return float(lb),relaxed

    def check(self,rows):
        exposed = np.zeros_like(self.mandatory,np.int32)
        seen = np.zeros(self.b,int)
        used = set()
        total = 0.
        for b,s in rows:
            assert s>0 and s<=self.all and s&self.demand[b]
            total += self.rate(s)[b]
            exposed[b,list(bits(s))] += 1
            seen[b] += 1
            used.add(s)
        assert all(not crosses(x,y) for x,y in combinations(used,2))
        assert np.all(seen[self.single]==1)
        assert (exposed<=1).all() and np.all(exposed[self.mandatory]==1)
        assert np.all(self.sizes@exposed<=self.capacity)
        return float(total),exposed

    def serialize(self,rows):
        self.check(rows)
        # Within one node sort once for the entire subtree. A block can occur
        # twice across disjoint subtrees only when replication is authorized.
        order = sorted(rows,key=lambda z:(-z[1].bit_count(),z[1],z[0]))
        return [[b for b,s in order if s&(1<<i)] for i in range(self.n)]

    def columns(self,sets,allow_extra=True):
        singles = [self.rate(1<<i) for i in range(self.n)]
        for s in sorted(sets):
            members = list(bits(s))
            cost = self.rate(s)
            sum_single = sum(singles[j]*self.mandatory[:,j] for j in members)
            for b,needed in enumerate(self.demand):
                if (s&needed)==0 or (not allow_extra and s&~needed):
                    continue
                if self.single[b]:
                    if s&needed != needed:
                        continue
                elif len(members)>1 and cost[b]>=sum_single[b]-1.e-9:
                    # Replace with required singleton copies. This never adds
                    # crossings or load. Do not prune single-owner options.
                    continue
                yield b,s

    def optimize(self,sets=None,*,allow_extra=True,seconds=120.,gap=1.e-7):
        begin = perf_counter()
        lower,relaxed = self.lower_bound()
        if sets is None:
            if self.n>12:
                raise ValueError("Provide a candidate family above 12 leaves")
            sets = set(range(1,self.all+1))
        else:
            sets = set(sets) | set(self.demand) | {1<<i for i in range(self.n)} | {self.all}
        if allow_extra:
            sets.update(relaxed)
        if any(not 0<s<=self.all for s in sets):
            raise ValueError("Bad candidate set")
        cols = list(self.columns(sets,allow_extra))
        active = sorted(set(s for _,s in cols if 1<s.bit_count()<self.n))
        flags = {s:len(cols)+i for i,s in enumerate(active)}
        nvar = len(cols)+len(active)
        objective = np.zeros(nvar)
        a,b,v,lo,hi = [],[],[],[],[]
        def row(terms,low,high):
            for var,w in terms:
                a.append(len(lo))
                b.append(var)
                v.append(w)
            lo.append(low)
            hi.append(high)

        cover = [[[] for _ in range(self.n)] for _ in range(self.b)]
        caps = [[] for _ in range(self.n)]
        use = {s:[] for s in active}
        for j,(i,s) in enumerate(cols):
            objective[j] = self.rate(s)[i]
            for u in bits(s):
                cover[i][u].append((j,1))
                caps[u].append((j,int(self.sizes[i])))
            if s in flags:
                row([(j,1),(flags[s],-1)],-np.inf,0)
                use[s].append((j,1))
        for i in range(self.b):
            for u in range(self.n):
                if cover[i][u] or self.mandatory[i,u]:
                    row(cover[i][u],int(self.mandatory[i,u]),1)
        for terms in caps:
            row(terms,0,self.capacity)
        for s,j in flags.items():
            row(use[s]+[(j,-1)],0,np.inf)
        conflicts = 0
        for x,y in combinations(active,2):
            if crosses(x,y):
                row([(flags[x],1),(flags[y],1)],-np.inf,1)
                conflicts += 1
        mat = coo_matrix((v,(a,b)),shape=(len(lo),nvar)).tocsc()
        opts = dict(time_limit=float(seconds),mip_rel_gap=float(gap),presolve=True)
        result = milp(objective,integrality=np.ones(nvar),bounds=Bounds(0,1),
                      constraints=LinearConstraint(mat,lo,hi),options=opts)
        if result.x is None:
            raise RuntimeError(result.message)
        assert np.max(np.abs(result.x-np.round(result.x)))<1.e-4
        chosen = [pair for flag,pair in zip(result.x,cols) if flag>.5]
        primal,m = self.check(chosen)
        assert np.isclose(primal,result.fun,rtol=1.e-6) and primal>=lower-1.e-5
        cert = dict(columns=len(cols),candidate_sets=len(sets),conflicts=conflicts,
                    max_bytes_in_tokens=int((self.sizes@m).max()),objective=primal,
                    valid_lower=lower,gap_to_bound=float((primal-lower)/max(1.e-12,lower)),
                    mip_bound=float(result.mip_dual_bound),mip_gap=float(result.mip_gap),
                    status=result.message,seconds=perf_counter()-begin,
                    occurrences=len(chosen),extra=int((m-self.mandatory).sum()),
                    all_sets=len(sets)==self.all)
        return dict(certificate=cert,rows=chosen,paths=self.serialize(chosen))
