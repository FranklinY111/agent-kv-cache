"""Exact tool assignment with one optional shared read schema per sibling pair."""
from dataclasses import dataclass, asdict
from itertools import combinations
from types import SimpleNamespace
import re
import numpy as np
from orchestrate_layout import catalog
from partition import solve, _matrix, bits
from partition_tau import tokenizer, length


@dataclass(frozen=True)
class Prices:
    switch: float = 256.
    miss: float = 1024.
    extra: float = 32.
    similarity: float = 96.
    dependency: float = 256.
    parallel: float = 512.
    leaf: float = 4.


def similarity(schemas, names):
    words = []
    for k in names:
        fn = schemas[k]["function"]
        args = list(fn.get("parameters",{}).get("properties",{}))
        words.append(set(re.findall(r"[a-z]+"," ".join([k]+args).lower())))
    return np.asarray([[len(x&y)/max(1,len(x)*len(y))**.5 if i != j else 0.
                        for j,y in enumerate(words)] for i,x in enumerate(words)])


def statistics(n, y, top, episodes, dep=(), parallel=()):
    """Matrices indexed by [current prediction, previous prediction or gold].

    Dependency entries are [consumer, producer], parallel is counted once.
    """
    y,top,episodes = map(np.asarray,(y,top,episodes))
    if len(y)==0 or not (y.shape == top.shape == episodes.shape) or any(
            np.any((x<0)|(x>=n)) for x in (y,top)):
        raise ValueError("Missing or unaligned training data")
    def pairs(a,b):
        m = np.zeros((n,n))
        np.add.at(m,(a,b),1)
        return m/len(y)
    def edges(rows):
        if len(rows)==0:
            return np.zeros((n,n))
        i,j = np.asarray(rows, dtype=int).T
        if min(i.min(),j.min()) < 0 or max(i.max(),j.max())>=n:
            raise ValueError("Unrecognized tool index")
        return pairs(j,i)
    valid = episodes[1:]==episodes[:-1]
    if np.sum(~valid)+1 != len(np.unique(episodes)):
        raise ValueError("Non-contiguous episode")
    return SimpleNamespace(f=np.bincount(top,minlength=n)/len(y),
        T=pairs(top[1:][valid],top[:-1][valid]), M=pairs(top,y), D=edges(dep),
        P=edges(parallel), cold=(len(y)-valid.sum())/len(y))


def lcp(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))


def distances(prefixes):
    ids = [tokenizer().encode(p, add_special_tokens=False).ids for p in prefixes]
    return np.asarray([[len(b)-lcp(a,b) for b in ids] for a in ids]+[[len(b) for b in ids]])


class Compiler:
    """All feasible families of <=5 tools. One anchor may be visible in two leaves."""
    def __init__(self,schemas,policy,read_tools,budget=2560,zone=""):
        self.cat = c = catalog(schemas,policy)
        self.names, self.n, self.budget = c.names,len(c.names),budget
        if not 1<=self.n<=20 or set(read_tools)-set(self.names):
            raise ValueError("Expected 1-20 tools and a read subset from this inventory")
        if any(k != v["function"]["name"] for k,v in schemas.items()):
            raise ValueError("Mismatched tool identifiers")
        self.root = c.open+c.middle+zone+"Family"
        self.trunk = length(self.root)
        self.sim = similarity(schemas,c.names)
        self.overhead = length(" A\nLeaf A\n")+length(c.close)
        self.join = length(" A\nLeaf")
        self.weights = np.array(c.w)
        rows = []
        # A owns the anchor c. B borrows c. Entries store ownership, never replicas.
        for size in range(1, min(5,self.n)+1):
            for indices in combinations(range(self.n),size):
                family = sum(1<<i for i in indices)
                if size <=4:
                    rows.append((family,family,0,-1))
                for anchor in indices:
                    if c.names[anchor] not in read_tools:
                        continue
                    rest = [i for i in indices if i!=anchor]
                    for k in range(1,min(3,size-1)+1):
                        for borrowed in combinations(rest,k):
                            b = sum(1<<i for i in borrowed)
                            rows.append((family,family^b,b,anchor))
        rows = np.asarray(sorted(rows),dtype=np.int32)
        masks = np.unique(np.r_[0,rows[:,:3].ravel()])
        membership = _matrix(masks,self.n).T
        sizes = np.rint(membership@self.weights).astype(int) + self.overhead
        family,a,b = np.searchsorted(masks,rows[:,:3]).T
        core = np.where(rows[:,3]<0,0,self.weights[rows[:,3]])
        good = (np.maximum(sizes[a],sizes[b]+core)+self.trunk<=budget)
        if not np.all(good[rows[:,0]==(rows[:,0]&-rows[:,0])]):
            raise ValueError("A single tool and policy exceed the static budget")
        self.rows, self.masks = rows[good],masks
        self.family,self.a,self.b = family[good],a[good],b[good]
        self.core,self.sizes,self.membership = core[good],sizes,membership

    def costs(self,stats,prices):
        u=self.membership
        def inside(m):
            return ((u@m)*u).sum(axis=1)
        f = u@stats.f
        entry = f-inside(stats.T)
        exposures = stats.f[:,None]*self.sim
        leaf = (entry*(self.sizes+prices.switch)
                +prices.miss*(f-inside(stats.M))
                +prices.extra*f*(u.sum(axis=1)-1)
                +prices.similarity*inside(exposures)
                +prices.dependency*(u@stats.D.sum(axis=1)-inside(stats.D))
                +prices.parallel*inside(stats.P)
                +prices.leaf*(u.sum(axis=1)>0))
        a,b,c = self.a,self.b,self.rows[:,3]
        # Movement between siblings is exactly the two entry counts minus family entries.
        sibling = entry[a]+entry[b]-entry[self.family]
        def borrowed(m):
            return (u@m)[b,c]
        return (leaf[a]+leaf[b]+entry[b]*self.core-sibling*(self.core+self.join)
                -prices.miss*borrowed(stats.M)-prices.dependency*borrowed(stats.D)
                +prices.extra*f[b]+prices.similarity*borrowed(exposures))

    def optimize(self,stats,prices=Prices(),share=True):
        costs = self.costs(stats,prices)
        permit = np.flatnonzero((self.rows[:,3]<0)|share)
        # Costs are independent outside a family. Keep the best split of each union.
        order = permit[np.lexsort((costs[permit],self.rows[permit,0]))]
        ids, first = np.unique(self.rows[order,0],return_index=True)
        choices=order[first]
        columns = SimpleNamespace(n=self.n,m=ids.astype(np.uint32))
        chosen,proof = solve(columns,costs[choices],self.n)
        if chosen is None or abs(proof["lower"]-proof["cost"])>1e-4:
            raise ValueError("No certified cover")
        picks = choices[np.searchsorted(ids,chosen)]
        out = self.emit(self.rows[picks])
        offset = stats.cold*(self.trunk-prices.switch)
        proof.update(full_cost=proof["cost"]+offset, bound=proof["lower"]+offset,
                     variants=len(permit),prices=asdict(prices))
        out["proof"]=proof
        return out

    def emit(self,rows):
        groups, mapping = [],{}
        for fi,(_,a,b,c) in enumerate(rows):
            for j,mask in enumerate((a,b)):
                if not mask:
                    continue
                own = list(bits(int(mask)))
                common = [] if c<0 else [int(c)]
                rest = [i for i in own if i!=c]
                core = "".join(self.cat.tool[i] for i in common)
                tail = "".join(self.cat.tool[i] for i in rest)+self.cat.close
                parent = self.root+" "+chr(65+fi)+"\n"
                tag = "Leaf "+chr(65+j)+"\n"
                text = parent+core+tag+tail
                flat = parent+tag+core+tail
                names = [self.names[i] for i in common+rest]
                size = self.trunk+self.overhead+sum(self.cat.w[i] for i in common+rest)
                if len(names)>4 or size>self.budget or length(text)!=size or length(flat)!=size:
                    raise ValueError("Template is not additive or exceeds budget")
                for i in own:
                    if self.names[i] in mapping:
                        raise ValueError("Non-unique owner")
                    mapping[self.names[i]]=len(groups)
                groups.append(dict(parent=fi,owned=[self.names[i] for i in own],tools=names,
                      common=[self.names[i] for i in common],tokens=size,prefix=text,flat=flat))
        if sorted(mapping)!=self.names:
            raise ValueError("Incomplete tool cover")
        # Certify against true token boundaries, not string lengths.
        for key in ("prefix","flat"):
            dist = distances([s[key] for s in groups])
            for i,p in enumerate(groups):
                for j,q in enumerate(groups):
                    if i==j:
                        continue
                    shared=0
                    if p["parent"]==q["parent"]:
                        shared=self.join+(self.cat.w[self.names.index(p["common"][0])] if key=="prefix" else 0)
                    if dist[i,j]!=q["tokens"]-self.trunk-shared:
                        raise ValueError("Unexpected token prefix")
        return dict(groups=groups, owner=mapping, trunk=self.trunk, budget=self.budget)

    def fixed(self,plan):
        rows = [(0,self.cat.mask(s["tools"]),0,-1) for s in plan["slots"]]
        return self.emit(rows)
