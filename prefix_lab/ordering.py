"""One-step recourse. Exact for atomic prefix blocks, deterministic ties."""
from functools import lru_cache
from collections import Counter
from tokenizers import Tokenizer
from data import MODEL
TOKENIZER=Tokenizer.from_file(str(MODEL.parent/'tokenizer.json'))
@lru_cache(maxsize=512)
def length(text):
    return len(TOKENIZER.encode(text,add_special_tokens=False).ids)

def best_order(current,prev,sizes,future,base=None,discount=1.0,pred=None):
    # future: weighted scenarios of feasible sets. Empty set denotes the end.
    # base: depth already served by other retained paths per scenario.
    base=base or {}
    pred={s:set(v) for s,v in (pred or {}).items()}
    # Restrict a common partial order only AFTER taking transitive closure.
    for s in pred:
        more=list(pred[s])
        while more:
            p=more.pop()
            for q in pred.get(p,()):
                if q not in pred[s]:
                    pred[s].add(q)
                    more.append(q)
        if s in pred[s]:raise ValueError('Cyclic precedence constraints')
    current=tuple(current)
    bits={s:1<<i for i,s in enumerate(current)}
    if len(bits)!=len(current):raise ValueError('One block per stable skill ID is required')
    masks=[sum(bits[i] for i in pred.get(s,()) if i in bits) for s in current]
    total=sum(future.values()) or 1
    scenarios=[]
    for row,w in future.items():
        if not row or w<=0:continue
        # A predecessor that is active only in the future blocks this
        # prefix. A predecessor in the current set is enforced by masks.
        ok=sum(bits[s] for s in row if s in bits and
               not any(j in row and j not in bits for j in pred.get(s,())))
        scenarios.append((ok,w,base.get(row,0)))
    @lru_cache(None)
    def solve(mask,aligned):
        k=mask.bit_count()
        if k==len(current):return (0.,())
        depth=sum(sizes[s] for s in current if mask&bits[s])
        best=None
        for i,s in enumerate(current):
            if bits[s]&mask or masks[i]&~mask:continue
            m=mask|bits[s]
            a=aligned and k<len(prev) and prev[k]==s
            gain=sizes[s]*int(a)
            gain+=discount*sum(w*(max(0,depth+sizes[s]-b)-max(0,depth-b))
                               for u,w,b in scenarios if u&m==m)/total
            v,tail=solve(m,a)
            if best is None or gain+v>best[0]+1e-8:
                best=gain+v,(s,)+tail
        if best is None:raise ValueError('Cyclic precedence constraints')
        return best
    return solve(0,True)

def order_skills(mode,prev,names,freq,trans,texts):
    if mode in ('alpha','early'):return sorted(names)
    ranked=sorted(names,key=lambda s:(-freq[s],s))
    if mode=='frequency':return ranked
    if mode=='sticky':
        pref=[]
        for s in prev:
            if s not in names:break
            pref.append(s)
        return pref+[s for s in ranked if s not in pref]
    if mode!='joint':raise ValueError(mode)
    if len(names)>8:return order_skills('sticky',prev,names,freq,trans,texts)
    future=trans.get(tuple(sorted(names)),Counter())
    sizes={s:length(texts[s]) for s in ranked}
    return list(best_order(ranked,prev,sizes,future)[1])
