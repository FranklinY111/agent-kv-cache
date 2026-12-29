import unittest,random,itertools,math
from data import SEEDS,SKILLS,sample,split,LINKS,refs
from ordering import best_order
from retention import act,reachable,common
from replay import lcp,prefix
from radix import volume,freed,match,prune
from retrieve import D

class Tests(unittest.TestCase):
    def test_split(self):
        dev,holdout=split()
        for seed in SEEDS:
            s=sample(seed)
            self.assertEqual(len({r['supervision_id'] for r in s}),500)
            self.assertFalse(set(dev)&{r['supervision_id'] for r in s})
        self.assertEqual(len(set(D.values())),6)
        self.assertEqual(len(set().union(*LINKS.values())),53)
    def test_lcp(self):
        self.assertEqual(lcp([],[]),0)
        self.assertEqual(lcp([1,2,3,4],[1,5,3,4]),1)
        self.assertEqual(lcp([1]*514,[1]*515),514)
    def test_sort(self):
        g=random.Random(44)
        for _ in range(40):
            x=list(range(5))
            p=[g.choice([0,.2,.5,.8,1]) for j in x]
            a=[g.random()*20 for j in x]
            def benefit(r):
                return sum(a[i]*math.prod(p[k] for k in r[:j]) for j,i in enumerate(r))
            y=sorted(x,key=lambda i:a[i]/(1-p[i]) if p[i]<1 else float('inf'),reverse=True)
            self.assertAlmostEqual(benefit(y),max(map(benefit,itertools.permutations(x))))
    def test_counterexample(self):
        s={'a':4,'b':3}
        p={('a',):.6,('b',):.4}
        self.assertEqual(best_order('ab',(),s,p)[1],('a','b'))
        self.assertEqual(best_order('ab',(),s,p,{('a',):4})[1],('b','a'))
    def test_slot_joint(self):
        g=random.Random(123)
        for _ in range(175):
            z=list('abcdef')
            sizes={i:g.randint(1,40) for i in z}
            k=g.randint(1,4)
            rows=[tuple(g.sample(z,g.randint(0,4))) for i in range(k)]
            p={tuple(sorted(g.sample(z,g.randrange(7)))):g.random() for j in range(5)}
            current=tuple(g.sample(z,g.randint(1,5)))
            j,x,score=act(rows,list(range(k)),current,p,'joint',sizes)
            def brute(q,r):
                new=rows[:q]+[r]+rows[q+1:]
                return common(r,rows[q],sizes)+sum(w*max(reachable(path,u,sizes) for path in new)
                    for u,w in p.items())/sum(p.values())
            self.assertAlmostEqual(score,brute(j,x))
            self.assertAlmostEqual(score,max(brute(q,r) for q in range(k) for r in itertools.permutations(current)))
    def test_precedence(self):
        # The shared DAG is restricted to each active set.
        pred={'b':['a'],'c':['b'],'d':['a']}
        s={'a':2,'b':3,'c':11,'d':4}
        curr='acd'
        p={'bc':3,'abcd':2,'ac':1,'':1}
        closure={**pred,'c':['a','b']}
        def legal(row):return all(row.index(j)<row.index(i) for i in row for j in closure.get(i,()) if j in row)
        value,seq=best_order(curr,'cd',s,p,pred=pred)
        def gains(x):
            return common(x,'cd',s)+sum(w*max(common(x,y,s) for y in itertools.permutations(u) if legal(y))
                    for u,w in p.items())/sum(p.values())
        self.assertTrue(legal(seq))
        self.assertAlmostEqual(value,max(gains(x) for x in itertools.permutations(curr) if legal(x)))
        with self.assertRaises(ValueError):
            best_order(curr,(),s,p,pred={'a':['c'],'c':['a']})
    def test_radix(self):
        a,b,c=sorted(SKILLS)[:3]
        anchors=[(a,),(a,b),(a,c),(b,a)]
        # Independent two-pass check via explicit per-token trie.
        trie={}
        n=0
        for x in anchors:
            cur=trie
            for token in prefix(x):
                if token not in cur:
                    cur[token]={}
                    n+=1
                cur=cur[token]
        self.assertEqual(n,volume(anchors))
        for x in anchors:
            self.assertEqual(n-volume([h for h in anchors if h!=x]),freed(x,anchors))
        for policy in ['lru','value','domain']:
            K,k,_=prune((b,),dict(zip(anchors,range(4))),6,14500,{(a,):1,(b,):2},policy)
            self.assertEqual(k,volume(K))
            self.assertLessEqual(k,14500)
if __name__=='__main__':unittest.main(verbosity=2)
