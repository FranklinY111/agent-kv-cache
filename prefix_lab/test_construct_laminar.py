"""Independent enumeration of occurrence covers, including crossing conflicts."""
from itertools import combinations,product
import unittest
import numpy as np
from construct_laminar import BlockProblem,crosses
from construct_dp import bits


def unrestricted_reference(p):
    opts = []
    for b,needs in enumerate(p.demand):
        groups = []
        for k in range(1,2 if p.single[b] else needs.bit_count()+1):
            for picks in combinations(range(1,p.all+1),k):
                members = [{j for j in range(p.n) if s&(1<<j)} for s in picks]
                if not all(set(bits(needs))&a for a in members):
                    continue
                if not all(not a&b for a,b in combinations(members,2)):
                    continue
                if set(bits(needs))<=set.union(*members):
                    groups.append([(b,s) for s in picks])
        opts.append(groups)
    best = float('inf')
    for option in product(*opts):
        rows = sum(option,[])
        sets = [set(bits(s)) for _,s in rows]
        if any(x&y and not x<=y and not y<=x for x,y in combinations(sets,2)):
            continue
        if any(sum(p.sizes[b] for b,s in rows if j in bits(s))>p.capacity for j in range(p.n)):
            continue
        def entry(s):
            return (sum(p.cold[j] for j in bits(s))
               +sum(p.flow[i,j] for i in range(p.n) if i not in bits(s) for j in bits(s)))
        loss = sum(p.sizes[b]*(p.rent+entry(s)+sum(p.carrying[b,j] for j in bits(s))) for b,s in rows)
        best = min(best,loss)
    return best


class TestLaminar(unittest.TestCase):
    def test_full_oracle(self):
        rng = np.random.default_rng(32)
        for k in range(14):
            p = BlockProblem(rng.integers(1,8,4).tolist(),rng.integers(1,15,4),
                 rng.random(4)<.5,rng.integers(0,5,3),rng.integers(0,8,(3,3)),
                 rng.random((4,3))*3,k/7,60)
            oracle = unrestricted_reference(p)
            opt = p.optimize()
            self.assertAlmostEqual(oracle,opt['certificate']['objective'])
            self.assertLessEqual(opt['certificate']['valid_lower'],oracle+1.e-6)
            self.assertTrue(opt['certificate']['all_sets'])
            self.assertLess(opt['certificate']['mip_gap'],1.e-6)
            for i,path in enumerate(opt['paths']):
                self.assertEqual(len(set(path)),len(path))
                self.assertTrue(all(b in path for b,s in enumerate(p.demand) if s&(1<<i)))
            for b in range(p.b):
                best = min(p.rate(s)[b] for s in range(1,8) if p.demand[b]&s==p.demand[b])
                self.assertAlmostEqual(best,p.rate(p.lower_bound()[1][b])[b])

    def test_sole_principal(self):
        p = BlockProblem([3,6],np.array([2,3]),np.array([True,True]),np.ones(3),np.zeros((3,3)),
                         np.ones((2,3)),0.,5)
        self.assertTrue(crosses(3,6))
        with self.assertRaises(AssertionError):
            p.check([(0,3),(1,6)])
        result = p.optimize()
        self.assertEqual(len(result['rows']),2)
        self.assertIn(7,dict(result['rows']).values())
        p.single[1] = False
        result = p.optimize(allow_extra=False)
        self.assertEqual(len(result['rows']),3)
        self.assertEqual(result['certificate']['extra'],0)


if __name__=='__main__':
    unittest.main()
