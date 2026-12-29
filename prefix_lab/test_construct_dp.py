"""Small exhaustive oracle, independent of the tree dynamic program."""
from itertools import permutations
import unittest
import numpy as np

from construct_dp import bits, mask, solve, entering


def brute_force(owners, common, cost, cold, arcs, size, rent, req=None, ban=None):
    # Enumerate exact covers times *all* permutations on each leaf and add
    # token costs by literal adjacent path matching, plus a set of trie paths.
    n = len(cold)
    req = req or [0]*len(size)
    ban = ban or [0]*len(size)
    def orders(row):
        for p in permutations(bits(common[row])):
            seen = 0
            for b in p:
                if seen & req[b] != req[b] or seen & ban[b]:
                    break
                seen |= 1 << b
            else:
                yield p
    def rec(left, chosen, paths):
        if left:
            low = left & -left
            for row, s in enumerate(owners):
                if s & low and s & left == s:
                    for path in orders(row):
                        yield from rec(left ^ s, chosen+[row], paths+[path if i in bits(s) else () for i in range(n)])
            return
        cat = {i: paths[k*n+i] for k, row in enumerate(chosen) for i in bits(owners[row])}
        score = sum(cost[r] for r in chosen)
        footprint = set()
        for j, dest in cat.items():
            score += cold[j]*sum(size[b] for b in dest)
            footprint.update(dest[:k+1] for k in range(len(dest)))
            for i, origin in cat.items():
                k = 0
                while k < min(len(dest), len(origin)) and dest[k] == origin[k]:
                    k += 1
                score += arcs[i, j]*sum(size[b] for b in dest[k:])
        yield score + rent * sum(size[p[-1]] for p in footprint)
    return min(rec((1 << n)-1, [], []))


class TestDP(unittest.TestCase):
    def test_random_exhaustive(self):
        rng = np.random.default_rng(7628)
        for t in range(32):
            n = 3 + t % 2
            cold = rng.integers(0, 7, n)
            arcs = rng.integers(0, 13, (n,n))
            size = [3, 5, 9]
            rent = float(t % 5) / 3
            owners = [s for s in range(1,1<<n) if s.bit_count() <= 2 for _ in range(2)]
            common = rng.integers(0,8,len(owners)).tolist()
            cost = rng.normal(55,112,len(owners))
            req, ban = ([0,1,0], [0,0,2]) if t % 3 == 0 else (None,None)
            if req:
                common = [m | 1 for m in common]
            ref = brute_force(owners, common, cost, cold, arcs, size, rent, req, ban)
            r = solve(owners, common, cost, entering(cold, arcs)+rent, size,
                      required_before=req,forbidden_before=ban)
            self.assertAlmostEqual(r.value, ref, places=8)

    def test_incoming_orientation(self):
        np.testing.assert_array_equal(entering([2,5], [[19,3],[7,2]]), [0,9,8,7])

    def test_reuse_changes_menu(self):
        # Tool 0 alone pays for block 0. Duplicating this read on leaf 1
        # costs a small width fee but saves large 1->0 reload costs.
        rows = ([1,2,2], [1,0,1], [0,0,3])
        for count, answer in [(0,1),(10,2)]:
            r = solve(*rows, entering([1,0], [[0,count],[count,0]]), [40])
            self.assertEqual({x:k for x,_,k in r.paths()}[2],answer)

    def test_width_and_empty_cases(self):
        r = solve([1,2,3,3], [0]*4, [5,5,22,-7], [0,1,1,1], [])
        self.assertEqual(r.value,-7)
        with self.assertRaisesRegex(ValueError,'No feasible'):
            solve([1],[0],[1],[1]*4,[])
        with self.assertRaises(ValueError):
            solve([3],[1],[1],[1]*4,[1], required_before=[1])
        with self.assertRaises(MemoryError):
            solve([1],[0],[0],[0,1],[1],max_bytes=1)
        with self.assertRaises(ValueError):
            solve([1],[3],[0],[0,1],[1])
        with self.assertRaises(ValueError):
            solve([1],[1],[np.nan],[0,1],[1])

    def test_masks(self):
        self.assertEqual(list(bits(mask([1,2,60]))), [1,2,60])


if __name__ == '__main__':
    unittest.main()
