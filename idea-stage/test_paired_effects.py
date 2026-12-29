"""Fabricated rows to verify arithmetic and fail-closed behavior. No benchmark results."""
import unittest
from paired_effects import ARMS, KINDS, SCHEMA, compute

def demo(prefix='a',rep='1',cluster='one',kinds=KINDS):
    r=dict(SCHEMA,prefix=prefix,replicate=rep,cluster=cluster,passed=0,cost=0,latency_s=0)
    out=[dict(r,arm='D',kind='direct',spec='',observation='')]
    for k in kinds:
        for a in ARMS:
            fork=a.startswith('F')
            late=a.endswith('1')
            out.append(dict(r,arm=a,kind=k,passed=int(late or (fork and k=='evidence')),
                            cost=2*fork+3*late,latency_s=4*late+fork,
                            observation='z' if late else '',spec=k+a[-1]))
    return out

class TestEffects(unittest.TestCase):
    def test_common_gain_cancels(self):
        f=compute(demo(),.10,.05,100)['effects']
        self.assertEqual(f['passed/proposal/gamma']['estimate'],0)
        self.assertEqual(f['passed/proposal/F1-D']['estimate'],1)
        self.assertEqual(f['utility/proposal/g0']['estimate'],-.25)
        self.assertEqual(f['utility/proposal/g1']['estimate'],-.25)
        self.assertEqual(f['utility/proposal/F1-D']['estimate'],.25)
        self.assertEqual(f['utility/evidence_minus_proposal/gamma']['estimate'],-1)
        self.assertIsNone(f['utility/evidence/gamma']['cluster_bootstrap_95'])
    def test_equal_prefix_not_equal_repeat(self):
        cases=demo()+demo(rep='2')
        b=demo('b','1','two',('proposal',))
        for r in b:
            r['passed']=0
        a=compute(cases+b,draws=100)['effects']
        self.assertEqual(a['passed/proposal/F1-D']['estimate'],.5)
        self.assertEqual(a['passed/evidence/g1']['prefixes'],1)
        self.assertEqual(a['passed/proposal/F1-D']['clusters'],2)
    def test_432_design(self):
        rows=[row for i in range(24) for s in range(3) for row in
              demo(str(i),str(s),str(i//2),KINDS if i<6 else ('proposal',))]
        self.assertEqual(len(rows),432)
        result=compute(rows,draws=100)
        self.assertEqual(result['paired_sets'],72)
        self.assertEqual(result['effects']['passed/proposal/gamma']['prefixes'],24)
        self.assertEqual(result['effects']['passed/evidence/gamma']['prefixes'],6)
    def test_bad_panel(self):
        for change in (dict(spec='mismatch'),dict(observation='mismatch'),dict(cost=-1),
                       dict(latency_s=float('nan')),dict(passed=2),dict(budget='other'),
                       dict(model='other'),dict(start='other'),dict(cluster='other')):
            rows=demo()
            rows[-1].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                compute(rows,draws=100)
    def test_missing_or_duplicate(self):
        for rows in ([],demo()[1:],demo()[:-1],demo()+demo(),demo()+demo(rep='2',kinds=('proposal',))):
            with self.assertRaises(ValueError):
                compute(rows,draws=100)

if __name__=='__main__':
    unittest.main()
