"""Archive and split checks for the paired specialist selection experiment."""
import unittest
import numpy as np
import joint_delegate as delegation
from joint_view import data, METHODS
from orchestrate_data import read
from scoped_probe import history


class TestDelegation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=data()

    def test_subagent_direct_not_tool_name(self):
        for d,groups in self.d["groups"].items():
            self.assertEqual(list(groups),list(delegation.KEYS))
            catalog=sum(groups.values(),[])
            self.assertEqual(len(catalog),len(set(catalog)))
            self.assertEqual(len(catalog),{"retail":16,"airline":14}[d])
        question=history([{"role":"user","content":"Can you help?"}])
        upper=delegation.tail(question)
        self.assertIn("Can you help?",upper)
        self.assertIn(delegation.RULE,upper)
        self.assertNotIn("Which available function",upper)

    def test_same_executor_for_identical_agent(self):
        for row in self.d["rows"]:
            by_agent={}
            for k in METHODS:
                agent,name,_=row["choices"][k]
                self.assertEqual(by_agent.setdefault(agent,name),name)
                self.assertIn(name,self.d["groups"][row["domain"]][agent])

    def test_paired_frequency_subsets(self):
        rows=self.d["rows"]
        self.assertEqual(len(rows),114)
        for frequent,expected in ((True,(68,64,64)),(False,(46,24,10))):
            q=[r for r in rows if (r["agent"]==r["common"])==frequent]
            counts=[sum(r["agent"]==r["choices"][k][0] for r in q) for k in ("hidden","tfidf")]
            self.assertEqual((len(q),*counts),expected)

    def test_held_out_labels_not_used_for_prediction(self):
        rng=np.random.default_rng(123)
        folds=np.r_[np.arange(5),np.repeat(np.arange(5),120)]
        n=len(folds)
        classes=np.array(list("ABCDEF"))[np.arange(n)%6]
        x=rng.normal(size=(n,12))
        examples=["anonymous prefix "+str(i%13) for i in range(n)]
        def select():
            out=delegation.prediction(x,examples,folds,np.arange(n),classes,5)
            return [[q[k]["agent"] for k in ("tfidf","hidden")] for q in out]
        original=select()
        classes[:5]="F"
        self.assertEqual(select(),original)

    def test_saved_metrics(self):
        self.assertEqual(delegation.verify(),read(delegation.HOME/"report.json")["results"])


if __name__=="__main__":
    unittest.main()
