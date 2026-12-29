"""Offline contracts for cross-domain request routing and evaluation."""
import unittest
from collections import Counter
from unittest.mock import patch

from joint_workload import (HOME, OUT, Router, build, documents, read, telecom_cases,
                            question, evaluate)


class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(HOME / "cases.json")
        cls.router = Router()
        cls.policy = documents()

    def test_sampling_and_alignment(self):
        self.assertEqual(build(),self.rows)
        self.assertEqual(Counter(r["domain"] for r in self.rows),
                         {"airline":50,"retail":64,"car":1613,"telecom":4})
        self.assertEqual(len({r["id"] for r in self.rows}),len(self.rows))
        self.assertEqual(len(self.policy),33)
        self.assertEqual(set.union(*(set(r["docs"]) for r in self.rows)),set(self.policy))
        self.assertTrue(all(row["tool"] in self.policy["telecom"][1] and
                            "Handwritten" in row["source"] for row in telecom_cases()))

    def test_partition_and_empty(self):
        self.assertFalse(self.router.training & {r["id"] for r in self.rows})
        self.assertEqual(len(self.router.training),677)
        self.assertEqual(self.router.route(""),[])
        self.assertEqual(self.router.route("01234"),[])
        self.assertEqual(question("User: hello\nAssistant: thanks\nUser: next"),"next")
        with self.assertRaises(TypeError):
            self.router.route(self.rows[0])

    def test_reference_labels_are_inert(self):
        row=self.rows[0]
        a=dict(row,docs=["airline"],tool="unknown",args={"key":"value"})
        _,res=evaluate([row,a],self.router,[])
        self.assertEqual(res[0]["pred"],res[1]["pred"])
        self.assertFalse(res[1]["tool"])

    def test_custom_catalog_and_zero_train(self):
        with patch("joint_workload.car_cases",side_effect=AssertionError("read examples")):
            small=Router(use_dev=False,catalog={"a":("train train station",{}),"b":("camera lens",{})})
        self.assertEqual(small.route("User: camera"),["b"])
        self.assertEqual(small.route("User: station"),["a"])
        self.assertEqual(small.route("User: 未登录"),[])

    def test_archive_and_fallback(self):
        report=read(HOME/"report.json")
        for label,by_group in report["models"].items():
            out=read(HOME/(label+".json"))
            self.assertEqual([row["id"] for row in out],[row["id"] for row in self.rows])
            for pred,row in zip(out,self.rows,strict=True):
                self.assertEqual(pred["covered"],set(row["docs"])<=set(pred["pred"]))
                self.assertEqual(pred["fallback"],not pred["pred"])
            diag=report["car_audit"][label]
            self.assertEqual(diag["all_docs"],by_group["car"]["hits"])
            self.assertLessEqual(diag["all_docs"],diag["all_tools"])
            self.assertLessEqual(diag["all_tools"],diag["first_tool"])
            self.assertEqual(diag["tasks"],len(read(OUT/"split.json")["pool"]))


if __name__=="__main__":
    unittest.main()
