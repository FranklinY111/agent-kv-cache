import unittest
import json
from pathlib import Path

from joint_check import verify_tree
from joint_tree import Tree,HOME,DOMAINS,NAV,tokens,LCP,read
from joint_bench import requests,scope_for,prepared,LIMIT,Tree
from joint_workload import Router
from joint_route import JointRouter
from joint_slots import Pool


class JointTreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.router=JointRouter()
        cls.tree=cls.router.tree

    def test_manifest(self):
        self.assertEqual(len(verify_tree(self.tree)),33)
        self.assertEqual(len(self.tree.schemas),113)
        self.assertIn("retail.get_user_details",self.tree.schemas)
        self.assertIn("airline.get_user_details",self.tree.schemas)
        leaves={}
        def walk(node,prior):
            path=prior+tuple(node["nodes"])
            if "leaf" in node:
                leaves[node["leaf"]]=path
            for child in node.get("children",[]):
                walk(child,path)
        walk(self.tree.tree,())
        self.assertEqual(leaves,self.tree.paths)

    def test_policy_closure(self):
        for name in DOMAINS[:3]:
            core=set(self.tree.units[name][0])
            for i,label in enumerate(self.tree.topics[name]):
                path=self.tree.paths[f"{name}#{i}"]
                self.assertTrue(core.issubset(path))
                self.assertTrue(set(self.tree.units[name][i+1]).issubset(path))
                streamed=self.router.compiled(path)[0]
                self.assertEqual(streamed.count("<tech_support_policy>"),streamed.count("</tech_support_policy>"))
        self.assertIn("car.get_reading_lights_status",self.router.audit["undeclared_mentions"]["reading-lights-control"])
        self.assertNotIn("t:car.get_reading_lights_status",self.tree.paths["reading-lights-control"])

    def test_nav_same_text(self):
        for doc in NAV:
            self.assertEqual(set(self.tree.scopes[doc]),set(self.tree.paths[doc]))
        def common(arm):
            a,b=[self.tree.compile_ids(self.tree.path(tuple(self.tree.docs),[d],arm)) for d in NAV[:2]]
            return LCP(a,b)
        self.assertGreater(common("joint"),common("plain"))

    def test_no_reference_labels(self):
        row=requests()[0]
        scope=scope_for(self.tree,"small")
        masked=dict(row,docs=["telecom"],domain="other",tool="never",args=None,id="irrelevant")
        for arm in ("tools","joint","clause"):
            q=lambda r:prepared(self.tree,scope,arm,r,self.router.router)[1]
            self.assertEqual(q(row),q(masked))

    def test_oversized_and_unknown(self):
        out=self.router.route("Can I cancel my order?",capacity=100)
        self.assertFalse(out["within_budget"])
        self.assertIsNone(out["prompt"])
        out=self.router.route("Test",extra_sources=["fictional"])
        self.assertEqual(len(out["sources"]),33)
        self.assertFalse(out["within_budget"])
        self.assertFalse(out["execution_authorized"])

    def test_slot_eviction(self):
        p=Pool(2000,4)
        for i in range(4):
            slot,hit,evict,_=p.choose([i]*300,i)
            self.assertEqual((slot,hit,evict),(i,0,[]))
        slot,hit,evict,capacity=p.choose([0]*300+[1]*900,4)
        self.assertEqual(slot,0)
        self.assertEqual(hit,300)
        self.assertEqual(evict,[1,2])
        self.assertLessEqual(capacity,2000)
        with self.assertRaises(ValueError):
            Pool(500).choose([7]*500,0)

    def test_matched_controls(self):
        scope=scope_for(self.tree,"small")
        full=self.tree.compile_ids(self.tree.path(scope,[],"full"))
        self.assertGreaterEqual(len(full),30000)
        for row in requests():
            self.assertLess(len(full)+len(tokens(row["text"]))+LIMIT+64,32768)
            pred=self.router.router.route(row["text"])
            p=self.tree.path(scope,pred,"tools")
            q=self.tree.path(scope,pred,"joint")
            self.assertEqual({k for k in p if k.startswith("t:")},{k for k in q if k.startswith("t:")})
            self.assertTrue(set(q)<=set(p))


if __name__=="__main__":
    unittest.main()
