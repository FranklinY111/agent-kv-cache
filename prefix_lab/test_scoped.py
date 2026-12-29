import unittest
import itertools
import numpy as np

from scoped_plan import Compiler, Prices, distances, statistics
from scoped_compile import compile_tools
from scoped_eval import replay, OUT
from scoped_infer import Dispatch
from orchestrate_data import read, prefix, ROOT, DOMAINS
from scoped_nav import optimize_order, mass, schedule_demo
from scoped_flow import self_test


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.request=read(OUT/"example.json")
        schema={t["function"]["name"]:t for t in self.request["tools"]}
        self.c=Compiler(schema,self.request["policy"],self.request["read_tools"])

    def test_optimizer_vs_exhaustive_replay(self):
        c=self.c
        y=np.array([0,1,2,3,1,3,2])
        pred=np.array([0,1,1,3,1,2,2])
        ep=np.array([0,0,0,1,1,1,1])
        dep,par=[(0,1),(1,2)],[(3,1)]
        s=statistics(4,y,pred,ep,dep,par)
        prices=Prices()
        costs=c.costs(s,prices)
        def partitions(remaining):
            if not remaining:
                yield []
            else:
                bit=remaining & -remaining
                for i,row in enumerate(c.rows):
                    m=int(row[0])
                    if m&bit and (m&remaining)==m:
                        for tail in partitions(remaining^m):
                            yield [i]+tail
        values=[]
        for ids in partitions(15):
            plan=c.emit(c.rows[ids])
            score=replay(c,plan,y,pred,ep,dep,par)[0]["objective"]
            values.append(score)
            self.assertAlmostEqual(score,costs[ids].sum()+s.cold*(c.trunk-prices.switch))
        best=c.optimize(s)
        self.assertGreater(len(values),20)
        self.assertAlmostEqual(min(values),best["proof"]["full_cost"])
        self.assertAlmostEqual(min(values),best["proof"]["bound"],places=5)

    def test_read_sharing_and_lcp(self):
        out=compile_tools(self.request)
        groups=out["groups"]
        self.assertEqual(len(out["owner"]),4)
        self.assertFalse(out["execution_authorized"])
        self.assertNotEqual(out["owner"]["add_stop"],out["owner"]["replace_stop"])
        i,j=[out["owner"][k] for k in ("add_stop","replace_stop")]
        self.assertEqual(groups[i]["common"],["get_plan"])
        self.assertEqual(groups[j]["common"],["get_plan"])
        variants=[distances([s[k] for s in groups]) for k in ("flat","prefix")]
        self.assertGreater(variants[0][i,j],variants[1][i,j])
        np.testing.assert_array_equal(variants[0][-1],variants[1][-1])
        closed=compile_tools(dict(self.request,read_tools=[]))
        self.assertTrue(all(not g["common"] for g in closed["groups"]))

    def test_bad_requests(self):
        for override in (dict(budget=8),dict(read_tools=["unknown"]),dict(prices={"miss":-2}),
                         dict(traces=[dict(tools=["get_plan"],dependency=[[0,1]])]),
                         dict(tools=2*self.request["tools"])):
            with self.assertRaises(ValueError):
                compile_tools(dict(self.request,**override))

    def test_prefix_order_global_objective(self):
        scopes=dict(a=["s","p","q"],b=["p","q"],c=["s","q"])
        lengths=dict(p=11,q=3,s=5)
        edges={("a","b"):3,("a","c"):4,("b","c"):2}
        order,parts=optimize_order(scopes,lengths,edges)
        def score(o):
            return sum(w*mass(o[a],o[b],lengths) for (a,b),w in edges.items())
        optimal=max(score(dict(zip(scopes,trial))) for trial in itertools.product(
            *[itertools.permutations(v) for v in scopes.values()]))
        self.assertEqual(optimal,score(order))
        self.assertEqual(optimal,parts[0]["optimal_weighted_shared_block_tokens"])

    def test_static_flow_and_schedule(self):
        self_test()
        waves=schedule_demo()["waves"]
        self.assertEqual(set(waves[0]),{"nav_status","climate_status"})
        self.assertEqual(set(waves[-2]),{"leg_in","leg_out"})
        self.assertEqual(waves[-1],["replace_proposal"])


@unittest.skipUnless((OUT/"summary.json").exists(),"requires fold run")
class StoredTest(unittest.TestCase):
    def test_paths_and_isolation(self):
        for d in DOMAINS:
            home=OUT/d
            route=read(home/"routes.json")
            report=read(home/"report.json")
            with np.load(home/"steps.npz") as info:
                users=info["user"]
                calls=info["y"]>=0
                labels=info["y"]
                np.testing.assert_array_equal(info["fold"],route["fold"])
            visited=np.zeros(len(labels),int)
            for f in range(5):
                plan=read(home/f"plan{f}.json")
                self.assertLess(abs(plan["train"]["objective"]-plan["proof"]["bound"]),1e-4)
                with np.load(home/f"fold{f}.npz") as weights:
                    test=weights["test"]
                    visited[test]+=1
                    self.assertFalse(set(users[test])&set(users[weights["idx"]]))
                    guessed=weights["q"].argmax(1)
                own=np.array([plan["owner"][k] for k in route["names"]])
                np.testing.assert_array_equal(own[guessed],np.array(route["routed"])[test])
                np.testing.assert_array_equal(own[labels[test]],np.array(route["oracle"])[test])
                for j,g in enumerate(plan["groups"]):
                    self.assertTrue(set(g["common"])<=set(report["read_tools"]))
                    self.assertEqual(set(g["tools"]),set(g["owned"])|set(g["common"]))
                    self.assertEqual(g["tools"],route["folds"][f]["groups"][j])
            np.testing.assert_array_equal(visited,calls)

    def test_single_step(self):
        r=Dispatch("retail",0)
        state=prefix(read(ROOT/"orchestration"/"example.json"))
        y=r.recommend(state)
        self.assertIn(y["next_tool_candidate"],y["visible"])
        self.assertEqual(r.recommend(state,y["leaf"])["static_change"],0)
        with self.assertRaises(ValueError):
            r.recommend(state,1000)
