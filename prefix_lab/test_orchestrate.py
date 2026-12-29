import unittest

from orchestrate_data import State, prefix, decisions, allocation, matrix, REPLY


class CausalityTest(unittest.TestCase):
    def test_no_current_or_future_message(self):
        base = [dict(role="user", content="A question about my flight")]
        def example(name):
            return base + [dict(role="assistant", content="<invoke "+name+">",
                                tool_calls=[{"function": {"name":name}}]),
                           dict(role="tool", name=name, content="{}"),
                           dict(role="assistant", content="The result is "+name)]
        steps = list(decisions(example("first")))
        other = list(decisions(example("second")))
        self.assertEqual(steps[0][:2], other[0][:2])
        self.assertEqual(steps[0][0], prefix(base).features())
        self.assertEqual(steps[1][0], prefix(example("first")[:3]).features())
        self.assertNotEqual(steps[1][0], other[1][0])
        self.assertEqual(steps[1][2:], (REPLY, "first"))
        self.assertEqual(matrix([steps[0][0]]).shape, (1, 8192))

    def test_users_stay_together(self):
        x = [(0, "bob"), (1, "bob"), (2, "tom"), (3,"tia"), (4,"a"), (5,"s")]
        folds = allocation(x*4)
        self.assertEqual(folds[0], folds[1])
        self.assertEqual(set(folds.values()), set(range(5)))
        self.assertEqual(folds, allocation(x[::-1]))
        with self.assertRaises(ValueError):
            allocation(x+[(0,"mistake")])


import numpy as np
from orchestrate_model import regret, predict_path, score_path, summary


class RoutingTest(unittest.TestCase):
    names = ["a", "b", "c"]
    plan = dict(skill_to_slot={"a":0, "b":0, "c":1}, trunk=10,
                slots=[dict(tokens=25), dict(tokens=40)])

    def test_train_penalty(self):
        r = regret(self.plan, self.names, np.array([-1, 1, 2]), np.array([1, 0, 0]))
        np.testing.assert_allclose(r[:, 0:2], 0)
        np.testing.assert_allclose(r[:, 2], [1+30/512, 1+45/512, 1])

    def test_inference_and_repair(self):
        p = np.array([[.3,.3,.4], [.2,.1,.7], [.2,.2,.6], [.2,.2,.6]])
        eps = [0,0,0,1]
        pred = predict_path(self.plan, self.names, eps, [1,0,1,1], p, beta=4)
        self.assertEqual(pred.tolist(), [0,-1,0,1])
        s = summary(score_path(self.plan,self.names,eps,pred,np.array([0,-1,2,0]),p).sum(axis=0))
        self.assertEqual(s["route_tokens"], 25+40)
        self.assertEqual(s["repair_tokens"], 25+30+40+15)
        self.assertEqual(s["oracle_tokens"], 25+30+25)
        self.assertEqual(s["slot_ok"], 1)
        self.assertEqual(s["calls"], 3)


from orchestrate_data import OUT, DOMAINS, read
from orchestrate_layout import statistics
from orchestrate_model import layout, group_probs
from orchestrate_topology import design, masses
from orchestrate_transfer import catalog
from orchestrate_infer import Router, threshold
from orchestrate import select


class PartitionTest(unittest.TestCase):
    def test_cost_matches_stepwise_entries_and_soft_errors(self):
        y = np.array([0, 1, 2, 0, 0, 2])
        prev = np.array([-1, 0, 1, 2, -1, 0])
        p = np.array([[.1,.3,.6], [.4,.4,.2], [.2,.15,.65],
                      [.3,.2,.5], [.8,.1,.1], [.1,.8,.1]])
        f,t,c = statistics(3,y,prev,p)
        g,s = layout(RoutingTest.plan, RoutingTest.names)
        entries = 0
        error = 0
        for j in range(2):
            inside = g == j
            enters = f[inside].sum()-t[inside][:,inside].sum()
            entries += (s[j]+512)*enters
            error += c[inside][:,~inside].sum()
        target = g[y]
        exact = np.mean((s[target]+512)*((prev < 0) | (target != g[prev])))
        probs = group_probs(p,g,2)
        self.assertAlmostEqual(entries,exact)
        self.assertAlmostEqual(error,1-probs[np.arange(len(y)),target].mean())
        self.assertLessEqual((probs.argmax(1)!=target).mean(), 2*error)
        with self.assertRaises(ValueError):
            statistics(3,y,prev,p*2)

    def test_source_graph_orientation_and_equivariance(self):
        f, m = masses(["a","b","c"],[["b","a","c"],["b","b"],[]])
        np.testing.assert_allclose(f,[0,.4,0])
        np.testing.assert_allclose(m,[[0,0,.2],[.2,.2,0],[0,0,0]])
        tools,_ = catalog("airline")
        n = len(tools)
        old, pairs = design(tools)
        new, flipped = design(tools[::-1])
        np.testing.assert_allclose(old[::-1],new)
        np.testing.assert_allclose(pairs.reshape(n,n,-1)[::-1,::-1],flipped.reshape(n,n,-1))


@unittest.skipUnless((OUT/"summary.json").exists(), "requires saved folds")
class SavedTest(unittest.TestCase):
    def test_certificates_and_selection(self):
        for d in DOMAINS:
            path = OUT/d
            report = read(path/"report.json")
            for i in range(5):
                model = read(path/f"fold_{i}"/"model.json")
                self.assertEqual(set(model["train_folds"]+[i,model["validation_fold"]]),set(range(5)))
                candidates = {(a["method"],a["beta"]):a for a in model["candidates"]}
                self.assertEqual(len(candidates),30)
                self.assertEqual(select(candidates),(model["winner"],model["beta"]))
                for proof in model["proofs"].values():
                    self.assertAlmostEqual(proof["objective"],proof["lower_unshifted"],places=4)
                slots = model["layout"]["slots"]
                self.assertEqual(len(slots),6)
                self.assertEqual(sorted(t for r in slots for t in r["tools"]),report["names"])
                self.assertTrue(all(len(r["tools"])<=4 and r["tokens"]<=2560 for r in slots))

    def test_review_and_trigger(self):
        self.assertGreater(threshold(np.ones(49),np.ones(49)),1)
        self.assertEqual(threshold(np.ones(50),np.ones(50)),.5)
        router = Router("retail",0)
        example = prefix(read(OUT/"example.json"))
        x = router.decide(example,trigger=True)
        self.assertIn("find_user_id_by_email",x["tools"])
        self.assertEqual(router.decide(example,x["slot"],True)["static_prefill"],0)
        with self.assertRaises(ValueError):
            router.decide(example,-2)

    @unittest.skipUnless((OUT/"support.json").exists(), "requires adaptation run")
    def test_support_held_out(self):
        for domain in DOMAINS:
            report = read(OUT/domain/"report.json")
            saved = read(OUT/domain/"support_plans.json")
            self.assertEqual(len(saved),30)
            for row in saved:
                f = row["fold"]
                tasks = report["tasks_by_fold"]
                self.assertTrue(set(row["support_tasks"]).isdisjoint(tasks[f]+tasks[(f+1)%5]))
                self.assertEqual(len(set(row["support_tasks"])),row["episodes"])
                for item in row["plans"].values():
                    self.assertEqual(set(item["mapping"]),set(report["names"]))
                    self.assertEqual(len(set(item["mapping"].values())),6)
                    proof = item["proof"]
                    self.assertAlmostEqual(proof["objective"],proof["lower_unshifted"],places=4)


