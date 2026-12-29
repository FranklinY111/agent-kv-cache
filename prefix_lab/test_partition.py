import unittest
import numpy as np
from partition import Catalog, Columns, dispatch


def tiny():
    return Catalog(dict(a="alpha", b="beta", c="x", d="z"),
                   dict(a=["x"], b=["x"], c=["z"], d=["z", "x"]),
                   dict(x="abc", z="f", idle="orphan"), len)


class CatalogTest(unittest.TestCase):
    def test_scope(self):
        c = tiny()
        plan = c.compile([3, 12], 1000)
        self.assertEqual(plan["slots"][0]["tools"], ["x"])
        self.assertEqual(plan["unbound"], ["idle"])
        self.assertEqual(dispatch(plan, ["a", "c", "a", "b"]), {0: ["a", "b"], 1: ["c"]})
        self.assertEqual(dispatch(plan, []), {})
        with self.assertRaises(KeyError):
            dispatch(plan, ["unknown"])
        for invalid in ([3, 13], [3], [0, 15], [31]):
            with self.assertRaises(ValueError):
                c.compile(invalid, 1000)

    def test_columns(self):
        c = tiny()
        b = c.size(7)
        cols = Columns(c, b)
        valid = [m for m in range(1, 16) if c.size(m) <= b]
        self.assertEqual(cols.m.tolist(), valid)
        self.assertEqual(cols.size.tolist(), [c.size(m) for m in valid])
        np.testing.assert_allclose(cols.hits([0, 3, 3]), [2/3 if m & 3 else 0 for m in valid])
        with self.assertRaises(ValueError):
            Columns(c, 1)
        with self.assertRaises(ValueError):
            Columns(c, b, limit=1)

    def test_actual_boundaries(self):
        from partition_tau import INPUT, catalog, inventory, actions, prior
        for domain, expected in (("retail", 16), ("airline", 14)):
            schemas, policy = inventory(INPUT / domain)
            c = catalog(schemas, policy)
            self.assertEqual(len(c.resources), expected)
            for blocks in ([c.all], list(c.ids.values())):
                c.compile(blocks, 4096)
            for e in prior(schemas, policy):
                self.assertTrue(set(e["tools"]) <= schemas.keys())
        self.assertEqual(len(actions(INPUT / "retail" / "tasks_train.py")), 500)


class OptimalityTest(unittest.TestCase):
    def test_solver_against_all_partitions(self):
        from partition import solve
        c = tiny()
        cols = Columns(c, 1000)
        rng = np.random.default_rng(42)

        def partitions(mask):
            if not mask:
                yield []
            for i in range(1, mask + 1):
                if i & (mask & -mask) and not i & ~mask:
                    for rest in partitions(mask ^ i):
                        yield [i] + rest
        for k in (1, 2, 3, 4):
            for _ in range(10):
                costs = rng.uniform(0, 20, len(cols.m))
                opt = min(sum(costs[i-1] for i in group)
                          for group in partitions(15) if len(group) <= k)
                chosen, report = solve(cols, costs, k, price_slots=bool(_ % 2))
                self.assertAlmostEqual(report["cost"], opt)
                self.assertLessEqual(report["lp_lower"], opt + 1e-6)
                self.assertLessEqual(report["lower"], opt + 1e-6)
                self.assertAlmostEqual(sum(costs[i-1] for i in chosen), opt)
        infeasible = Columns(c, c.size(7))
        self.assertIsNone(solve(infeasible, infeasible.size, 1)[0])
        prices = [[0, 0, 1, 10, 10][m.bit_count()] for m in range(1, 16)]
        self.assertIsNone(solve(cols, prices, 2, cutoff=1.5)[0])

    def test_replica_and_empty(self):
        from partition import optimize
        def factory(core):
            names = ["a", "b", "hub"]
            return Catalog(dict.fromkeys(names, ""), {t: [t, core] if core else [t] for t in names},
                           dict(a="X"*30, b="Y"*30, hub="z"), len)
        cat = factory(None)
        budget = cat.size(5)
        plan, proof = optimize(factory, [(1, [5, 6, 0])], budget)
        self.assertEqual(plan["core"], "hub")
        self.assertAlmostEqual(plan["objective"], (2/3+.5)*budget)
        self.assertLess(proof["gap"], 1e-5)
        with self.assertRaises(ValueError):
            optimize(factory, [(1, [5])], 1)


class TransferTest(unittest.TestCase):
    def test_causal_and_batch(self):
        from partition_eval import route, evaluate
        plan = {"slots": [dict(tokens=5, tools=["a", "h"]), dict(tokens=7, tools=["b", "h"])],
                "core": "h", "skill_to_slot": {"a": 0, "h": 0, "b": 1}}
        self.assertEqual(route(plan, ["h", "b", "h"]), [1, 1, 1])
        self.assertEqual(dispatch(plan, ["h", "b", "h"]), {1: ["h", "b"]})
        self.assertEqual(dispatch(plan, ["h"]), {0: ["h"]})
        self.assertEqual(route(plan, ["h", "b", "h"], True), [0, 1, 1])
        report, _ = evaluate(plan, [[], ["h", "b", "h"]], 7, 10, 1)
        self.assertEqual(report["cold"], 3.5)
        self.assertEqual(report["causal_cold"], 6)
        self.assertEqual(report["duplicate_schema"], 1)

    def test_compiled_layouts(self):
        from partition_tau import OUT, INPUT, catalog, inventory, actions
        from partition_run import read, BUDGETS, MAIN
        if not (OUT / "report.json").exists():
            self.skipTest("Run partition_run.py for the exported-artifact test")
        for name, count in (("retail", 115), ("airline", 50)):
            here = OUT / name
            schemas, policy = inventory(INPUT / name)
            self.assertEqual(len(read(here / "events.json")), count)
            self.assertEqual(actions(INPUT / name / "tasks_test.py"), read(here / "events.json"))
            for b in BUDGETS:
                path = here if b == MAIN else here / str(b)
                proofs = read(path / "certificates.json")
                for method, plan in read(path / "plans.json").items():
                    c = catalog(schemas, policy, plan["core"])
                    blocks = [c.mask(x["skills"]) for x in plan["slots"]]
                    self.assertEqual(c.compile(blocks, plan["budget"])["slots"], plan["slots"])
                    if method != "mono":
                        self.assertLessEqual(max(s["tokens"] for s in plan["slots"]), b)
                    if name == "airline":
                        self.assertNotIn("history", plan.get("sources", []))
                    if method in proofs:
                        self.assertLess(proofs[method]["gap"], 1e-4)
                        self.assertAlmostEqual(proofs[method]["upper"], plan["objective"])


class SerialTest(unittest.TestCase):
    def test_non_benchmark(self):
        from partition_compile import compile_tools
        tools = [dict(type="function", function=dict(name=n, parameters=dict(
                     type="object", properties={"room_id": dict(type="string")})))
                 for n in ("get_room", "list_rooms", "book_room")]
        example = {"policy": "Ask before booking.", "tools": tools}
        inferred = compile_tools(example)
        self.assertEqual(len(inferred["plan"]["skill_to_slot"]), 3)
        bare = [{"type": "function", "function": {"name": "get_time"}},
                {"type": "function", "function": {"name": "list_dates", "parameters": {"type": "object"}}}]
        self.assertEqual(len(compile_tools(dict(example, tools=bare))["plan"]["skill_to_slot"]), 2)
        example["sequences"] = [["get_room", "get_room", "book_room"], []]
        explicit = compile_tools(example, max_groups=1)
        self.assertEqual(len(explicit["plan"]["slots"]), 1)
        self.assertEqual(explicit["source"], "development")
        with self.assertRaises(ValueError):
            compile_tools(dict(example, sequences=[["unknown"]]))
        with self.assertRaises(ValueError):
            compile_tools(example, budget=2)

    def test_entries_and_exact_price(self):
        from partition_serial import entries
        c = tiny()
        cols = Columns(c, 1000)
        seq = [list("abaacca"), [], list("dcbad")]
        expected = []
        for mask in cols.m.tolist():
            entries_count = 0
            for row in seq:
                inside = False
                for a in row:
                    hit = bool(c.ids[a] & mask)
                    entries_count += int(hit and not inside)
                    inside = hit
            expected.append(entries_count/len(seq))
        np.testing.assert_allclose(entries(cols, seq), expected)

    def test_hardware_traces(self):
        import json
        from partition_run import read, OUT, DOMAINS
        from partition_serial import measure
        from collections import Counter
        path = OUT / "serial_probe" / "requests.jsonl"
        if not path.is_file():
            self.skipTest("Optional serial hardware replay missing")
        observed = Counter()
        total = 0
        for line in path.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            self.assertEqual(r["cache_n"], r["expected_cache"])
            self.assertEqual(r["prompt_n"] + r["cache_n"], r["input_n"])
            observed[r["domain"], r["method"], r["task"]] += r["static"] - r["cache_n"]
            total += 1
        self.assertEqual(total, 1480)
        for domain in DOMAINS:
            plans = read(OUT / domain / "serial/2560/plans.json")
            events = read(OUT / domain / "events.json")
            for method in ("serial", "balanced_k"):
                _, rows = measure(plans[method], events)
                self.assertEqual(rows[:, 0].tolist(), [observed[domain, method, i]
                                                      for i in range(len(events))])



