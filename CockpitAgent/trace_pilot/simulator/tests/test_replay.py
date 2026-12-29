import unittest

from trace_pilot.simulator.city import City
from trace_pilot.simulator.prefix import compare
from trace_pilot.simulator.scenarios import SCENARIOS, ScenarioRun


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.city = City.load()

    def test_all_scenarios_finish_and_replay_stably(self):
        for spec in SCENARIOS.values():
            with self.subTest(scenario=spec.id):
                first = ScenarioRun(self.city, spec).run_all()
                second = ScenarioRun(self.city, spec).run_all()
                self.assertTrue(first.complete, first.steps)
                self.assertEqual(first.steps, second.steps)
                self.assertEqual(first.world.snapshot(), second.world.snapshot())
                self.assertEqual(first.requests, second.requests)
                self.assertGreaterEqual(len(first.requests), 6)
        meeting = ScenarioRun(self.city, SCENARIOS["meeting"]).run_all()
        self.assertEqual(meeting.world.snapshot()["navigation"]["waypoint_ids"],
                         ["sim-origin", "sim-charge-west", "sim-conference"])
        self.assertEqual(meeting.world.state["driver_c"], 23)
        contact = ScenarioRun(self.city, SCENARIOS["contact"])
        contact.step()
        self.assertEqual(contact.world.state["outbox"], [])
        contact.step()
        self.assertEqual(contact.world.state["outbox"][0]["email_addresses"], ["chen.work@example.invalid"])
        music = ScenarioRun(self.city, SCENARIOS["media"]).run_all()
        request = next(req for req in music.requests if req["stage"] == 3)
        context = request["messages"][-1]["content"]
        self.assertIn("song14", context)
        self.assertIn("song12", context)

    def test_prefix_accounting_and_session_isolation(self):
        for policy in ("dialog", "shared", "both"):
            with self.subTest(policy=policy):
                run = compare(self.city, "meeting", policy)
                self.assertTrue(run["input_match"])
                self.assertIsNone(run["output_match"])
                self.assertIsNone(run["candidate"]["ttft_median_ms"])
                self.assertGreater(run["candidate"]["cached_n"], 0)
                self.assertEqual(run["baseline"]["cached_n"], 0)
                self.assertEqual(run["baseline"]["input_n"], run["candidate"]["input_n"])
                self.assertEqual(run["candidate"]["requests"], 24)
                for cold, warm in zip(run["baseline_requests"], run["candidate_requests"]):
                    self.assertEqual(cold["prompt_hash"], warm["prompt_hash"])
                    self.assertEqual(warm["cached_n"] + warm["prefill_n"], warm["input_n"])
                    if policy == "shared" or warm["index"] == 0:
                        self.assertLessEqual(warm["cached_n"], warm["public_n"])
                        if policy == "dialog":
                            self.assertEqual(warm["cached_n"], 0)
