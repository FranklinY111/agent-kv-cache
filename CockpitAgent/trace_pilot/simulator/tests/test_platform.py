import json
from concurrent.futures import ThreadPoolExecutor
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request

from trace_pilot.simulator.__main__ import HOST, Server, urlopen
from trace_pilot.simulator.catalog import MEDIA_TOOLS, REGISTERED_TOOLS, TOOL_CATALOG
from trace_pilot.simulator.native import NativeWorld, available
from trace_pilot.simulator.profiles import functions
from trace_pilot.simulator.replay import replay
from trace_pilot.simulator.service import Lab


class PlatformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab()
        cls.city = cls.lab.city
        cls.server = Server((HOST, 0), cls.lab)
        cls.url = f"http://{HOST}:{cls.server.server_port}"
        cls.worker = Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()

    def api(self, path, payload=None):
        data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        req = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=15) as response:
            return json.load(response)

    def test_all_tools_executed(self):
        functions_ = self.api("/api/tools?profile=car_bench")
        self.assertEqual(len(functions_), 57)
        self.assertEqual({f["function"]["name"] for f in functions_}, REGISTERED_TOOLS)
        self.assertEqual(len(functions("zh")), 18)
        names = [f["function"]["name"] for f in self.api("/api/tools")]
        self.assertEqual(set(names), set(TOOL_CATALOG))
        report = self.api("/api/replay", {"dataset": "tools"})
        self.assertEqual((report["total"], report["failed"]), (len(TOOL_CATALOG), 0))
        nav = set()
        for case in report["cases"]:
            receipt = case["turns"][0]["receipts"][-1]
            self.assertTrue(receipt["ok"], receipt)
            self.assertEqual(receipt["tool"], case["id"])
            if case["id"] in REGISTERED_TOOLS and TOOL_CATALOG[case["id"]]["category"] == "navigation":
                nav.add(case["id"])
        self.assertEqual(len(nav), 13)

    def test_chinese_replay(self):
        independent = self.api("/api/replay", {"dataset": "zh500"})
        self.assertEqual((independent["passed"], independent["calls"], independent["result_checks"]), (500,772,772))
        continuous = self.api("/api/replay", {"dataset": "dialogues"})
        self.assertEqual((continuous["passed"], continuous["turns"], continuous["state_checks"]), (368,500,260))
        # Wrong reference results must not influence the data returned by the tool.
        bad = self.api("/api/replay", [{"expected_tool_calls": [{"name": "get_charging_specs_and_status"}],
                                        "fixture": {"state_overrides": {"soc": 42}, "tool_results": [{"soc_pct": 12}]}}])
        self.assertEqual(bad["failed"], 1)
        self.assertEqual(bad["cases"][0]["turns"][0]["receipts"][0]["result"]["soc_pct"], 42)

    def test_media_replay_and_simulated_clock(self):
        meta = self.api("/api/bootstrap")
        self.assertEqual(len(meta["media_library"]["tracks"]), 36)
        report = self.api("/api/replay", {"dataset": "media"})
        self.assertEqual((report["passed"], report["failed"], report["turns"]), (12, 0, 17))
        self.assertEqual(set(report["tools"]), MEDIA_TOOLS.keys())
        self.assertEqual((report["result_checks"], report["state_checks"]), (7, 33))
        session = self.api("/api/session", {"scenario": "media"})
        first = self.api("/api/step", {"session": session["id"]})
        self.assertEqual(first["state"], session["state"])
        result = self.api("/api/run", {"session": session["id"]})
        self.assertTrue(result["complete"])
        self.assertEqual(result["state"]["media_id"], "song12")
        self.assertEqual(result["state"]["media_favorites"], ["song14"])
        self.assertGreater(result["state"]["media_position_s"], 0)
        self.api("/api/tool", {"session": session["id"], "name": "control_media", "arguments": {"action": "pause"}})
        moved = self.api("/api/tool", {"session": session["id"], "name": "sim_advance_navigation",
                                      "arguments": {"meters": 500}})
        self.assertTrue(moved["receipt"]["ok"])
        self.assertEqual(moved["session"]["state"]["media_position_s"], result["state"]["media_position_s"])

    @unittest.skipUnless(available(), "Local CAR-bench environment and mock_data are optional")
    def test_native_media_extension_replays_both_domains(self):
        catalog = self.api("/api/tools?profile=car_bench_media")
        self.assertEqual({f["function"]["name"] for f in catalog}, REGISTERED_TOOLS | MEDIA_TOOLS.keys())
        report = replay(self.city, {"profile": "car_bench_media", "dataset": "media"})
        self.assertEqual((report["passed"], report["failed"]), (12, 0))
        session = self.api("/api/session", {"profile": "car_bench_media",
                           "initial": {"state_of_charge": 41, "media_id": "song24"}})
        receipt = self.api("/api/tool", {"session": session["id"], "name": "get_charging_specs_and_status"})
        self.assertEqual(receipt["receipt"]["result"]["result"]["state_of_charge"], 41)
        played = self.api("/api/tool", {"session": session["id"], "name": "control_media",
                                       "arguments": {"action": "previous"}})
        self.assertEqual(played["session"]["state"]["track"]["media_id"], "song23")
        self.assertEqual(json.loads(played["receipt"]["observation"]), played["receipt"]["result"])
        self.assertEqual(NativeWorld({}).call("get_media_status", {})["error"], "unknown_tool")

    def test_replay_serialized_map_receipts(self):
        sid = self.api("/api/session", {})["id"]
        call = {"name": "get_location_id_by_location_name", "arguments": {"location": "奥森南门"}}
        response = self.api("/api/tool", {"session": sid, "compact": True, **call})["receipt"]
        self.assertTrue(response["ok"])
        report = self.api("/api/replay", [{"profile": "beijing", "calls": [call],
                                           "expected_results": [response["result"]]}])
        self.assertEqual((report["passed"], report["result_checks"]), (1, 1))

    def test_city_navigation_and_origin(self):
        meta = self.api("/api/map")
        self.assertGreater(meta["place_count"], 38000)
        self.assertGreater(meta["junction_count"], 29000)
        self.assertGreater(meta["road_count"], 90000)
        self.assertTrue(self.api("/api/map/0/2909/999")["roads"])
        self.assertEqual(len(self.api("/api/places?offset=2&limit=4&category=airports")["places"]), 4)
        sid = self.api("/api/session", {})["id"]

        def call(name, **kw):
            receipt = self.api("/api/tool", {"session":sid,"name":name,"arguments":kw,"compact":True})["receipt"]
            self.assertTrue(receipt["ok"],receipt)
            return receipt["result"]

        start = call("get_location_id_by_location_name",location="北京南站")["id"]
        end = call("get_location_id_by_location_name",location="首都机场")["id"]
        self.api("/api/origin", {"session":sid,"location_id":start})
        routes = call("get_routes_from_start_to_destination",start_id="HERE",destination_id=end)["routes"]
        self.assertGreater(routes[0]["distance_km"],25)
        self.assertTrue(routes[0]["name_via"])
        self.assertIn("fastest",routes[0]["alias"])
        call("set_new_navigation",route_ids=[routes[0]["route_id"]])
        self.assertEqual(call("get_current_navigation_state")["waypoint_ids"],[start,end])
        along = call("search_poi_along_the_route",route_id=routes[0]["route_id"],category_poi="coffee")["places"]
        self.assertTrue(0<len(along)<=3)
        self.assertIn("detour_from_route_time",along[0])
        call("delete_current_navigation")
        self.assertFalse(call("get_current_navigation_state")["navigation_active"])

    def test_invalid_data_and_isolation(self):
        results = replay(self.city, {"cases": [
            {"calls":[{"name":"open_close_trunk_door","arguments":{"action":"OPEN"}}]},
            {"calls":[{"name":"missing"}]},
            {"calls":[{"name":"get_car_color"}],"expected_state":{"trunk_open":False}},
            {"calls":[{"name":"get_car_color"}],"expected_state":{"trunk_open":0}},
            {"calls":[{"name":"get_car_color","arguments":123,"expected_error":"invalid_arguments"}]},
            {"calls":[{"function":{"name":"get_weather","arguments":"["}}]},
            {"turns":42},
            {"initial":{"soc":False},"calls":[]},
            {"calls":[{"name":"get_ambient_light_status_and_color"}]},
        ]})
        self.assertEqual([c["ok"] for c in results["cases"]],[True,False,True,False,True,False,False,False,True])
        with self.assertRaises(HTTPError) as error:
            self.api("/api/state", {"session":"expired"})
        self.assertEqual(error.exception.code,410)
        self.assertEqual(self.api("/api/health")["status"],"ready")

    def test_concurrent_sessions_and_restoration(self):
        def client(i):
            sid = self.api("/api/session", {"profile":"zh","initial":{"soc":i}})["id"]
            self.api("/api/tool", {"session":sid,"function":{"name":"set_climate_temperature",
                "arguments":json.dumps({"temperature":16+i/2,"seat_zone":"DRIVER"})}})
            state = self.api("/api/state", {"session":sid})
            return state["state"]["driver_c"], state["state"]["soc"], state["sequence"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(client,range(20))),[(16+i/2,i,1) for i in range(20)])

    def test_large_upload(self):
        data = [{"id": i, "calls": [{"name":"get_car_color"}], "expected_state":{"soc":28}} for i in range(10000)]
        report = self.api("/api/replay", data)
        self.assertTrue(report["compact"])
        self.assertEqual((report["passed"], report["calls"], report["state_checks"]), (10000,10000,10000))

    @unittest.skipUnless(available(), "Local CAR-bench environment and mock_data are optional")
    def test_native_profiles_and_safe_math(self):
        first = NativeWorld({"state_of_charge":40})
        second = NativeWorld({})
        self.assertEqual(set(first.tools),REGISTERED_TOOLS)
        self.assertEqual(first.call("get_location_id_by_location_name",{"location":"Munich"})["result"]["result"]["id"],"loc_mun_9995")
        self.assertTrue(first.call("set_climate_temperature",{"temperature":22.5,"seat_zone":"DRIVER"})["ok"])
        self.assertEqual(first.snapshot()["climate_temperature_driver"],22.5)
        self.assertEqual(second.snapshot()["climate_temperature_driver"],20)
        self.assertFalse(first.call("calculate_math",{"expression":"unlisted(1)"})["ok"])
        self.assertEqual(first.call("calculate_math",{"expression":"(1+2)/4"})["observation"],"0.75")
        row = {"context_init_config":'{"state_of_charge":49}',"actions":'[{"name":"get_charging_specs_and_status","kwargs":{}}]'}
        receipt = replay(self.city,[row])["cases"][0]["turns"][0]["receipts"][0]
        self.assertEqual(receipt["result"]["result"]["state_of_charge"],49)
