import unittest

from trace_pilot.simulator.city import City
from trace_pilot.simulator.world import Simulation


class NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.city = City.load()

    def setUp(self):
        self.world = Simulation(city=self.city)

    def call(self, name, **args):
        receipt = self.world.call(name, args)
        self.assertTrue(receipt["ok"], receipt)
        return receipt["result"]

    def route(self, start_id, destination_id):
        return self.call("get_routes_from_start_to_destination", start_id=start_id, destination_id=destination_id)["routes"][0]

    def test_chinese_lookup_and_route_pois(self):
        destination = self.call("get_location_id_by_location_name", location="国家会议中心")["locations"][0]
        route = self.route("HERE", destination["location_id"])
        self.assertGreater(len(route["geometry"]), 5)
        self.assertGreater(route["distance_m"], 1000)
        self.assertEqual(route["geometry"][-1], destination["point"])
        filters = ["any::currently_open", "charging_stations::has_dc_plug", "charging_stations::has_available_plug"]
        along = self.call("search_poi_along_the_route", route_id=route["route_id"], category_poi="charging_stations", filters=filters)
        self.assertEqual(along["places"][0]["location_id"], "sim-charge-west")
        self.assertLess(along["places"][0]["along_km"], route["distance_km"])
        nearby = self.call("search_poi_at_location", location_id=destination["location_id"], category_poi="parking")
        self.assertTrue(any(p["location_id"] == "sim-parking" for p in nearby["places"]))
        self.assertEqual(self.call("convert_route_distance_and_time", route_id=route["route_id"], time_minutes=0), {"distance_km": 0})
        self.assertAlmostEqual(self.call("convert_route_distance_and_time", route_id=route["route_id"], distance_km=1)["time_minutes"],
                               route["duration_s"] / (60 * route["distance_m"] / 1000), places=2)
        self.assertGreater(len(self.city.map_view()["places"]), 250)

    def test_navigation_edits_and_advance(self):
        origin, charger, end, coffee, park = "sim-origin", "sim-charge-west", "sim-conference", "sim-coffee", "sim-forest"
        direct = self.route(origin, end)["route_id"]
        self.call("set_new_navigation", route_ids=[direct])
        self.assertEqual(self.world.call("set_new_navigation", {"route_ids": [direct]})["error"], "navigation_already_active")
        parts = (self.route(origin, charger)["route_id"], self.route(charger, end)["route_id"])
        result = self.call("navigation_add_one_waypoint", waypoint_id_to_add=charger, waypoint_id_before_new_waypoint=origin,
                           waypoint_id_after_new_waypoint=end, route_id_leading_to_new_waypoint=parts[0],
                           route_id_leading_away_from_new_waypoint=parts[1])
        self.assertEqual(result["waypoint_ids"], [origin, charger, end])
        self.call("navigation_replace_one_waypoint", waypoint_id_to_replace=charger, new_waypoint_id=coffee,
                  route_id_leading_to_new_waypoint=self.route(origin, coffee)["route_id"],
                  route_id_leading_away_from_new_waypoint=self.route(coffee, end)["route_id"])
        self.call("navigation_replace_final_destination", new_destination_id=park,
                  route_id_leading_to_new_destination=self.route(coffee, park)["route_id"])
        self.assertEqual(self.call("get_current_navigation_state")["waypoint_ids"], [origin, coffee, park])
        self.call("navigation_delete_destination", destination_id_to_delete=park)
        self.assertEqual(self.call("get_current_navigation_state")["waypoint_ids"], [origin, coffee])
        self.call("navigation_add_one_waypoint", waypoint_id_to_add=park, waypoint_id_before_new_waypoint=coffee,
                  route_id_leading_to_new_waypoint=self.route(coffee, park)["route_id"])
        self.call("navigation_delete_waypoint", waypoint_id_to_delete=coffee, route_id_without_waypoint=self.route(origin, park)["route_id"])
        first_point = self.world.snapshot()["navigation"]["position"]
        advanced = self.call("sim_advance_navigation", meters=350)
        self.assertEqual(advanced["advanced_m"], 350)
        self.assertNotEqual(advanced["position"], first_point)
        self.assertLess(advanced["soc_pct"], 28)
        self.assertGreater(self.world.snapshot()["speed_kmh"], 0)
        blocked = self.world.call("navigation_replace_final_destination", {"new_destination_id": end,
                                                                           "route_id_leading_to_new_destination": direct})
        self.assertEqual(blocked["error"], "route_in_progress")
        finished = self.call("sim_advance_navigation", meters=10000)
        self.assertFalse(finished["navigation_active"])
        self.assertTrue(finished["completed"])
        self.assertEqual(self.world.snapshot()["location"], park)
        self.assertEqual(self.world.snapshot()["speed_kmh"], 0)
        self.call("delete_current_navigation")
        self.assertEqual(self.call("get_current_navigation_state")["route_ids"], [])

    def test_disconnected_routes_reject_without_write(self):
        r1 = self.route("sim-origin", "sim-conference")
        r2 = self.route("sim-forest", "sim-stadium")
        result = self.world.call("set_new_navigation", {"route_ids": [r1["route_id"], r2["route_id"]]})
        self.assertEqual(result["error"], "disconnected_routes")
        self.assertFalse(self.world.snapshot()["navigation"]["navigation_active"])
