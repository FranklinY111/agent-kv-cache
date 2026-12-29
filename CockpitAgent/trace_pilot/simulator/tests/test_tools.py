import unittest

from trace_pilot.simulator.catalog import BENCHMARK_TOOLS, TOOL_CATALOG, TOOL_LABELS
from trace_pilot.simulator.world import Simulation


class CockpitToolTests(unittest.TestCase):
    def test_vehicle_reads_and_writes_are_isolated(self):
        world, other = Simulation(weather="rain"), Simulation()
        cases = {
            "set_climate_temperature": {"temperature": 23.5, "seat_zone": "ALL_ZONES"},
            "set_air_conditioning": {"on": True}, "set_fan_speed": {"level": 3.0},
            "set_air_circulation": {"mode": "RECIRCULATION"}, "set_fan_airflow_direction": {"direction": "WINDSHIELD"},
            "set_ambient_lights": {"on": True, "lightcolor": "BLUE"}, "set_fog_lights": {"on": True},
            "set_head_lights_high_beams": {"on": True}, "set_head_lights_low_beams": {"on": False},
            "set_reading_light": {"position": "DRIVER_REAR", "on": True},
            "set_seat_heating": {"seat_zone": "PASSENGER", "level": 2}, "set_steering_wheel_heating": {"level": 1},
            "set_window_defrost": {"on": True, "defrost_window": "FRONT"},
            "open_close_window": {"window": "ALL", "percentage": 25}, "open_close_trunk_door": {"action": "OPEN"},
            "open_close_sunshade": {"percentage": 100}, "open_close_sunroof": {"percentage": 0},
        }
        for tool, spec in TOOL_CATALOG.items():
            if tool in BENCHMARK_TOOLS and spec["category"] == "vehicle":
                with self.subTest(tool=tool):
                    receipt = world.call(tool, cases.get(tool, {}))
                    self.assertTrue(receipt["ok"], receipt)
        self.assertEqual(world.call("get_temperature_inside_car", {})["result"]["driver_c"], 23.5)
        self.assertEqual(other.call("get_temperature_inside_car", {})["result"]["driver_c"], 22)
        self.assertTrue(world.call("get_reading_lights_status", {})["result"]["reading_lights"]["REAR_LEFT"])
        self.assertFalse(world.call("get_exterior_lights_status", {})["result"]["high_beam"])
        self.assertEqual(world.call("open_close_sunroof", {"percentage": 30})["error"], "weather_interlock")
        self.assertEqual(other.call("open_close_sunroof", {"percentage": 30})["error"], "sunshade_interlock")
        self.assertEqual(other.call("set_fan_speed", {"level": True})["error"], "invalid_arguments")
        self.assertEqual(other.call("open_close_window", {"window": "ALL", "percentage": 101})["error"], "invalid_arguments")

    def test_charging_communication_and_utility_tools(self):
        world = Simulation()
        cases = {
            "get_charging_specs_and_status": {}, "get_distance_by_soc": {"initial_state_of_charge": 30},
            "calculate_charging_time_by_soc": {"charging_station_id": "sim-charge-west", "charging_station_plug_id": "dc1",
                                               "start_state_of_charge": 25, "target_state_of_charge": 80},
            "calculate_charging_soc_by_time": {"charging_station_id": "sim-charge-west", "charging_station_plug_id": "dc1",
                                               "start_state_of_charge": 25, "charging_time": 30},
            "get_contact_id_by_contact_name": {"contact_last_name": "陈"},
            "get_contact_information": {"contact_ids": ["sim-contact-chen-work"]},
            "get_entries_from_calendar": {"month": 12, "day": 17}, "call_phone_by_number": {"phone_number": "SIM-001"},
            "send_email": {"email_addresses": ["chen.work@example.invalid"], "content_message": "我快到了"},
            "get_user_preferences": {"preference_categories": {"navigation_and_routing": {"route_selection": True}}},
            "calculate_math": {"expression": "(2+3)^2 / 5"},
            "calculate_datetime": {"original_datetime": {"year": 2026, "month": 12, "day": 31, "hour": 23, "minute": 50},
                                   "times_to_add": [{"hours": 0, "minutes": 15}]},
            "get_weather": {"location_or_poi_id": "HERE", "month": 12, "day": 17, "time_hour_24hformat": 18},
            "think": {"thought": "先检查行程"}, "planning_tool": {"command": "list"},
        }
        self.assertEqual(set(cases), {tool for tool, spec in TOOL_CATALOG.items()
                                    if spec["category"] not in ("vehicle", "navigation", "media")})
        results = {name: world.call(name, args) for name, args in cases.items()}
        self.assertTrue(all(receipt["ok"] for receipt in results.values()), results)
        self.assertEqual(results["calculate_math"]["result"]["result"], 5)
        self.assertEqual(results["calculate_datetime"]["result"]["iso"], "2027-01-01T00:05:00")
        self.assertEqual(results["calculate_charging_time_by_soc"]["result"]["charging_minutes"], 20)
        self.assertEqual(len(results["get_contact_id_by_contact_name"]["result"]["contacts"]), 2)
        self.assertEqual(len(world.state["outbox"]), 1)
        self.assertFalse(world.call("calculate_math", {"expression": "foo(2)"})["ok"])

    def test_plan_mutations_are_atomic(self):
        world = Simulation()
        call = lambda **args: world.call("planning_tool", args)
        self.assertTrue(call(command="create", plan_id="day", title="出发前", steps=[
            {"step_description": "明确地址", "step_dependent_on": []},
            {"step_description": "规划路线", "step_dependent_on": [0]},
        ])["ok"])
        self.assertFalse(call(command="mark_steps", step_updates=[{"step_index": 1, "step_status": "completed"}])["ok"])
        self.assertEqual(call(command="get")["result"]["steps"][1]["step_status"], "not_started")
        self.assertTrue(call(command="mark_steps", step_updates=[{"step_index": i, "step_status": "completed"}
                                                                 for i in range(2)])["ok"])
        self.assertTrue(call(command="set_active", plan_id="day")["ok"])
        self.assertTrue(call(command="update", title="北京出发")["ok"])
        self.assertTrue(call(command="delete")["ok"])
        self.assertEqual(call(command="list")["result"]["plans"], [])

    def test_catalog(self):
        self.assertEqual(len(BENCHMARK_TOOLS), 58)
        self.assertEqual(len(TOOL_CATALOG), 70)
        self.assertEqual(set(TOOL_CATALOG), set(TOOL_LABELS))
