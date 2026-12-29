"""Runnable catalog examples. A setup sequence runs only in the isolated test world."""

from .catalog import TOOL_CATALOG


def examples():
    origin, end, via, other = "sim-origin", "sim-conference", "sim-charge-west", "sim-coffee"

    def route(start, dest):
        return f"{start}.{dest}.peak.F"

    direct = route(origin, end)
    plug = {"charging_station_id": via, "charging_station_plug_id": "dc1", "start_state_of_charge": 28}
    args = {
        "open_close_sunroof": {"percentage": 30},
        "open_close_sunshade": {"percentage": 100},
        "open_close_trunk_door": {"action": "OPEN"},
        "open_close_window": {"window": "DRIVER", "percentage": 25},
        "set_air_circulation": {"mode": "RECIRCULATION"},
        "set_air_conditioning": {"on": False},
        "set_ambient_lights": {"on": True, "lightcolor": "BLUE"},
        "set_climate_temperature": {"seat_zone": "DRIVER", "temperature": 23.5},
        "set_fan_airflow_direction": {"direction": "WINDSHIELD"},
        "set_fan_speed": {"level": 4},
        "set_fog_lights": {"on": True},
        "set_head_lights_high_beams": {"on": True},
        "set_head_lights_low_beams": {"on": False},
        "set_reading_light": {"position": "DRIVER_REAR", "on": True},
        "set_seat_heating": {"seat_zone": "PASSENGER", "level": 2},
        "set_steering_wheel_heating": {"level": 1},
        "set_window_defrost": {"defrost_window": "FRONT", "on": True},
        "get_location_id_by_location_name": {"location": "国家会议中心"},
        "get_routes_from_start_to_destination": {"start_id": "HERE", "destination_id": end},
        "search_poi_at_location": {"location_id": "HERE", "category_poi": "charging_stations"},
        "search_poi_along_the_route": {"route_id": direct, "category_poi": "charging_stations",
                                       "filters": ["charging_stations::has_available_plug"]},
        "convert_route_distance_and_time": {"route_id": direct, "distance_km": 1},
        "get_current_navigation_state": {"detailed_information": True},
        "set_new_navigation": {"route_ids": [direct]},
        "navigation_add_one_waypoint": {"waypoint_id_to_add": via, "waypoint_id_before_new_waypoint": origin,
            "waypoint_id_after_new_waypoint": end, "route_id_leading_to_new_waypoint": route(origin, via),
            "route_id_leading_away_from_new_waypoint": route(via, end)},
        "navigation_replace_one_waypoint": {"waypoint_id_to_replace": via, "new_waypoint_id": other,
            "route_id_leading_to_new_waypoint": route(origin, other),
            "route_id_leading_away_from_new_waypoint": route(other, end)},
        "navigation_replace_final_destination": {"new_destination_id": other,
                                                 "route_id_leading_to_new_destination": route(origin, other)},
        "navigation_delete_waypoint": {"waypoint_id_to_delete": via, "route_id_without_waypoint": direct},
        "navigation_delete_destination": {"destination_id_to_delete": end},
        "sim_advance_navigation": {"meters": 500},
        "get_distance_by_soc": {"initial_state_of_charge": 28, "final_state_of_charge": 10},
        "calculate_charging_time_by_soc": {**plug, "target_state_of_charge": 80},
        "calculate_charging_soc_by_time": {**plug, "charging_time": 15},
        "get_contact_id_by_contact_name": {"contact_last_name": "陈"},
        "get_entries_from_calendar": {"month": 12, "day": 17},
        "get_contact_information": {"contact_ids": ["sim-contact-chen-work"]},
        "call_phone_by_number": {"phone_number": "SIM-001"},
        "send_email": {"email_addresses": ["chen.work@example.invalid"], "content_message": "预计 18 点到达。"},
        "get_weather": {"location_or_poi_id": "HERE", "month": 12, "day": 17, "time_hour_24hformat": 18},
        "get_user_preferences": {"preference_categories": {"vehicle_settings": {"climate_control": True}}},
        "calculate_math": {"expression": "(72 * 0.35) / 120 * 60"},
        "calculate_datetime": {"original_datetime": {"year": 2026, "month": 12, "day": 17, "hour": 17, "minute": 20},
                               "times_to_add": [{"hours": 0, "minutes": 45}]},
        "think": {"thought": "检查电量"},
        "planning_tool": {"command": "create", "plan_id": "meeting", "title": "补能后赴会",
                          "steps": [{"step_description": "查询可用充电站", "step_dependent_on": []}]},
        "search_media": {"query": "星河"},
        "control_media": {"action": "play", "media_id": "song03"},
        "set_media_volume": {"volume": 25},
        "seek_media": {"position_s": 45},
        "set_playback_mode": {"mode": "shuffle"},
        "play_media_playlist": {"playlist_id": "night"},
        "update_media_queue": {"action": "play_next", "media_id": "song14"},
        "set_media_favorite": {"favorite": True},
    }
    start = ["set_new_navigation"]
    via_stop = [*start, "navigation_add_one_waypoint"]
    setup = {"open_close_sunroof": ["open_close_sunshade"], "get_media_queue": ["play_media_playlist"],
             "navigation_add_one_waypoint": start, "navigation_replace_one_waypoint": via_stop,
             "navigation_replace_final_destination": start, "navigation_delete_waypoint": via_stop,
             "navigation_delete_destination": start, "delete_current_navigation": start,
             "get_current_navigation_state": start, "sim_advance_navigation": start}

    def call(name):
        return {"name": name, "arguments": args.get(name, {})}

    return {name: {"id": name, "initial": {"weather": "rain"} if name == "set_fog_lights" else {},
                   "calls": [call(item) for item in [*setup.get(name, []), name]]} for name in TOOL_CATALOG}
