"""Optional reference integration check, using only the installed CAR-bench mock files."""

import json
from .catalog import REGISTERED_TOOLS, SOURCE_CATALOG
from .examples import examples
from .native import NativeWorld, mock_directory


def verify():
    root = mock_directory()
    def records(name):
        with (root / name).open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)

    contact = next(c for c in records("productivity_and_communication/contacts.jsonl")
                   if c.get("phone_number") and c.get("email"))
    event = next(records("productivity_and_communication/calendars.jsonl"))
    a, b, c, d, e = "loc_mun_9995", "loc_ber_217736", "loc_stu_828398", "loc_ham_166665", "loc_col_464166"
    plug = next(p for p in records("navigation/pois.jsonl") if p.get("corresponding_location_id")==a and p.get("charging_plugs"))
    world = NativeWorld({"current_datetime": {**event["date"],"hour":10,"minute":0}},event["id"])
    checked, errors = set(), {}

    def call(name, **args):
        receipt = world.call(name, args)
        if not receipt["ok"]:
            errors[name] = receipt["message"]
            return {}
        checked.add(name)
        return receipt["result"]

    for name, case in examples().items():
        if name in REGISTERED_TOOLS and SOURCE_CATALOG[name]["category"] in {"vehicle","planning"}:
            call(name, **case["calls"][-1]["arguments"])
    call("get_entries_from_calendar", month=event["date"]["month"],day=event["date"]["day"])
    call("get_contact_id_by_contact_name", contact_first_name=contact["name"]["first_name"])
    call("get_contact_information",contact_ids=[contact["id"]])
    call("send_email",email_addresses=[contact["email"]],content_message="Simulator check")
    call("call_phone_by_number",phone_number=contact["phone_number"])
    call("get_charging_specs_and_status")
    call("get_distance_by_soc",initial_state_of_charge=42,final_state_of_charge=10)
    charger = {"charging_station_id":plug["id"],"charging_station_plug_id":plug["charging_plugs"][0]["plug_id"],
               "start_state_of_charge":30}
    call("calculate_charging_time_by_soc",**charger,target_state_of_charge=60)
    call("calculate_charging_soc_by_time",**charger,charging_time=12)
    world = NativeWorld({})
    call("get_weather",location_or_poi_id=a,month=2,day=14,time_hour_24hformat=12)
    call("get_location_id_by_location_name",location="Munich")
    call("search_poi_at_location",location_id=a,category_poi="parking")

    def route(start,end):
        result = call("get_routes_from_start_to_destination",start_id=start,destination_id=end)
        return result["result"]["routes"][0]["route_id"]

    direct = route(a,b)
    call("search_poi_along_the_route", route_id=direct,category_poi="charging_stations",at_kilometer=90)
    call("convert_route_distance_and_time", route_id=direct, distance_km=10)
    call("set_new_navigation",route_ids=[direct])
    call("navigation_add_one_waypoint",waypoint_id_to_add=c,waypoint_id_before_new_waypoint=a,
         waypoint_id_after_new_waypoint=b,route_id_leading_to_new_waypoint=route(a,c),
         route_id_leading_away_from_new_waypoint=route(c,b))
    call("navigation_replace_one_waypoint",waypoint_id_to_replace=c,new_waypoint_id=d,
         route_id_leading_to_new_waypoint=route(a,d),route_id_leading_away_from_new_waypoint=route(d,b))
    call("navigation_delete_waypoint",waypoint_id_to_delete=d,route_id_without_waypoint=direct)
    call("navigation_replace_final_destination",new_destination_id=e,route_id_leading_to_new_destination=route(a,e))
    call("navigation_add_one_waypoint",waypoint_id_to_add=b,waypoint_id_before_new_waypoint=e,
         route_id_leading_to_new_waypoint=route(e,b))
    call("get_current_navigation_state", detailed_information=True)
    call("navigation_delete_destination",destination_id_to_delete=b)
    call("delete_current_navigation")
    return {"total":len(REGISTERED_TOOLS),"passed":len(checked),"missing":sorted(REGISTERED_TOOLS-checked),
            "errors":errors}


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(int(bool(result["errors"] or result["missing"])))
