"""State transitions for validated, editable, multi-leg routes."""

from datetime import timedelta
from math import ceil

from .catalog import ToolError
from .city import point_at


class Navigation:
    def __init__(self, city, state, clock):
        self.city = city
        self.state = state
        self.clock = clock
        self.routes = []
        self.active = False
        self.completed = False
        self.leg = 0
        self.leg_m = 0
        self.position = city.places[state["location"]]["point"]

    def call(self, tool, args):
        handlers = {
            "get_location_id_by_location_name": self.names, "get_routes_from_start_to_destination": self.find_routes,
            "search_poi_at_location": self.nearby, "search_poi_along_the_route": self.along,
            "get_current_navigation_state": self.view, "convert_route_distance_and_time": self.convert,
            "set_new_navigation": self.start, "delete_current_navigation": self.cancel,
            "navigation_add_one_waypoint": self.insert_waypoint, "navigation_replace_one_waypoint": self.replace_waypoint,
            "navigation_replace_final_destination": self.replace_destination, "navigation_delete_waypoint": self.remove_waypoint,
            "navigation_delete_destination": self.remove_destination, "sim_advance_navigation": self.advance,
        }
        return handlers[tool](**args)

    def location_id(self, id_):
        key = self.state["location"] if id_ == "HERE" else id_
        if key not in self.city.places:
            raise ToolError("unknown_location", "地点未收录在北京模拟地图中。")
        return key

    def names(self, location):
        matches = self.city.search_names(location, self.state["location"], self.clock.hour)
        return {"locations": matches, "id": matches[0]["id"] if matches else None}

    def find_routes(self, start_id, destination_id):
        start, destination = self.location_id(start_id), self.location_id(destination_id)
        routes = self.city.routes(start, destination, self.state["traffic"])
        return {"routes": [self.route(route["route_id"]) for route in routes]}

    def route(self, route_id):
        return self.city.route_by_id(route_id, self.clock)

    def nearby(self, location_id, category_poi, filters=None):
        center = self.location_id(location_id)
        places = self.city.pois(category_poi, self.clock.hour, filters or (), center=center)
        return {"center_id": center, "places": places, "pois_found": places}

    def along(self, route_id, category_poi, at_kilometer=None, filters=None):
        route = self.route(route_id)
        if at_kilometer is not None and not 0 <= at_kilometer <= route["distance_m"] / 1000:
            raise ToolError("invalid_distance", "里程点须位于该路段之内。")
        places = self.city.pois(category_poi, self.clock.hour, filters or (), route=route, kilometer=at_kilometer)
        return {"route_id": route_id, "places": places, "pois_found_along_route": places}

    def convert(self, route_id, time_minutes=None, distance_km=None):
        route = self.route(route_id)
        if (time_minutes is None) == (distance_km is None):
            raise ToolError("invalid_conversion", "请选择换算沿途距离或行驶分钟。")
        if time_minutes is not None:
            if not 0 <= time_minutes <= route["minutes"]:
                raise ToolError("invalid_time", "时间须位于该路段之内。")
            fraction = min(1, time_minutes * 60 / route["duration_s"])
            return {"distance_km": round(fraction * route["distance_m"] / 1000, 2)}
        if not 0 <= distance_km * 1000 <= route["distance_m"]:
            raise ToolError("invalid_distance", "里程须位于该路段之内。")
        return {"time_minutes": round(distance_km * route["duration_s"] / (60 * route["distance_m"] / 1000), 2)}

    @property
    def waypoints(self):
        if not self.routes:
            return []
        return [self.routes[0]["start_id"], *(route["destination_id"] for route in self.routes)]

    def view(self, detailed_information=False):
        route_ids = [route["route_id"] for route in self.routes]
        state = {"navigation_active": self.active, "completed": self.completed, "route_ids": route_ids,
                 "waypoint_ids": self.waypoints, "position": self.position, "waypoints_id": self.waypoints,
                 "routes_to_final_destination_id": route_ids}
        if detailed_information:
            distance_m = sum(route["distance_m"] for route in self.routes)
            elapsed_m = sum(route["distance_m"] for route in self.routes[:self.leg]) + self.leg_m
            remaining = self.routes[self.leg:]
            seconds = sum(route["duration_s"] for route in remaining)
            if remaining:
                seconds -= self.leg_m * remaining[0]["duration_s"] / remaining[0]["distance_m"]
            state.update(routes=self.routes, waypoints=[self.city.place(id_, self.clock.hour) for id_ in self.waypoints],
                         destination=self.city.names[self.waypoints[-1]] if self.routes else None,
                         leg_index=self.leg, traveled_m=elapsed_m, remaining_m=distance_m - elapsed_m,
                         remaining_minutes=ceil(seconds / 60), distance_km=round(distance_m / 1000, 2),
                         duration_s=sum(route["duration_s"] for route in self.routes),
                         eta=(self.clock + timedelta(seconds=seconds)).isoformat(timespec="minutes") if remaining else None)
        return state

    def splice(self, start, end, *routes):
        keep = self.leg + bool(self.leg_m)
        if start < keep:
            raise ToolError("route_in_progress", "已经开始行驶的路段无法改写。")
        combined = [*self.routes[:start], *routes, *self.routes[end:]]
        if not combined:
            return self.cancel()
        self.check_chain(combined, self.waypoints[0])
        self.routes = combined
        return self.view(detailed_information=True)

    def check_chain(self, routes, origin):
        current, visited = origin, {origin}
        for route in routes:
            if route["start_id"] != current or route["destination_id"] in visited:
                raise ToolError("disconnected_routes", "路线段必须相邻连通，且途经点不能重复。")
            current = route["destination_id"]
            visited.add(current)

    def start(self, route_ids):
        if self.active:
            raise ToolError("navigation_already_active", "导航正在进行，可编辑途经点或先结束导航。")
        if not 1 <= len(route_ids) <= 12:
            raise ToolError("invalid_route_count", "请选择 1 至 12 段连续的路线。")
        routes = [self.route(id_) for id_ in route_ids]
        self.check_chain(routes, self.state["location"])
        self.routes, self.active, self.completed = routes, True, False
        self.leg, self.leg_m, self.position = 0, 0, routes[0]["geometry"][0]
        return {**self.view(detailed_information=True), "navigation_set": True,
                "start_id": self.waypoints[0], "destination_id": self.waypoints[-1]}

    def cancel(self):
        self.routes, self.active, self.completed = [], False, False
        self.leg, self.leg_m = 0, 0
        self.state["speed_kmh"] = 0
        self.position = self.city.places[self.state["location"]]["point"]
        return self.view(detailed_information=True)

    def waypoint_index(self, id_):
        if not self.active:
            raise ToolError("navigation_inactive", "请先开启模拟导航。")
        if id_ not in self.waypoints:
            raise ToolError("unknown_waypoint", "指定途经点不在当前路线内。")
        return self.waypoints.index(id_)

    def segment(self, route_id, expected_start, expected_end):
        if not route_id:
            raise ToolError("missing_route", "请选择连接新旧站点的路线段。")
        route = self.route(route_id)
        if (route["start_id"], route["destination_id"]) != (expected_start, expected_end):
            raise ToolError("disconnected_routes", "路线段的起点和终点与请求的站点不匹配。")
        return route

    def insert_waypoint(self, waypoint_id_to_add, waypoint_id_before_new_waypoint, route_id_leading_to_new_waypoint,
                        waypoint_id_after_new_waypoint=None, route_id_leading_away_from_new_waypoint=None):
        index = self.waypoint_index(waypoint_id_before_new_waypoint)
        if len(self.routes) >= 12:
            raise ToolError("invalid_route_count", "一次行程最多包含 12 段路线。")
        waypoints = self.waypoints
        before = self.segment(route_id_leading_to_new_waypoint, waypoints[index], waypoint_id_to_add)
        if index == len(self.routes):
            if waypoint_id_after_new_waypoint or route_id_leading_away_from_new_waypoint:
                raise ToolError("invalid_waypoint_order", "行程终点后只需要一段路线。")
            return self.splice(index, index, before)
        if waypoint_id_after_new_waypoint not in (None, waypoints[index + 1]):
            raise ToolError("invalid_waypoint_order", "指定的前后站点需要相邻。")
        after = self.segment(route_id_leading_away_from_new_waypoint, waypoint_id_to_add, waypoints[index + 1])
        return self.splice(index, index + 1, before, after)

    def replace_waypoint(self, waypoint_id_to_replace, new_waypoint_id,
                         route_id_leading_to_new_waypoint, route_id_leading_away_from_new_waypoint):
        index = self.waypoint_index(waypoint_id_to_replace)
        waypoints = self.waypoints
        if not 0 < index < len(waypoints) - 1:
            raise ToolError("invalid_waypoint_order", "请选择起终点之间的途经点。")
        before = self.segment(route_id_leading_to_new_waypoint, waypoints[index - 1], new_waypoint_id)
        after = self.segment(route_id_leading_away_from_new_waypoint, new_waypoint_id, waypoints[index + 1])
        return self.splice(index - 1, index + 1, before, after)

    def replace_destination(self, new_destination_id, route_id_leading_to_new_destination):
        if not self.active:
            raise ToolError("navigation_inactive", "请先开启模拟导航。")
        route = self.segment(route_id_leading_to_new_destination, self.waypoints[-2], new_destination_id)
        return self.splice(len(self.routes) - 1, len(self.routes), route)

    def remove_waypoint(self, waypoint_id_to_delete, route_id_without_waypoint):
        index = self.waypoint_index(waypoint_id_to_delete)
        waypoints = self.waypoints
        if not 0 < index < len(waypoints) - 1:
            raise ToolError("invalid_waypoint_order", "请选择起终点之间的途经点。")
        bridge = self.segment(route_id_without_waypoint, waypoints[index - 1], waypoints[index + 1])
        return self.splice(index - 1, index + 1, bridge)

    def remove_destination(self, destination_id_to_delete):
        index = self.waypoint_index(destination_id_to_delete)
        if index != len(self.routes):
            raise ToolError("invalid_waypoint_order", "请指定当前最终目的地。")
        if index - 1 == self.leg and not self.leg_m:
            return self.cancel()
        return self.splice(index - 1, index)

    def advance(self, meters):
        if not self.active:
            raise ToolError("navigation_inactive", "请先开启模拟导航。")
        if self.state["trunk_open"]:
            raise ToolError("trunk_open", "请先关闭模拟车辆的后备厢。")
        if self.state["soc"] <= 0:
            raise ToolError("battery_empty", "模拟电量已耗尽。")
        budget = min(meters, round(self.state["soc"] * 4000))
        remainder, drive_seconds = budget, 0.0
        while remainder > 0 and self.leg < len(self.routes):
            route = self.routes[self.leg]
            distance = min(remainder, route["distance_m"] - self.leg_m)
            drive_seconds += distance * route["duration_s"] / route["distance_m"]
            self.leg_m += distance
            remainder -= distance
            if self.leg_m == route["distance_m"]:
                self.state.update(location=route["destination_id"], current_location=route["destination_id"])
                self.position = route["geometry"][-1]
                self.leg += 1
                self.leg_m = 0
            else:
                self.position = point_at(route["geometry"], self.leg_m)
        advanced = budget - remainder
        self.clock += timedelta(seconds=drive_seconds)
        self.completed = self.leg == len(self.routes)
        self.active = not self.completed
        soc = round(max(0, self.state["soc"] - advanced / 4000), 4)
        speed = round(3.6 * advanced / drive_seconds) if self.active and drive_seconds and soc else 0
        self.state.update(soc=soc, odometer_km=round(self.state["odometer_km"] + advanced / 1000, 3), speed_kmh=speed)
        return {**self.view(detailed_information=True), "advanced_m": advanced, "soc_pct": soc}
