"""Offline metropolitan Beijing network, points of interest and simulated traffic."""

from datetime import timedelta
from collections import Counter, defaultdict
from functools import lru_cache
from heapq import heappop, heappush
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import math

from trace_pilot.cockpit_ui.open_map import SNAPSHOT, distance_m, search_key

from .catalog import ToolError
from .world import SIM_DATE, plug_details

NETWORK = Path(__file__).with_name("data") / "beijing.zip"


CATEGORIES = {"all": "全部地点", "charging_stations": "充电站", "parking": "停车场", "coffee": "咖啡",
              "landmark": "地标", "restaurants": "餐厅", "fast_food": "快餐", "bakery": "面包店",
              "public_toilets": "公共卫生间", "supermarkets": "超市", "hospital": "医院", "pharmacy": "药店",
              "hotel": "酒店", "metro": "地铁", "airports": "机场", "education": "学校", "bank": "银行", "mall": "商场",
              "park": "公园", "library": "图书馆", "fuel": "加油站", "station": "车站", "cinema": "影院"}
FACILITIES = (
    ("sim-origin", "奥体西路出发点", "landmark", (116.37240, 39.99350), ("奥体西路", "出发点"), None),
    ("sim-conference", "国家会议中心", "landmark", (116.38391, 39.99858), ("会议中心", "国家会议中心东门"), None),
    ("sim-stadium", "国家体育场 · 鸟巢", "landmark", (116.39285, 39.99211), ("鸟巢", "国家体育场"), None),
    ("sim-forest", "奥林匹克森林公园南门", "landmark", (116.38718, 40.01160), ("奥森南门", "奥森", "奥林匹克森林公园"), None),
    ("sim-charge-west", "奥体西路快充站", "charging_stations", (116.37830, 39.99625), ("西路快充",), (0, 24)),
    ("sim-charge-north", "奥森南门超充站", "charging_stations", (116.38854, 40.01014), ("奥森超充",), (0, 24)),
    ("sim-charge-east", "北辰东路充电站", "charging_stations", (116.39622, 39.99951), ("东路充电",), (8, 17)),
    ("sim-parking", "国家会议中心 P2 停车场", "parking", (116.38260, 40.00006), ("会议中心停车场", "P2"), (0, 24)),
    ("sim-parking-stadium", "鸟巢东门停车场", "parking", (116.39426, 39.99254), ("鸟巢停车场",), (7, 23)),
    ("sim-coffee", "北辰咖啡", "coffee", (116.38595, 39.99777), ("咖啡",), (8, 21)),
    ("sim-restaurant", "北辰小馆", "restaurants", (116.39475, 39.99993), ("小馆", "北辰餐厅"), (10, 22)),
    ("sim-fastfood", "奥体便当", "fast_food", (116.38232, 39.99036), (), (10, 22)),
    ("sim-bakery", "北辰面包房", "bakery", (116.38847, 39.99727), (), (7, 21)),
    ("sim-toilet", "奥森南门公共卫生间", "public_toilets", (116.38624, 40.01141), (), (7, 22)),
    ("sim-market", "北辰生活超市", "supermarkets", (116.37826, 40.00372), (), (8, 22)),
    ("sim-hospital", "奥体门诊部", "hospital", (116.39682, 39.99087), ("门诊部",), (8, 20)),
    ("sim-pharmacy", "北辰便民药房", "pharmacy", (116.39458, 40.00218), (), (8, 22)),
    ("sim-hotel", "北辰会议酒店", "hotel", (116.38125, 39.99707), ("会议酒店",), (0, 24)),
    ("sim-metro", "奥林匹克公园地铁站", "metro", (116.38684, 39.99959), ("奥林匹克公园站",), (5, 23)),
    ("sim-tiananmen", "天安门广场", "landmark", (116.3913, 39.9032), ("天安门",), None),
    ("sim-palace", "故宫博物院", "landmark", (116.3909, 39.9149), ("故宫", "紫禁城"), (8, 17)),
    ("sim-temple", "天坛公园", "park", (116.4066, 39.8822), ("天坛",), (6, 22)),
    ("sim-capital-airport", "北京首都国际机场", "airports", (116.5948, 40.0798), ("首都机场", "首都国际机场", "PEK"), (0, 24)),
    ("sim-universal", "北京环球度假区", "landmark", (116.6757, 39.8519), ("环球影城", "北京环球影城"), (9, 21)),
    ("sim-summer", "颐和园东宫门", "park", (116.2756, 39.9955), ("颐和园",), (6, 20)),
)
LANDMARKS = ("sim-conference", "sim-stadium", "sim-forest", "osm-w161298694", "osm-w29201257")
ROUTE_NAMES = {"F": "最快路线", "D": "最短路线", "N": "免收费路线", "A": "备选路线"}
TRAFFIC_PROFILES = {"normal", "peak"}


def closest_on_path(point, geometry):
    """Return distance to the path and distance along it, in meters."""
    scale = math.cos(math.radians(point[1]))
    best, offset = (math.inf, 0), 0
    for left, right in zip(geometry, geometry[1:]):
        x, y = (right[0] - left[0]) * scale, right[1] - left[1]
        length = distance_m(left, right)
        if length == 0:
            continue
        dx, dy = (point[0] - left[0]) * scale, point[1] - left[1]
        t = max(0, min(1, (dx * x + dy * y) / (x*x + y*y)))
        projected = (left[0] + t * (right[0] - left[0]), left[1] + t * y)
        best = min(best, (distance_m(projected, point), offset + t * length))
        offset += length
    return best


def point_at(geometry, meters):
    for left, right in zip(geometry, geometry[1:]):
        length = distance_m(left, right)
        if 0 < length and meters <= length:
            t = meters / length
            return [left[0] + (right[0] - left[0]) * t, left[1] + (right[1] - left[1]) * t]
        meters -= length
    return geometry[-1]


def cell(point):
    return math.floor(point[0]*100), math.floor(point[1]*100)


def neighborhood(point, radius):
    x, y = cell(point)
    for i in range(x-radius, x+radius+1):
        for j in range(y-radius, y+radius+1):
            yield i, j


class City:
    def __init__(self, data):
        self.coordinates = data.pop("coordinates")
        self.edges = [[] for _ in self.coordinates]
        self.reverse = [[] for _ in self.coordinates]
        self.node_grid = defaultdict(list)
        for node, point in enumerate(self.coordinates):
            self.node_grid[cell(point)].append(node)
        self.congestion = []
        for a, b, length, seconds, toll, bends, kinds, name in data.pop("links"):
            left, right = self.coordinates[a], self.coordinates[b]
            lon, lat = (left[0] + right[0]) / 2, (left[1] + right[1]) / 2
            congested = 116.376 < lon < 116.390 and 39.989 < lat < 39.9945 and seconds / length < .12
            if congested:
                self.congestion.append([left, *bends, right])
            edge = (b, length, seconds, bool(toll), bends, seconds * 2.15 if congested else seconds, kinds, name)
            self.edges[a].append(edge)
            self.reverse[b].append((a, edge))
        self.places = {p["id"]: p for p in data.pop("places")}
        self.view = data
        self.origin = "sim-origin"
        for key, name, category, point, aliases, hours in FACILITIES:
            self.places[key] = {"id": key, "name": name, "category": category, "point": point,
                                "aliases": aliases, "hours": hours, "simulated": True}
        self.names = {k: p["name"] for k, p in self.places.items()}
        self.poi_grid = defaultdict(list)
        self.exact = defaultdict(list)
        for key, item in self.places.items():
            if item["category"] == "charging":
                item["category"] = "charging_stations"
            self.poi_grid[cell(item["point"]), item["category"]].append(key)
            for label in (item["name"], *item.get("aliases", ())):
                self.exact[search_key(label)].append(key)

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls):
        with ZipFile(NETWORK) as files:
            return cls(json.loads(gzip.decompress(files.read("network.json.gz"))))

    @lru_cache(maxsize=48)
    def tile(self, level, x, y):
        with ZipFile(NETWORK) as files:
            try:
                return files.read(f"{level}/{x}/{y}.json.gz")
            except KeyError:
                return gzip.compress(b'{"roads":[],"terrain":[],"labels":[]}')

    @lru_cache(maxsize=8192)
    def snap_nodes(self, place_id, departure):
        point = self.places[place_id]["point"]
        for radius in range(1, 9):
            candidates = (n for box in neighborhood(point, radius) for n in self.node_grid.get(box, ()))
            nearest = min(candidates, key=lambda n: distance_m(point, self.coordinates[n]), default=None)
            if nearest is not None and distance_m(self.coordinates[nearest], point) < radius * 840:
                return nearest
        return min(range(len(self.coordinates)), key=lambda n: distance_m(point, self.coordinates[n]))

    def map_view(self):
        # Only the original neighborhood's POIs travel with the initial metadata.
        with gzip.open(SNAPSHOT, "rt", encoding="utf-8") as f:
            original = json.load(f)
        keys = [p["id"] for p in original["places"]] + [p[0] for p in FACILITIES]
        markers = [[k, p["name"], p["category"], p["point"]] for k, p in self.places.items()
                   if p["category"] in {"charging_stations", "coffee", "parking"} and not p.get("simulated")]
        return {**self.view, "title": "北京", "origin": self.origin, "labels": LANDMARKS, "categories": CATEGORIES,
                "roads": [], "terrain": [], "place_count": len(self.places), "junction_count": len(self.edges),
                "places": {key: self.place(key, SIM_DATE.hour) for key in keys}, "markers": markers,
                "traffic_lines": self.congestion, "copyright": "© OpenStreetMap contributors",
                "copyright_url": "https://www.openstreetmap.org/copyright"}

    def place(self, key, hour):
        item = self.places[key]
        category = "charging_stations" if item["category"] == "charging" else item["category"]
        always = category in ("charging_stations", "airports", "parking", "public_toilets", "hotel")
        hours = item.get("hours", (0, 24) if always else (7, 22))
        lon, lat = item["point"]
        plugs = plug_details(key, self) if category == "charging_stations" else []
        return {"id": key, "location_id": key, "name": item["name"], "category": category, "point": item["point"],
                "position": {"longitude": lon, "latitude": lat},
                "simulated": item.get("simulated", False), "hours": hours,
                "opening_hours": f"{hours[0]:02d}:00h - {hours[1]:02d}:00h" if hours else None,
                "phone_number": f"SIM-POI-{key}",
                "open": hours[0] <= hour < hours[1] if hours else None,
                "plugs": plugs, "charging_plugs": [{"plug_id": p["plug_id"], "power_kw": p["power_kw"],
                    "power_type": p["type"], "availability": "available" if p["available"] else "occupied"}
                    for p in plugs]}

    def search_names(self, query, current, hour):
        key = search_key(query)
        if not key:
            raise ToolError("empty_location", "请输入中文地点名或已知别名。")
        matches = self.exact.get(key)
        if not matches and len(key) >= 2:
            matches = self.partial(key)
        origin = self.places[current]["point"]
        ids = sorted(set(matches or []), key=lambda k: (not self.places[k].get("simulated"),
                     distance_m(origin, self.places[k]["point"]), k))
        return [{**self.place(id_, hour), "distance_km": round(distance_m(origin, self.places[id_]["point"])/1000, 2)}
                for id_ in ids[:12]]

    @lru_cache(maxsize=1024)
    def partial(self, query):
        return [k for label, ids in self.exact.items() if query in label for k in ids]

    def pois(self, category, hour, filters, *, center=None, route=None, kilometer=None):
        if category != "charging_stations" and any(f.startswith("charging_stations::") for f in filters):
            raise ToolError("invalid_filter", "充电枪筛选只适用于充电站。")
        origin = self.places[center]["point"] if center else None
        results = []
        if route:
            boxes = set()
            path = route["geometry"]
            for a, b in zip(path, path[1:]):
                count = 1 + int(distance_m(a, b) / 700)
                for i in range(count):
                    boxes.update(neighborhood([a[0]+(b[0]-a[0])*i/count, a[1]+(b[1]-a[1])*i/count], 2))
            boxes.update(neighborhood(path[-1], 2))
        else:
            boxes = neighborhood(origin, 4)
        for key in (k for box in boxes for k in self.poi_grid.get((box, category), ())):
            item = self.place(key, hour)
            if item["category"] != category or key == center:
                continue
            if "any::currently_open" in filters and item["open"] is not True:
                continue
            plugs = item["plugs"]
            if "charging_stations::has_available_plug" in filters:
                plugs = [plug for plug in plugs if plug["available"]]
            if "charging_stations::has_dc_plug" in filters:
                plugs = [plug for plug in plugs if plug["type"] == "DC"]
            if any(value.startswith("charging_stations::") for value in filters) and not plugs:
                continue
            if route:
                distance, progress = closest_on_path(item["point"], route["geometry"])
                if distance > 650 or (kilometer is not None and abs(progress - kilometer * 1000) > 1200):
                    continue
                item.update(distance_km=round(distance / 1000, 2), along_km=round(progress / 1000, 2))
                # Estimate a two-way access spur at 18 km/h, without rerouting every candidate.
                detour = math.ceil(distance*2/300)
                item["detour_from_route_km"] = {"detour": round(distance*2/1000, 2), "unit": "km"}
                item["detour_from_route_time"] = {"hour": detour//60, "minutes": detour%60}
                order = (distance, progress) if "any::sort_by_distance" in filters else (detour, distance, progress)
            else:
                distance = distance_m(origin, item["point"])
                if distance > 2500:
                    continue
                item["distance_km"] = round(distance / 1000, 2)
                duration = math.ceil(distance/300)
                item.update(duration_hours=duration//60, duration_minutes=duration%60)
                order = (distance,)
            results.append((order, key, item))
        return [item for _, _, item in sorted(results)[:3 if route else 12]]

    def shortest_path(self, start, end, metric, *, avoid_toll=False, penalty=None):
        # Bidirectional Dijkstra on the compressed directed road network.
        if start == end:
            return []
        queues = [[(0, start)], [(0, end)]]
        costs = [{start: 0}, {end: 0}]
        previous = [{}, {}]
        bound, join = math.inf, None
        while queues[0] and queues[1] and queues[0][0][0]+queues[1][0][0] < bound:
            side = int(queues[1][0][0] < queues[0][0][0])
            cost, node = heappop(queues[side])
            best, other = costs[side], costs[1-side]
            if cost > best[node]:
                continue
            for item in (self.reverse[node] if side else self.edges[node]):
                target, edge = item if side else (item[0], item)
                if avoid_toll and edge[3]:
                    continue
                weight = edge[metric]
                if penalty and id(edge) in penalty:
                    weight *= 2.6
                val = cost + weight
                if val < best.get(target, math.inf):
                    best[target] = val
                    previous[side][target] = (node, edge)
                    heappush(queues[side], (val, target))
                    total = val + other.get(target, math.inf)
                    if total < bound:
                        bound, join = total, target
        if join is None:
            return []
        path = []
        cursor = join
        while cursor != start:
            cursor, edge = previous[0][cursor]
            path.append(edge)
        path.reverse()
        cursor = join
        while cursor != end:
            cursor, edge = previous[1][cursor]
            path.append(edge)
        return path

    @lru_cache(maxsize=512)
    def routes(self, start, destination, traffic="normal"):
        if start == destination or start not in self.places or destination not in self.places:
            return []
        a, b = self.snap_nodes(start, True), self.snap_nodes(destination, False)

        metric = 5 if traffic == "peak" else 2
        fastest = self.shortest_path(a, b, metric)
        if not fastest and a != b:
            return []
        options = {"F": fastest}
        shortest = self.shortest_path(a, b, 1)
        if shortest and shortest != fastest:
            options["D"] = shortest
        if any(edge[3] for edge in fastest):
            untolled = self.shortest_path(a, b, metric, avoid_toll=True)
            if untolled and untolled not in options.values():
                options["N"] = untolled
        if len(options) == 1 and fastest:
            alternate = self.shortest_path(a, b, metric, penalty={id(edge) for edge in fastest})
            if alternate and alternate != fastest:
                options["A"] = alternate
        result = []
        for mode, edges in options.items():
            from_point, to_point = self.places[start]["point"], self.places[destination]["point"]
            geometry = [from_point, self.coordinates[a]]
            for edge in edges:
                geometry.extend(edge[4])
                geometry.append(self.coordinates[edge[0]])
            geometry.append(to_point)
            access_m = distance_m(from_point, geometry[1]) + distance_m(geometry[-2], to_point)
            length = access_m + sum(edge[1] for edge in edges)
            duration = access_m * 0.36 + sum(edge[metric] for edge in edges)
            result.append({"route_id": f"{start}.{destination}.{traffic}.{mode}", "label": ROUTE_NAMES[mode],
                           "start_id": start, "destination_id": destination, "destination": self.names[destination],
                           "distance_km": round(length / 1000, 2), "distance_m": max(1, round(length)),
                           "minutes": max(1, math.ceil(duration / 60)), "duration_s": max(1, round(duration)),
                           "toll": any(edge[3] for edge in edges), "traffic": traffic,
                           "geometry": geometry, "source": "beijing_osm_simulation"})
        for index, (route, edges) in enumerate(zip(result, options.values())):
            aliases = [["first", "second", "third"][index]]
            if route["duration_s"] == min(r["duration_s"] for r in result):
                aliases.append("fastest")
            if route["distance_m"] == min(r["distance_m"] for r in result):
                aliases.append("shortest")
            hours, minutes = divmod(route["minutes"], 60)
            types = {kind for edge in edges for kind in edge[6]}
            names = Counter()
            for edge in edges:
                if edge[7]:
                    names[edge[7]] += edge[1]
            route.update(duration_hours=hours, duration_minutes=minutes, alias=aliases,
                         includes_toll=route["toll"], road_types=sorted(types or {"urban"}),
                         name_via=names.most_common(1)[0][0] if names else route["label"])
        return result

    def route_by_id(self, route_id, clock):
        parts = route_id.split(".")
        if len(parts) == 4 and parts[2] in TRAFFIC_PROFILES:
            route = next((route for route in self.routes(*parts[:3]) if route["route_id"] == route_id), None)
            if route:
                return {**route, "arrival_time": (clock + timedelta(seconds=route["duration_s"])).isoformat(timespec="minutes")}
        raise ToolError("unknown_route", "找不到路线，请先计算候选路线。")
