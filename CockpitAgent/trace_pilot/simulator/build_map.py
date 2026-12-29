"""Offline build only. Run with python -m trace_pilot.simulator.build_map Beijing.osm.pbf."""

import argparse
from collections import defaultdict, Counter
import gzip
import json
from math import floor, hypot
from pathlib import Path
from zipfile import ZipFile

import osmium

from trace_pilot.cockpit_ui.open_map import ROAD_SPEEDS, OpenMap, SNAPSHOT, distance_m

# The renderer chooses one level per viewport. All tile coordinates are global WGS84 degrees.
SIZES = (.04, .16, .64)
MAJOR = {"motorway", "trunk", "primary", "secondary"}
MINOR = {"residential", "unclassified", "service", "living_street"}
AMENITIES = {"fast_food": "fast_food", "restaurant": "restaurants", "cafe": "coffee",
             "charging_station": "charging_stations", "parking": "parking", "toilets": "public_toilets",
             "pharmacy": "pharmacy", "hospital": "hospital", "clinic": "hospital", "bank": "bank",
             "university": "education", "school": "education", "fuel": "fuel", "library": "library",
             "cinema": "cinema"}
SHOPS = {"bakery": "bakery", "supermarket": "supermarkets", "convenience": "supermarkets", "mall": "mall"}
SOURCE = "https://download.bbbike.org/osm/bbbike/Beijing/Beijing.osm.pbf"


def pack(obj):
    return gzip.compress(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode(), compresslevel=6, mtime=0)


def classify(t):
    if t.get("aeroway") in ("aerodrome", "terminal"):
        return "airports"
    if t.get("railway") in ("station", "halt") or t.get("station") == "subway":
        return "metro" if t.get("station") == "subway" or t.get("subway") == "yes" else "station"
    if t.get("tourism") in ("hotel", "hostel", "motel"):
        return "hotel"
    if t.get("leisure") == "park":
        return "park"
    if t.get("amenity") in AMENITIES:
        return AMENITIES[t["amenity"]]
    if t.get("shop") in SHOPS:
        return SHOPS[t["shop"]]
    if any(key in t for key in ("tourism", "historic", "amenity", "leisure", "place", "office", "shop", "building")):
        return "landmark"


def simplify(points, epsilon):
    if len(points) < 3:
        return points
    x, y = points[0]
    dx, dy = points[-1][0]-x, points[-1][1]-y
    norm = max(1e-10, hypot(dx, dy))
    dist, i = max((abs((a-x)*dy - (b-y)*dx)/norm, i) for i, (a,b) in enumerate(points[1:-1], 1))
    if dist < epsilon:
        return [points[0], points[-1]]
    return simplify(points[:i+1], epsilon)[:-1] + simplify(points[i:], epsilon)


class Extract(osmium.SimpleHandler):
    def __init__(self, bounds):
        super().__init__()
        self.bounds = bounds
        self.places = {}
        self.tiles = defaultdict(lambda: {"roads": [], "terrain": [], "labels": []})
        self.graph = object.__new__(OpenMap)
        self.graph.edges = defaultdict(list)
        self.graph.coordinates = {}
        self.graph.arrivals = set()
        self.road_info = {}
        self.road_count = 0

    def inside(self, x, y):
        a, b, c, d = self.bounds
        return a <= x <= c and b <= y <= d

    def poi(self, key, tags, x, y):
        cat = classify(tags)
        name = tags.get("name:zh") or tags.get("name")
        if not cat or not self.inside(x, y) or (not name and cat not in ("charging_stations", "public_toilets")):
            return
        name = name or ("充电站" if cat == "charging_stations" else "公共卫生间")
        aliases = sorted({tags.get(k, "") for k in ("name", "name:en", "short_name", "alt_name", "old_name")} - {"", name})
        self.places[key] = {"id": key, "name": name, "point": [round(x, 6), round(y, 6)],
                            "category": cat, "aliases": aliases}

    def node(self, node):
        if (len(node.tags) and ("name" in node.tags or node.tags.get("amenity") in ("charging_station", "toilets"))
                and node.location.valid()):
            self.poi(f"osm-n{node.id}", dict(node.tags), node.location.lon, node.location.lat)

    def tile_path(self, layer, kind, points, levels):
        if len(points) < 2:
            return
        xs, ys = zip(*points)
        for level in range(levels):
            scale = SIZES[level]
            line = points if not level else simplify(points, 0.00018 if level == 1 else .00075)
            if layer == "terrain" and len(line) < 3 and points[0] == points[-1]:
                continue
            for i in range(floor(min(xs)/scale), floor(max(xs)/scale)+1):
                for j in range(floor(min(ys)/scale), floor(max(ys)/scale)+1):
                    self.tiles[level, i, j][layer].append([kind, line])

    def way(self, way):
        t = dict(way.tags)
        kind = t.get("highway")
        park = t.get("leisure") in ("park", "garden") or t.get("landuse") == "forest" or t.get("natural") == "wood"
        water = t.get("natural") == "water" or t.get("waterway") in ("river", "canal")
        named = "name" in t and classify(t)
        if not (kind in ROAD_SPEEDS or park or water or named):
            return
        nodes = [[n.ref, round(n.lon, 6), round(n.lat, 6)] for n in way.nodes if n.location.valid()]
        if len(nodes) < 2 or not any(self.inside(n[1], n[2]) for n in nodes):
            return
        pts = [n[1:] for n in nodes]
        if named:
            self.poi(f"osm-w{way.id}", t, *(sum(p)/len(pts) for p in zip(*pts)))
        if water or park:
            self.tile_path("terrain", "park" if park else "water", pts, 3)
        if kind not in ROAD_SPEEDS:
            return
        self.road_count += 1
        levels = 3 if kind in MAJOR else 1 if kind in MINOR else 2
        self.tile_path("roads", kind, pts, levels)
        x, y = pts[0]
        if kind not in MINOR or 116.358 <= x <= 116.445 and 39.985 <= y <= 40.024:
            self.graph.add_road({"tags": t, "kind": kind, "nodes": nodes})
            road_type = "highway" if kind.split("_")[0] in {"motorway", "trunk"} else "urban"
            for a, b in zip(nodes, nodes[1:]):
                self.road_info[min(a[0], b[0]), max(a[0], b[0])] = (road_type, t.get("name", ""))

    def compact(self):
        # Keep the strongly connected component around the city centre. Collapse
        # degree-two chains, retaining geometry, directions, toll, distance and travel time.
        edges, coords = self.graph.edges, self.graph.coordinates
        reverse = defaultdict(list)
        for node, items in edges.items():
            for other, *_ in items:
                reverse[other].append((node,))

        def visit(graph, start):
            seen, stack = {start}, [start]
            while stack:
                for edge in graph.get(stack.pop(), ()):
                    if edge[0] not in seen:
                        seen.add(edge[0])
                        stack.append(edge[0])
            return seen

        seeds = sorted(edges, key=lambda n: distance_m(coords[n], (116.38391, 39.99858)))
        for seed in seeds[:100]:
            core = visit(edges, seed) & visit(reverse, seed)
            if len(core) > len(edges) // 3:
                break
        if len(core) < 10000:
            raise ValueError("No connected road core")
        keep = set()
        for n in core:
            incoming = {e[0] for e in reverse[n] if e[0] in core}
            outgoing = {e[0] for e in edges[n] if e[0] in core}
            if len(incoming | outgoing) != 2 or len(incoming) != len(outgoing):
                keep.add(n)
        index = {node: i for i, node in enumerate(sorted(keep))}
        links = []
        for start in index:
            for node, length, sec, toll in edges[start]:
                if node not in core:
                    continue
                prev = start
                points = [coords[start]]
                kinds, names = set(), Counter()
                kind, name = self.road_info[min(prev, node), max(prev, node)]
                kinds.add(kind)
                if name:
                    names[name] += length
                while node not in keep:
                    points.append(coords[node])
                    nxt, meters, duration, paid = next(e for e in edges[node] if e[0] in core and e[0] != prev)
                    length, sec, toll = length+meters, sec+duration, toll or paid
                    prev, node = node, nxt
                    kind, name = self.road_info[min(prev, node), max(prev, node)]
                    kinds.add(kind)
                    if name:
                        names[name] += meters
                if node != start:
                    points.append(coords[node])
                    links.append([index[start], index[node], round(length, 2), round(sec, 3), int(toll),
                                  simplify(points, 0.000018)[1:-1], sorted(kinds),
                                  names.most_common(1)[0][0] if names else ""])
        print("Connected nodes, junctions, directed links", len(core), len(index), len(links), flush=True)
        return [coords[node] for node in index], links

    def save(self, dest, date, source):
        with gzip.open(SNAPSHOT, "rt", encoding="utf-8") as f:
            original = json.load(f)
        for p in original["places"]:
            self.places.setdefault(p["id"], p)
        for p in self.places.values():
            x, y = p["point"]
            if p["category"] in ("station", "airports", "park", "metro", "mall", "education", "hospital"):
                self.tiles[0, floor(x/SIZES[0]), floor(y/SIZES[0])]["labels"].append([p["name"], x, y, p["category"]])
        coordinates, links = self.compact()
        print("Roads, tiles, places", self.road_count, len(self.tiles), len(self.places), flush=True)
        print(Counter(item["category"] for item in self.places.values()), flush=True)
        info = {"bounds": self.bounds, "road_count": self.road_count, "tile_sizes": SIZES, "data_date": date,
                "source_url": source, "coordinates": coordinates, "links": links, "places": list(self.places.values())}
        dest.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(dest, "w") as out:
            out.writestr("network.json.gz", pack(info))
            for key, tile in sorted(self.tiles.items()):
                out.writestr("%s/%s/%s.json.gz" % key, pack(tile))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data") / "beijing.zip")
    args = parser.parse_args()
    reader = osmium.io.Reader(str(args.input))
    box = reader.header().box()
    date = reader.header().get("osmosis_replication_timestamp")[:10]
    reader.close()
    job = Extract([box.bottom_left.lon, box.bottom_left.lat, box.top_right.lon, box.top_right.lat])
    job.apply_file(str(args.input), locations=True)
    job.save(args.output, date, args.source)
