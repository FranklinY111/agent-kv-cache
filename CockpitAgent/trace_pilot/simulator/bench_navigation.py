"""Reproducible stress check of distinct Beijing routes. No reference answers or LLM calls."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

from .city import City
from .replay import replay


def benchmark(count, seed):
    city = City.load()
    rng = random.Random(seed)
    places = sorted(city.places)
    if not 1 <= count <= len(places) * (len(places)-1):
        raise ValueError("Invalid number of distinct start/destination pairs")
    pairs = {}
    while len(pairs) < count:
        start, end = rng.sample(places, 2)
        pairs[start, end] = None
    started = perf_counter()
    done, calls, failures = 0, 0, []
    items = list(pairs)
    for offset in range(0, count, 50):
        batch = items[offset:offset+50]
        cases = []
        for i, (start, end) in enumerate(batch, offset):
            traffic = "normal" if i % 2 else "peak"
            route = f"{start}.{end}.{traffic}.F"
            cases.append({"id": i, "initial": {"location": start, "traffic": traffic},
                          "calls": [
                              {"name": "get_routes_from_start_to_destination",
                               "arguments": {"start_id": "HERE", "destination_id": end}},
                              {"name": "set_new_navigation", "arguments": {"route_ids": [route]}},
                              {"name": "get_current_navigation_state", "arguments": {"detailed_information": False}}],
                          "expected_state": {"navigation": {"navigation_active": True, "waypoint_ids": [start, end]}}})
        report = replay(city, {"cases": cases, "compact": True})
        calls += report["calls"]
        failures.extend(case["id"] for case in report["cases"] if not case["ok"])
        done += len(batch)
        if done % 1000 == 0:
            print(f"{done} / {count}  {perf_counter()-started:.1f}s", flush=True)
    return {"seed": seed, "map_date": city.view["data_date"], "places": len(places),
            "distinct_pairs": count, "calls": calls, "failed": len(failures), "failure_ids": failures,
            "elapsed_seconds": round(perf_counter()-started, 3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stats = benchmark(args.count, args.seed)
    output = json.dumps(stats, indent=2)
    print(output)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    raise SystemExit(int(stats["failed"] > 0))
