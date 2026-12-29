"""In-process single-slot llama.cpp LCP checks. No external calls or tool use."""
from collections import Counter
from itertools import combinations
import json

from data import HEAD, LINKS, MODEL, OUT, TOOLS, sha, write
from native import server
from partition_probe import GRAMMAR, SUFFIXES
from scoped_nav import ROOT_BLOCK, END_BLOCK, compile_leaf, encode, lcp, role_block, tool_block

ROOT = OUT / "scoped"
SAVE = ROOT / "lcp"


def nav_cases():
    blocks = {t:tool_block(v) for t,v in TOOLS.items()}
    learned = json.loads((ROOT/"nav/layout.json").read_bytes())["orders"]
    prior = json.loads((ROOT/"nav/report.json").read_bytes())["counts"]
    popularity = Counter(t for names in LINKS.values() for t in names)
    start = "navigation-start"
    for end in ("navigation-replace-waypoint", "navigation-change-destination"):
        expected = next(row["lcp"] for row in prior if row["previous"] == start and row["next"] == end)
        for method in ("role_first","tools_alpha","tools_by_skill_count","tools_dp"):
            prompts = []
            for name in (start,end):
                order = sorted(LINKS[name])
                if method == "tools_by_skill_count":
                    order.sort(key=lambda t:(-popularity[t],t))
                if method == "tools_dp":
                    order = learned[name]
                tools = "".join(blocks[t] for t in order)
                role = role_block(HEAD[name])
                first = method == "role_first"
                text = ROOT_BLOCK + (role+tools if first else tools+role) + END_BLOCK
                assert encode(text) == compile_leaf(name, HEAD[name], order, blocks, first)
                prompts.append(text)
            assert lcp(*map(encode,prompts)) == expected[method]
            yield dict(domain="cockpit", leaves=[start,end], method=method), prompts


def tau_cases():
    for domain in ("retail","airline"):
        groups = json.loads((ROOT/domain/"plan0.json").read_bytes())["groups"]
        i,j = next((i,j) for i,j in combinations(range(len(groups)),2)
                   if groups[i]["parent"] == groups[j]["parent"] and groups[i]["common"])
        assert groups[i]["common"] == groups[j]["common"]
        for g in (groups[i],groups[j]):
            assert Counter(g["flat"].splitlines()) == Counter(g["prefix"].splitlines())
            assert len(encode(g["flat"])) == len(encode(g["prefix"])) == g["tokens"]
        for method in ("flat", "prefix"):
            yield (dict(domain=domain, fold=0, leaves=[i,j], method=method, common=groups[i]["common"]),
                   [groups[i][method],groups[j][method]])


def check(api, metadata, prefixes):
    # Always start cold. No reuse from other pairs, including repeated source prompts.
    api.erase(0)
    expected = lcp(*map(encode,prefixes))
    requests = []
    for phase, static in zip(("cold","warm"),prefixes):
        user = SUFFIXES[phase]
        ids = api.tokens(static+user)
        n = len(encode(static))
        assert tuple(ids) == encode(static+user) and tuple(ids[:n]) == encode(static)
        assert ids[n:] == list(encode(user))
        result = api.run(ids, GRAMMAR, n=3, slot=0)
        assert result["text"] == "1"
        lcp_expected = 0 if phase == "cold" else expected
        record = dict(phase=phase, static=n, dynamic=len(ids)-n, expected_cache=lcp_expected,
                      observed_cache=result["cache_n"], observed_prefill=result["prompt_n"],
                      expected_static_rewrite=n-lcp_expected,
                      observed_static_rewrite=result["prompt_n"]-(len(ids)-n),
                      output=result["text"], sha256=result["sha256"])
        assert record["observed_cache"] == lcp_expected, record
        assert record["expected_static_rewrite"] == record["observed_static_rewrite"], record
        requests.append(record)
    return dict(**metadata, lcp=expected, requests=requests)


def main():
    SAVE.mkdir(exist_ok=True, parents=True)
    cases = [*nav_cases(), *tau_cases()]
    assert encode(SUFFIXES["cold"])[0] != encode(SUFFIXES["warm"])[0]
    with server(SAVE, slots=1) as api:
        results = []
        for metadata, prompts in cases:
            row = check(api,metadata,prompts)
            print(metadata,row["lcp"],row["requests"][1]["observed_static_rewrite"],flush=True)
            results.append(row)
    write(SAVE/"report.json", dict(
        scope="Single-slot forced output for prefix accounting only. No tool calls or latency claims.",
        model=MODEL.name, model_sha256=sha(MODEL), slots=1, erase_before_each_pair=True,
        suffixes=SUFFIXES, grammar=GRAMMAR, pairs=len(results),
        requests=sum(len(r["requests"]) for r in results), results=results))


if __name__ == "__main__":
    main()
