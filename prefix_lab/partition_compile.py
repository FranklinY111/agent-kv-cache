"""Compile an arbitrary OpenAI-style tool catalog, without task labels or an agent server."""
import argparse
import json
from pathlib import Path

from partition_serial import fit, measure, workflows
from partition_tau import catalog, write


def compile_tools(document, budget=2560, max_groups=6):
    schemas = {}
    for entry in document["tools"]:
        name = entry["function"]["name"]
        if not name or name in schemas:
            raise ValueError("Each tool must have a distinct, nonempty name")
        schemas[name] = entry
    if not schemas or not document["policy"].strip():
        raise ValueError("Supply tools and a nonempty policy")
    cat = catalog(schemas, document["policy"])
    observed = document.get("sequences")
    sequences = list(workflows(schemas)) if observed is None else observed
    if not isinstance(sequences, list) or not any(sequences):
        raise ValueError("Expected at least one nonempty development sequence")
    if any(not isinstance(row, list) or set(row)-schemas.keys() for row in sequences):
        raise ValueError("Expected sequences of registered tool names")
    plan, cert = fit(cat, sequences, budget, max_slots=max_groups)
    if abs(measure(plan, sequences)[0]["score"]-cert["objective"]) > 1e-5:
        raise RuntimeError("Serial replay does not match the solver")
    return dict(plan=plan, certificate=cert, source="schema" if observed is None else "development",
                max_groups=max_groups, physical_slots=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=2560)
    parser.add_argument("--max-groups", type=int, default=6)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate path for compiled output")
    result = compile_tools(json.loads(args.input.read_bytes()), args.budget, args.max_groups)
    write(args.output, result)
    print(result["plan"]["skill_to_slot"])
