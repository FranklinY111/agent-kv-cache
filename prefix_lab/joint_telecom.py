"""Offline inventory of Sierra Telecom. Parse source syntax without importing the benchmark."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from pydantic import Field, create_model

ROOT = Path(__file__).resolve().parent / "results" / "joint" / "telecom"
REV = "9daa383b5fe51615248e320759c86a9e100ba5fa"
BASE = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{REV}/"
DATA = "data/tau2/domains/telecom/"
SRC = "src/tau2/domains/telecom/"
FILES = {
    DATA+"main_policy.md": "95943844a0cf11fdf0e2842b483b81d9f9338aa53235712ed131db075d086ed7",
    DATA+"tech_support_manual.md": "015a3ee49ec8c199c5e1a059c922081937b92cf3a5ea74fedbc4357816f389ba",
    SRC+"environment.py": "06977ad57bb875a7caabff6a826e94fd47812448d77a82581e21ad2ab11aca96",
    SRC+"tools.py": "d9d080a61b99a47523c838fe8036451ff7dfbd285946b3e87554e1033cbac44a",
    SRC+"utils.py": "9195707fca3d96b41d78de661bd2408cfaab75793769c9a739a7521b690fc6dd",
    "src/tau2/environment/tool.py": "6dd74021ba95a6f8dfa0971546b768b90e15b212f8f9051156ae6bcdd24b77d3",
    "LICENSE": "e67c5aa0074dfcaefd3c3a1aedb94cb539234aecd15d5a972574e3200e6252fe",
}


def schema(fn):
    """The pinned signatures use primitive types, one-line Google Args and literal defaults."""
    params = fn.args
    if params.vararg or params.kwarg or params.kwonlyargs or params.posonlyargs:
        raise ValueError("Unsupported signature")
    if params.args[0].arg != "self":
        raise ValueError("Expected bound method")
    desc, args = ast.get_docstring(fn).split("\nArgs:\n")
    brief, _, long = desc.strip().partition("\n")
    description = brief + ("\n\n" + long.strip() if long.strip() else "")
    args = args.split("\nReturns:", 1)[0]
    descriptions = dict(re.findall(r"^    (\w+): (.+)$", args, re.M))
    if set(descriptions) != {p.arg for p in params.args[1:]}:
        raise ValueError("Incomplete Args section")
    types = {"str": str, "int": int, "float": float}
    defaults = [ast.literal_eval(value) for value in params.defaults]
    defaults = [...] * (len(params.args) - 1 - len(defaults)) + defaults
    fields = {
        p.arg: (types[ast.unparse(p.annotation)], Field(default, description=descriptions[p.arg]))
        for p, default in zip(params.args[1:], defaults, strict=True)
    }
    return {
        "type": "function",
        "function": {
            "name": fn.name, "description": description,
            "parameters": create_model("parameters", **fields).model_json_schema()
        }
    }


def build():
    sources, texts = [], {}
    for rel, expected in FILES.items():
        name = Path(rel).name
        raw = (ROOT / "source" / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Pinned content differs for {name}")
        texts[name] = raw.decode("utf8")
        sources.append(dict(path=f"source/{name}", url=BASE+rel, sha256=expected, size=len(raw)))
    policy = (
        "<main_policy>\n" + texts["main_policy.md"] + "\n</main_policy>\n"
        "<tech_support_policy>\n" + texts["tech_support_manual.md"] + "\n</tech_support_policy>"
    )
    cls, = (c for c in ast.parse(texts["tools.py"]).body
            if isinstance(c, ast.ClassDef) and c.name == "TelecomTools")
    schemas, kinds = {}, {}
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef) and fn.decorator_list:
            decorator, = fn.decorator_list
            name = ast.unparse(decorator)
            m = re.fullmatch(r"is_tool\(ToolType\.(READ|WRITE|GENERIC)\)", name)
            if m is None:
                raise ValueError(f"Unsupported decorator {name}")
            schemas[fn.name] = schema(fn)
            kinds[fn.name] = m[1]
    if len(schemas) != 13:
        raise ValueError("Expected thirteen TelecomTools agent methods")
    return dict(domain="telecom", policy=policy, schemas=dict(sorted(schemas.items())),
                kinds=kinds, revision=REV, protocol="manual; solo_mode=False; regional_settings=None",
                sources=sources, examples=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    target = ROOT / "catalog.json"
    obj = build()
    if args.verify:
        if json.loads(target.read_bytes()) != obj:
            raise ValueError("Catalog differs from source")
    else:
        target.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    from orchestrate_layout import inventory
    from partition_tau import length
    serialized = "\n".join(json.dumps(v, ensure_ascii=False, separators=(",", ":")) for v in obj["schemas"].values())
    print(dict(tools=len(obj["schemas"]), policy=length(obj["policy"]), schemas=length(serialized),
               total=length(obj["policy"]+"\n"+serialized)))
