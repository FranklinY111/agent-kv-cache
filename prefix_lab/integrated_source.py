"""Fetch or verify the pinned public Sierra simulator under results/integrated only."""
from pathlib import Path
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,re,time

BASE=Path(__file__).resolve().parent
HERE=BASE/"results"/"integrated"/"upstream"
REV="59a200c6d575d595120f1cb70fea53cef0632f6b"
RAW=f"https://raw.githubusercontent.com/sierra-research/tau-bench/{REV}/"
API=f"https://api.github.com/repos/sierra-research/tau-bench/git/trees/{REV}?recursive=1"

def fetch(url):
    for i in range(3):
        try:
            with urlopen(Request(url,headers={"User-Agent":"tau-local-repro"}),timeout=24) as resp:
                return resp.read()
        except OSError:
            if i==2: raise
            time.sleep(i+1)

def provision(offline=True):
    tree=HERE/"git-tree.json"
    if not tree.is_file() and not offline:
        HERE.mkdir(exist_ok=True,parents=True)
        tree.write_bytes(fetch(API))
    meta=json.loads(tree.read_bytes())
    assert meta["sha"]==REV and not meta["truncated"]
    def wanted(name):
        return name in ("README.md","LICENSE","tau_bench/types.py","tau_bench/__init__.py",
                        "tau_bench/agents/tool_calling_agent.py","tau_bench/run.py") or (
                        name.startswith("tau_bench/envs/") and not name.endswith("/tasks.py"))
    blobs={item["path"]:item for item in meta["tree"] if item["type"]=="blob" and wanted(item["path"])}
    def copy(name):
        if not re.fullmatch(r"[a-zA-Z0-9_./]+",name) or ".." in name or name.startswith("/"):
            raise ValueError(name)
        path=HERE/"source"/name
        obj=blobs[name]
        if path.is_file() or offline:
            binary=path.read_bytes()
        else:
            binary=fetch(RAW+name)
        assert len(binary)==obj["size"] and hashlib.sha1(f"blob {len(binary)}\0".encode()+binary).hexdigest()==obj["sha"],name
        if not path.is_file():
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(binary)
        same=BASE/"results"/"partition_inputs"/"tau"/name
        if same.exists():
            assert same.read_bytes()==binary,name
        return hashlib.sha256(binary).hexdigest()
    with ThreadPoolExecutor(max_workers=5) as pool:
        info=dict(zip(blobs,pool.map(copy,blobs)))
    manifest=HERE/"sha256.json"
    if offline or manifest.exists():
        assert info==json.loads(manifest.read_bytes())
    else:
        manifest.write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    return info

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--fetch",action="store_true")
    print("Verified",len(provision(not a.parse_args().fetch)),"files at",REV)
