"""Local single-slot measurements. Explicit cache control and no silent context shift."""
from contextlib import contextmanager
import argparse
import http.client
import json
import socket
import subprocess
import time

from data import EXE,MODEL,OUT,dump,sha,write
from native import Client

BASE=OUT/"joint"
CONFIGS={
    "native":(32768,"f16",1),
    "wide":(131072,"q8_0",4),
    "compact":(131072,"q4_0",4),
}


def memory():
    return subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader"],text=True).strip()


class Local(Client):
    def __init__(self,port,capacity):
        super().__init__(port)
        self.capacity=capacity

    def generate(self,ids,grammar,limit=96,slot=0):
        if not ids or len(ids)+limit+16>=self.capacity:
            raise ValueError(f"Refusing to truncate {len(ids)} input tokens, reserve {limit+16}")
        start=time.perf_counter()
        body=dict(prompt=ids,id_slot=slot,cache_prompt=True,temperature=0,seed=42,
                  n_predict=limit,stream=True,grammar=grammar,return_tokens=True)
        con=http.client.HTTPConnection("127.0.0.1",self.port,timeout=720)
        ttft=tm=None
        answer=[]
        try:
            con.request("POST","/completion",dump(body).encode(),{"Content-Type":"application/json"})
            response=con.getresponse()
            if response.status!=200:
                raise RuntimeError((response.status,response.read()[:400]))
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                line=line[6:].strip()
                if line==b"[DONE]":
                    break
                msg=json.loads(line)
                if "error" in msg or msg.get("truncated"):
                    raise RuntimeError(str(msg.get("error","Server truncated request"))[:300])
                if msg.get("content"):
                    if ttft is None:
                        ttft=1000*(time.perf_counter()-start)
                    answer.append(msg["content"])
                if msg.get("timings"):
                    tm=msg["timings"]
        finally:
            con.close()
        if not tm or ttft is None:
            raise RuntimeError("Incomplete SSE response")
        info={k:tm[k] for k in ("prompt_n","cache_n","predicted_n","prompt_ms","predicted_ms")}
        if info["prompt_n"]+info["cache_n"]!=len(ids):
            raise ValueError(f"Token accounting mismatch {len(ids)} vs {info}")
        return "".join(answer),dict(info,input_n=len(ids),ttft_ms=ttft,
                                    wall_ms=1000*(time.perf_counter()-start))


@contextmanager
def start(config,folder,slots=1):
    folder.mkdir(parents=True,exist_ok=True)
    ctx,kv,scale=CONFIGS[config]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    args=[str(EXE),"-m",str(MODEL),"-ngl","99","-np","1","-c",str(ctx),
          "-b","2048","-ub","512","-fa","on","--no-kv-unified","--cache-ram","0",
          "--no-cache-idle-slots","--cache-reuse","0","--no-context-shift","--no-ui",
          "--slots","--slot-save-path",str(folder),"--reasoning","off",
          "--host","127.0.0.1","--port",str(port),"-lv","3","-ctk",kv,"-ctv",kv,
          "--fit","off","--timeout","720"]
    if scale!=1:
        args.extend(["--rope-scaling","yarn","--rope-scale",str(scale),"--yarn-orig-ctx","32768"])
    if slots!=1:
        args[args.index("-np")+1]=str(slots)
        args[args.index("--no-kv-unified")]="--kv-unified"
        args.extend(["--kv-unified-per-slot",str(ctx)])
    metadata=dict(config=config,ctx=ctx,kv=kv,scale=scale,model=sha(MODEL),server=sha(EXE),
                  args=args,before=memory())
    log=folder/"server.log"
    with log.open("w",encoding="utf8") as f:
        proc=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            api=Local(port,ctx)
            for _ in range(700):
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text(encoding="utf8",errors="replace")[-1000:])
                try:
                    api.http("/health")
                    break
                except (OSError,RuntimeError):
                    time.sleep(.2)
            else:
                raise RuntimeError("llama-server failed to start")
            props=api.http("/props")
            metadata["server_ctx"]=props["default_generation_settings"]["n_ctx"]
            if metadata["server_ctx"]!=ctx:
                raise ValueError("Unexpected actual context")
            api.generate(api.tokens("Choose integer 1."),'root ::= "1"',3)
            api.erase()
            metadata["active"]=memory()
            write(folder/"engine.json",metadata)
            print(config,metadata["active"],flush=True)
            yield api
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=25)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("config",choices=CONFIGS)
    args=a.parse_args()
    out=BASE/("smoke_"+args.config)
    with start(args.config,out) as api:
        ids=api.tokens("Check the rules.\n"*1000)
        first=api.generate(ids,'root ::= "1"',3)[1]
        second=api.generate(ids[:-25]+api.tokens("go."),'root ::= "1"',3)[1]
        assert first["cache_n"]==0 and second["cache_n"]>=len(ids)-25
        write(out/"result.json",dict(cold=first,warm=second))
        print(first,second)
