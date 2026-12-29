"""Native equivalence checks. Grammar fallback, branch trimming, isolated user, same-input scores."""
import json
from collections import Counter
from integrated_agent import (Native, Worker, Agent, ARMS, routing, assemble, Menu, Transcript,
                               as_message, parse, grammar_for)
from integrated_plan import OUT,torch
from integrated_history import catalog, documents, encode,suffix,msg
from integrated_kv import lcp

def main():
    torch.set_num_threads(1)
    records=[]
    with Native(ctx=8192,batch=1024) as base,Worker(base,16384,4) as w:
        for domain in ("retail","airline"):
            names=documents(domain)[1]
            menu=tuple(range(len(names)))
            header=catalog(domain,menu)
            for typ,request in (("chat","Hi!"),("both","I need a refund. My email is test@example.com."),
                                ("call","Please check my order or reservation ID 12345."),
                                ("call","Please calculate 2+3."),("call","What airports can I fly to?")):
                # Same prompt and empty cache for native and constrained decoding.
                pool=("calculate",) if "calculate" in request or "airports" in request else names
                h=tuple(encode(msg("user",request)))
                ids=header+h+suffix(None,typ=="call")
                outputs=[]
                rows=[]
                for w.quick,w.verify in ((True,True),(False,False),(True,False)):
                    w.reset()
                    text,s=w.generate(menu,ids,len(header),len(header+h),grammar_for(pool,typ),limit=72)
                    outputs.append(text)
                    rows.append(s)
                assert len(set(outputs))==1 and len({r['input_hash'] for r in rows})==1
                assert parse(outputs[0])[0] is not None
                pair=dict(domain=domain,kind=typ,action=parse(outputs[0])[0],tokens=rows[0]['generated'],
                      verified=rows[0]["quick"],native_ms=rows[1]["decode_ms"],fast_ms=rows[2]["decode_ms"])
                records.append(pair)
                print(pair,flush=True)
        w.reset("branch")
        assert any(x["verified"]<x["tokens"]+1 for x in records)
        w.verify=False
        tr=Transcript()
        tr.add(dict(role="user",content="Hello!"))
        r=routing("retail",0)
        menus=r.banks["balanced"]["orders"]
        q=[]
        stored={}
        for ix in [0,1,0,3,4,2,1,0]:
            m=Menu(tuple(menus[ix]),ix)
            p=assemble("retail",tr,ARMS["balanced"],m)
            out,s=w.generate(*p.args(),grammar_for(tuple(r.names[i] for i in m.order),"both"),limit=2)
            assert s["match"]==max([0]+[lcp(x,p.ids) for x in stored.values()])
            if len(q)==2:assert s["reentry"]
            stored[s["dst"]]=p.ids[:p.commit]
            for j in s["drop"]:stored.pop(j)
            q.append([ix,s["fresh"],s["match"],s["history_hit"],s["reentry"]])
            tr.add(as_message("respond",dict(content="Can you provide more details?")))
            tr.add(dict(role="user",content="Can you check my order?"))
        (OUT/"native_check.json").write_text(json.dumps(dict(grammar=records,branch=q),indent=2)+"\n")
        print("branch",q)

if __name__=="__main__":main()
