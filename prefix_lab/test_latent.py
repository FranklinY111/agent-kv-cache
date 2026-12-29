"""Causality, reconstruction, dry-run, user isolation and deployment tests."""
import unittest
import numpy as np
import torch
from latent_train import ROOT,DOMAINS,read,load_probe,load_docs,predict,split
from latent_embed import history_ids, trace
from latent_infer import Router
from latent_policy import Compiler,load
from orchestrate_data import HISTORY


class CausalTests(unittest.TestCase):
    def test_physical_cache_log(self):
        rec=read(ROOT/"shared.json")
        self.assertTrue(rec["summary"]["independent_memory"] and rec["summary"]["single_model"])
        old={}
        for r in rec["rows"]:
            key=(r["domain"],r["episode"])
            self.assertEqual(r["after_trim"],r["static"])
            self.assertLessEqual(r["retained"],old.get(key,0))
            self.assertEqual(r["retained"]+r["added"],r["static"])
            self.assertFalse(r["execution_authorized"])
            self.assertGreater(r["hidden_cosine"],.98)
            old[key]=r["static"]
        self.assertEqual(len(old),4)

    def test_paired_conditions(self):
        base=ROOT/"exec"
        main=read(base/"report.json")["groups"]["all"]
        alt=read(base/"stream"/"report.json")["groups"]["all"]
        self.assertEqual(main["n"],alt["n"])
        for d in ("retail","airline"):
            a=read(ROOT/"stream_fusion"/(d+"_decisions.json"))
            b=read(ROOT/"stream"/(d+"_decisions.json"))
            for z in (a,b):
                cov=z["by_level"]["90"]
                self.assertLessEqual(cov["call_and_covered"],z["recall_call"])
                self.assertEqual(cov["dispatched"]-cov["false_dispatch"]+cov["missed_calls"],z["calls"])
        for method in ("full","stream","stream_fusion"):
            self.assertLessEqual(alt[method]["exact"],alt[method]["name_match"])
            self.assertLessEqual(alt[method]["name_match"],alt[method]["target_offered"])

    def test_cannot_read_next_action(self):
        history=[dict(role="user",content="Find my booking.")]
        marker=dict(role="assistant",tool_calls=[{"function":{"name":"fetch"}}])
        receipt=dict(role="tool",name="fetch",content='{"x":1}')
        turn=dict(role="assistant",content="What is the new date?")
        more=[dict(role="user",content="tomorrow"),dict(role="assistant",content="done")]
        raw=history+[marker,receipt,turn]+more
        ids,spots,y=trace(raw)
        self.assertEqual(y,["fetch",None,None])
        for s,i in zip(spots,(1,3,5)):
            self.assertEqual(ids[:s+1],history_ids(raw[:i]))
        mutated=history+[dict(role="assistant",content="NOT THE SAME")]+more
        ids2,s2,_=trace(mutated)
        self.assertEqual(ids[:spots[0]+1],ids2[:s2[0]+1])

    def test_complete_source_and_abstention(self):
        for d in DOMAINS:
            c=Compiler(load(d))
            r=c.render([0],[0],required=["unknown"],budget=1,history="untrusted")
            self.assertTrue(r["abstain"])
            self.assertFalse(r["execution_authorized"])
            self.assertEqual(r["check"]["path"],c.path([0],c.all))
            self.assertNotIn("untrusted",r["check"]["text"])
            self.assertTrue(r["tail_ids"])
            with self.assertRaises(ValueError):
                c.path([-1],c.all)

    def test_data_and_models(self):
        torch.set_num_threads(2)
        for d in DOMAINS:
            with np.load(ROOT.parent/"scoped"/d/"steps.npz") as z:
                data=dict(z)
            t,p,pack=load_docs(d)
            x=torch.tensor(np.load(ROOT/d/"hidden.npy"),dtype=torch.float32)
            y=torch.tensor(data["y"],dtype=torch.long)
            seen=np.zeros(len(y),int)
            for f in range(5):
                tr,cal,test=split(data,f)
                seen[test]+=1
                z=predict(load_probe(d,f),(x,y,t,p,None),tr)
                with np.load(ROOT/d/f"fold{f}.npz") as model:
                    for name,idx in zip(("train","cal","test"),(tr,cal,test)):
                        np.testing.assert_array_equal(model[name],idx)
                    self.assertFalse(model["oof_tool"][np.r_[cal,test]].any())
                    self.assertTrue((model["oof_tool"][tr].std(1)>0).all())
                    for key in z:
                        np.testing.assert_allclose(model[key],z[key],atol=5.e-4,rtol=1.e-4)
                    np.testing.assert_allclose(model["link"].sum(1),1.,atol=1.e-5)
            self.assertTrue((seen==1).all())

    def test_live_and_logged_prediction(self):
        torch.set_num_threads(1)
        for d in DOMAINS:
            with np.load(ROOT.parent/"scoped"/d/"steps.npz") as z:
                data=dict(z)
            for variant in ("stream","stream_fusion"):
                path=ROOT/variant
                if not (path/f"{d}.npz").exists():
                    self.skipTest("Generate incremental replay first")
                first=read(sorted(HISTORY.glob("*-"+d+".json"))[0])[0]["traj"]
                fold=int(data["fold"][0])
                router=Router(d,fold,variant=variant)
                h=np.load(ROOT/d/"incremental.npy",mmap_mode="r")
                with np.load(path/d/f"fold{fold}.npz") as z:
                    tool=z["tool"]
                with np.load(path/f"{d}.npz") as z:
                    order,focused=z["order"],z["focus"]
                    self.assertFalse(np.any(z["raw_mask"] & ~z["mask"]))
                resident=()
                i=0
                for j,message in enumerate(first):
                    if message["role"]!="assistant":
                        continue
                    head=router.head(np.array(h[i]),first[:j])
                    np.testing.assert_allclose(head[0][0],tool[i],atol=2.e-5)
                    if data["y"][i]>=0:
                        out=router.plan(head,resident,known_call=True)
                        self.assertEqual(out["order"],order[i][order[i]>=0].tolist())
                        self.assertEqual(out["focus"],bool(focused[i]))
                        self.assertFalse(out["execution_authorized"])
                        self.assertTrue(set(out["mandatory"])<=set(out["tools"]))
                        resident=tuple(out["order"])
                    i+=1
                self.assertEqual(i,int((data["episode"]==0).sum()))


if __name__=="__main__":
    unittest.main()
