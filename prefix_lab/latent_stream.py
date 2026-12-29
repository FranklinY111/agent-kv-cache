"""Re-embed one visible decision at a time, with a single persistent dialogue KV."""
from time import perf_counter
import hashlib
import numpy as np
from latent_native import ROOT,Native
from latent_embed import HISTORY,read,write,trace
from data import sha,MODEL


def stream(native,d):
    base=ROOT/d
    ref=read(base/"embedding.json")
    assert ref["model"]==sha(MODEL)
    with np.load(ROOT.parent/"scoped"/d/"steps.npz") as z:
        y,episodes,names=z["y"],z["episode"],z["names"].tolist()
    fingerprint=hashlib.sha256()
    out=np.empty((len(y),native.dim),np.float32)
    n=ep=0
    start=perf_counter()
    for path in sorted(HISTORY.glob("*-"+d+".json")):
        for r in read(path):
            tokens,spots,labels=trace(r["traj"])
            fingerprint.update(hashlib.sha256(np.asarray(tokens,dtype="<i4").tobytes()).hexdigest().encode())
            native.begin()
            cursor=0
            for j,label in zip(spots,labels,strict=True):
                assert episodes[n]==ep and y[n]==(names.index(label) if label else -1)
                new=tokens[cursor:j+1]
                out[n]=native.push(new,[len(new)-1])[0]
                n+=1
                cursor=j+1
            ep+=1
            if ep%150==0:
                print(d,ep,n,round(perf_counter()-start,2),flush=True)
    assert n==len(y) and fingerprint.hexdigest()==ref["inputs"] and np.isfinite(out).all()
    np.save(base/"incremental.npy",out)
    h=np.load(base/"hidden.npy").astype(float)
    c=np.einsum("ij,ij->i",h,out)/(np.linalg.norm(h,axis=1)*np.linalg.norm(out,axis=1))
    info=dict(rows=n,episodes=ep,seconds=perf_counter()-start,inputs=fingerprint.hexdigest(),
              cos_p0_p05_p50=np.percentile(c,[0,5,50]).tolist())
    write(base/"incremental.json",info)
    print(d,info,flush=True)


if __name__=="__main__":
    with Native(ctx=8192,batch=1024,seqs=1) as m:
        for d in ("airline","retail"):
            stream(m,d)
