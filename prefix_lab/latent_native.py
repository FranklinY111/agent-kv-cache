"""Small, version-specific FFI for the local Windows llama.cpp build b11719.

A batch is prefill-only. Request the post-normalization embedding at the
designated input positions without sampling, logits filtering or output tokens.
"""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from data import MODEL, EXE, OUT
from orchestrate_data import write

ROOT=OUT/"latent"
P=ct.c_void_p
I=ct.c_int32
B=ct.c_bool
U=ct.c_uint32
F=ct.c_float
A=ct.POINTER(I)
V=ct.POINTER(F)

class ModelParams(ct.Structure):
    _fields_=[("devices",P),("buffers",P),("layers",I),("split",I),("load",I),
              ("lazy",I),("gpu",I),("tensor_split",P),("progress",P),("opaque",P),
              ("overrides",P),("flags",B*6)]


class ContextParams(ct.Structure):
    _fields_=[("ctx",U),("batch",U),("ubatch",U),("seqs",U),("snapshots",U),
              ("maxout",U),("perseq",U),("threads",I),("batch_threads",I),
              ("kind",I),("rope",I),("pooling",I),("attention",I),("flash",I),
              ("scales",F*6),("original",U),("defrag",F),("callback",P),("opaque",P),
              ("types",I*2),("moe",ct.c_size_t),("abort",P),("abortdata",P),
              ("embeddings",B),("offload",B),("no_perf",B),("op",B),("swa",B),("unified",B),
              ("samplers",P),("count",ct.c_size_t),("other",P)]


class Batch(ct.Structure):
    _fields_=[("n",I),("token",A),("embd",V),("pos",A),("n_seq_id",A),
              ("seq_id",ct.POINTER(A)),("logits",ct.POINTER(ct.c_int8))]


def bind(lib,name,res,*args):
    f=getattr(lib,name)
    f.argtypes=list(args)
    f.restype=res
    return f


class Native:
    def __init__(self,ctx=4096,batch=1024,seqs=1):
        version=subprocess.run([str(EXE),"--version"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
             text=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW).stdout
        if "build 11719" not in version or "5aeac37a3" not in version or ct.sizeof(P)!=8:
            raise RuntimeError("ABI is pinned to llama.cpp b11719 Windows x64")
        self.dir=os.add_dll_directory(str(EXE.parent))
        lib=ct.CDLL(str(EXE.parent/"llama.dll"))
        self.lib=lib
        ggml=ct.CDLL(str(EXE.parent/"ggml.dll"))
        bind(ggml,"ggml_backend_load_all_from_path",None,ct.c_char_p)(bytes(EXE.parent))
        bind(lib,"llama_backend_init",None)()
        mp=bind(lib,"llama_model_default_params",ModelParams)()
        cp=bind(lib,"llama_context_default_params",ContextParams)()
        if cp.pooling!=-1 or cp.attention!=-1 or cp.seqs!=1:
            raise RuntimeError("Unexpected context defaults")
        mp.layers=99
        self.model=bind(lib,"llama_model_load_from_file",P,ct.c_char_p,ModelParams)(bytes(MODEL),mp)
        if not self.model:
            raise RuntimeError("Cannot open model")
        cp.ctx,cp.batch,cp.ubatch,cp.seqs=ctx,batch,batch,seqs
        cp.threads=cp.batch_threads=5
        cp.pooling=cp.attention=0 # no pooling, CAUSAL
        cp.flash=1
        cp.embeddings=True
        cp.unified=True
        self.params=cp
        self.ctx=bind(lib,"llama_init_from_model",P,P,ContextParams)(self.model,cp)
        if not self.ctx:
            raise RuntimeError("No llama context")
        self.dim=bind(lib,"llama_model_n_embd",I,P)(self.model)
        self.memory=bind(lib,"llama_get_memory",P,P)(self.ctx)
        self.clear=bind(lib,"llama_memory_clear",None,P,B)
        self.decode=bind(lib,"llama_decode",I,P,Batch)
        self.emb=bind(lib,"llama_get_embeddings_ith",V,P,I)
        self.sync=bind(lib,"llama_synchronize",None,P)
        self.capacity=ctx
        self.limit=batch
        self.seqs=seqs
        self.begin()

    def begin(self):
        self.clear(self.memory,False)
        self.used=0

    def push(self,tokens,where,pos=None,seq=None,*,read_vectors=True):
        n=len(tokens)
        if not (0<n<=self.limit and self.used+n<=self.capacity) or any(j<0 or j>=n for j in where):
            raise ValueError("Batch out of bounds")
        tok=np.ascontiguousarray(tokens,dtype=np.int32)
        position=np.arange(self.used,self.used+n,dtype=np.int32) if pos is None else np.ascontiguousarray(pos,dtype=np.int32)
        seqids=np.zeros(n,np.int32) if seq is None else np.ascontiguousarray(seq,dtype=np.int32)
        if len(position)!=n or len(seqids)!=n or seqids.min()<0 or seqids.max()>=self.seqs:
            raise ValueError("Invalid sequence metadata")
        counts=np.ones(n,np.int32)
        seqptr=seqids.ctypes.data+np.arange(n,dtype=np.uintp)*4
        mask=np.zeros(n,np.int8)
        mask[list(where)]=1
        b=Batch(n,tok.ctypes.data_as(A),None,position.ctypes.data_as(A),counts.ctypes.data_as(A),
                seqptr.ctypes.data_as(ct.POINTER(A)),mask.ctypes.data_as(ct.POINTER(ct.c_int8)))
        code=self.decode(self.ctx,b)
        if code:
            raise RuntimeError(f"Prefill failed {code}")
        self.used+=n
        if not read_vectors:
            return
        out=np.empty((len(where),self.dim),np.float32)
        for i,j in enumerate(where):
            ptr=self.emb(self.ctx,int(j))
            if not ptr:
                raise RuntimeError("No embedding at requested position")
            out[i]=np.ctypeslib.as_array(ptr,shape=(self.dim,))
        if not np.isfinite(out).all():
            raise ValueError("Non-finite embedding")
        return out

    def close(self):
        bind(self.lib,"llama_free",None,P)(self.ctx)
        bind(self.lib,"llama_model_free",None,P)(self.model)
        bind(self.lib,"llama_backend_free",None)()
        self.dir.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


def cosine(x,y):
    return float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))


if __name__=="__main__":
    with Native(seqs=8) as m:
        rng=np.random.default_rng(42)
        a,b=rng.integers(100,5000,(2,128))
        start=time.perf_counter()
        whole=m.push(np.r_[a,b],[127,255])
        m.begin()
        x=m.push(a,[127])[0]
        y=m.push(b,[127])[0]
        m.begin()
        split=m.push(np.r_[a,b],[127,255],np.tile(np.arange(128),2),np.repeat([0,1],128))
        m.begin()
        z=m.push(b,[127])[0]
        checks=[cosine(x,whole[0]),cosine(y,whole[1]),cosine(split[0],x),cosine(split[1],z)]
        t=time.perf_counter()
        for j in range(12):
            m.begin()
            h=m.push(np.tile(a,8),[127,511,1023])
        speed=12288/(time.perf_counter()-t)
        report=dict(shape=m.dim,norm=float(np.linalg.norm(y)),cos=checks,speed=speed)
        print(report)
        assert min(checks)>.99 and cosine(x,z)<.999
        write(ROOT/"native_smoke.json",report)
