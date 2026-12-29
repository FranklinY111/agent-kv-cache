"""Paired cluster bootstrap. All variants use aligned support and the same resampled users."""
from __future__ import annotations
import numpy as np
from collections import defaultdict
from dataclasses import dataclass

NBOOT=5000
SEED=42

@dataclass
class Fit:
    mean:float
    samples:np.ndarray

    def as_json(self):
        samples=self.samples[np.isfinite(self.samples)]
        if not len(samples) or not np.isfinite(self.mean):return None
        low,high=np.percentile(samples,[2.5,97.5])
        return dict(value=float(self.mean),lo=float(low),hi=float(high),valid=len(samples))

    def minus(self,base,factor=1.):
        return Fit((self.mean-base.mean)*factor,(self.samples-base.samples)*factor)

    def saving(self,base):
        with np.errstate(divide="ignore",invalid="ignore"):
            return Fit(float(100*(1.-np.divide(self.mean,base.mean))),100*(1.-self.samples/base.samples))

class Bootstrap:
    def __init__(self,keys,seed=SEED,repeats=NBOOT):
        # Domain-stratified user clusters. Within user, all histories, tasks
        # and independent repetitions remain paired across conditions.
        groups=sorted(set(keys))
        strata=defaultdict(list)
        loc={k:j for j,k in enumerate(groups)}
        for k in groups:strata[k[0]].append(loc[k])
        self.groups=groups
        self.count=len(groups)
        self.index=np.array([loc[k] for k in keys],dtype=int)
        self.w=np.zeros((repeats,self.count),float)
        rng=np.random.default_rng(seed)
        for col in strata.values():
            n=len(col)
            draws=rng.integers(0,n,size=(repeats,n))
            for i,j in enumerate(col):
                self.w[:,j]=(draws==i).sum(axis=1)
        assert np.all(self.w.sum(axis=1)==self.count)

    def cluster(self,values):
        values=np.asarray(values,dtype=np.float64)
        if values.shape!=self.index.shape:raise ValueError((values.shape,self.index.shape))
        return np.bincount(self.index,values,minlength=self.count)

    def fit(self,numerator,denominator=None,scale=1.):
        top=self.cluster(numerator)*scale
        bottom=self.cluster(denominator if denominator is not None else np.ones(len(self.index)))
        with np.errstate(divide="ignore",invalid="ignore"):
            return Fit(float(np.divide(top.sum(),bottom.sum())),(self.w@top)/(self.w@bottom))

def describe(values):
    a=np.asarray(values,float)
    if not a.size:return {}
    return dict(mean=float(a.mean()),p50=float(np.percentile(a,50)),p90=float(np.percentile(a,90)),
                p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),n=len(a))

def paired(results,pairs,lower=(),higher=()):
    output={}
    for a,b in pairs:
        if a not in results or b not in results:continue
        ra,rb=results[a],results[b]
        row={}
        for k in (*lower,*higher):
            if k not in ra or k not in rb:continue
            row[k+"_diff"]=ra[k].minus(rb[k]).as_json()
            if k in lower and rb[k].mean>0:
                row[k+"_saving_pct"]=ra[k].saving(rb[k]).as_json()
        output[a+"__"+b]=row
    return output
