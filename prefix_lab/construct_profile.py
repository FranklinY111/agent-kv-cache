"""Isolate cold prefill versus keeping more resident tokens in a warm sequence."""
from __future__ import annotations
from time import perf_counter
import argparse
import random
import numpy as np
from scipy.stats import theilslopes
import torch
from construct_data import OUT, book, write
from integrated_kv import Native, Worker
from integrated_teacher import monitor
from data import dump


def estimate(rows):
    # Within-batch slopes remove differences in device state over time.
    fits = []
    for batch in sorted({r['trial'] for r in rows}):
        take = [r for r in rows if r['trial']==batch]
        x = [r['tokens'] for r in take]
        slopes = {k:float(theilslopes([r[k] for r in take],x)[0])
                  for k in ('cold','tail','forced','warm')}
        fits.append(slopes)
    med = {k:float(np.median([r[k] for r in fits])) for k in fits[0]}
    return dict(per_trial=fits,median=med,
                resident_price=max(0.,med['warm'])/max(1.e-8,med['cold']),
                cold_per_1k_ms=1000*med['cold'],warm_per_1k_ms=1000*med['warm'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trials',type=int,default=11)
    p.add_argument('--name',default='calibration')
    a = p.parse_args()
    torch.set_num_threads(1)
    target = OUT / 'profiles'
    target.mkdir(parents=True,exist_ok=True)
    path = target / (a.name+'.json')
    if path.exists():
        raise FileExistsError(path)
    rng = random.Random(42)
    sizes = [512,1024,1536,2048,2560,3072,4096,6144,8192,12288]
    seq = []
    for d in ('retail','airline'):
        c = book(d)
        seq.extend(c.materialize(c.path(range(c.n))))
    seq = tuple(seq*3)
    rows = []
    with Native(ctx=8192,batch=1024) as base, Worker(base,16384,4) as w:
        hw = []
        for trial in range(-2,a.trials):
            rng.shuffle(sizes)
            hw.append(monitor())
            for n in sizes:
                w.reset('append')
                t0 = perf_counter()
                w.issue(0,seq[:n])
                t1 = perf_counter()
                w.issue(0,seq[-192:-64])
                t2 = perf_counter()
                for z in seq[-64:]:
                    w.issue(0,(z,))
                t3 = perf_counter()
                w.check_pos(0,n+192)
                if trial>=0:
                    rows.append(dict(trial=trial,tokens=n,cold=1000*(t1-t0),tail=1000*(t2-t1),
                                     forced=1000*(t3-t2),warm=1000*(t3-t1)))
            print("profile",trial,len(rows),flush=True)
    fit = estimate(rows)
    print(dump(fit['median']),fit['resident_price'])
    write(path,dict(protocol='2 warmups, shuffled, 128 new tail and 64 fixed token pushes, no sampling',
                    hardware=hw,trials=a.trials,rows=rows,fit=fit))


if __name__ == '__main__':
    main()
