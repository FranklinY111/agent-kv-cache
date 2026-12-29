"""Exploratory two-fold user calibration on airline. Separate CPU fits and outputs."""
import argparse

import numpy as np
import torch

import latent_train as probe
from latent_sets import HOME, run, sensitivity, splits
from orchestrate_data import write


OUT = HOME / "airline_cal2"


def training():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    data, batch = probe.dataset("airline", "cpu")
    k = data["fold"]
    cache, plan = {}, []
    for f in range(5):
        a, b = (f + 3) % 5, (f + 4) % 5
        parts = dict(train=np.flatnonzero(np.isin(k, [a, b])),
                     cal=np.flatnonzero(np.isin(k, [(f + 1) % 5, (f + 2) % 5])),
                     test=np.flatnonzero(k == f))
        splits(data, parts, f, cal_folds=2)
        assert sum(map(len, parts.values())) == len(k)
        net = probe.fit(batch, parts["train"], probe.SEED + f)
        out = probe.predict(net, batch, parts["train"])
        torch.save(net.state_dict(), OUT / f"model{f}.pt")
        oof = np.zeros_like(out["tool"])
        # Each nested validation fold is predicted by a separate model fitted
        # only on the other training fold, excluding both calibration folds.
        for source, dest in ((a, b), (b, a)):
            if source not in cache:
                ids = np.flatnonzero(k == source)
                inner = probe.fit(batch, ids, probe.SEED + 10 + source)
                cache[source] = probe.predict(inner, batch)["tool"]
            oof[k == dest] = cache[source][k == dest]
        np.savez_compressed(OUT / f"fold{f}.npz", **parts, **out, oof_tool=oof)
        plan.append(dict(test=f, train=[a, b], calibration=[(f + 1) % 5, (f + 2) % 5],
                         users={name: len(np.unique(data["user"][ids])) for name, ids in parts.items()}))
        print("Exploratory airline CPU fit", plan[-1], flush=True)
    write(OUT / "fit.json", dict(exploratory=True, device="cpu", torch=str(torch.__version__),
                                 seed=probe.SEED, epochs=probe.EPOCHS, inner_fits=len(cache), folds=plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-only", action="store_true")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--sensitivity", action="store_true")
    choices.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    if args.sensitivity:
        sensitivity("airline", output=OUT)
    else:
        if not (args.replay_only or args.weighted):
            training()
        run("airline", cal_folds=2, output=OUT, weighted=args.weighted)
