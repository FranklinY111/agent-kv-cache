"""Forecast future tool IDs for *cache placement only* using existing causal hidden states."""
import numpy as np
from orchestrate_data import DOMAINS, ROOT, write
from orchestrate_transfer import bootstrap

HORIZONS = (1, 3, 5)


def align(y, episode, user, fold, ntools, horizons=HORIZONS):
    # Episodes are contiguous in the original trace, potentially with replies between calls.
    if not (len(y) == len(episode) == len(user) == len(fold)) or not len(y):
        raise ValueError("mismatched trace arrays")
    first = np.r_[True, episode[1:] != episode[:-1]]
    if (len(set(episode)) != first.sum() or
        np.any(((user[1:] != user[:-1]) | (fold[1:] != fold[:-1])) & ~first[1:])):
        raise ValueError("non-contiguous episode or changing user/fold")
    if len(set(zip(user,fold))) != len(set(user)):
        raise ValueError("user occurs in multiple folds")
    if y.max() >= ntools or min(horizons) < 1:
        raise ValueError("bad tool ID or horizon")
    ix = np.flatnonzero(y >= 0)
    eps = episode[ix]
    targets = np.full((len(ix), len(horizons)), ntools, dtype=np.int64)
    for col, k in enumerate(horizons):
        valid = np.flatnonzero(eps[:-k] == eps[k:])
        targets[valid,col] = y[ix[valid+k]]
    return ix,targets


def fit_predict(h, ids, targets, fold, ntools):
    import torch
    from torch.nn.functional import cross_entropy
    torch.set_num_threads(3)
    h = torch.as_tensor(h,dtype=torch.float32)
    labels = torch.from_numpy(targets)
    classes = ntools+1
    outputs = {m: np.zeros((*targets.shape,classes),dtype=np.float32)
               for m in ("id","hidden","id_hidden")}
    if set(fold) != set(range(5)):
        raise ValueError("expected five user folds")
    for f in range(5):
        # Keep the previous experiment's calibration users out of training too.
        train = (fold != f) & (fold != (f+1)%5)
        test = fold == f
        counts = np.full((ntools,targets.shape[1],classes), .5)
        for j in range(targets.shape[1]):
            np.add.at(counts[:,j],(ids[train],targets[train,j]),1)
        prior = torch.tensor(np.log(counts/counts.sum(axis=-1,keepdims=True))[ids],dtype=torch.float32)
        outputs["id"][test] = prior[test].numpy()
        tr = h[train]
        x = (h - tr.mean(0)) / tr.std(0).clamp_min(1.e-4) / h.shape[1]**.5
        x = torch.cat([x,torch.ones((len(x),1))],dim=1)
        xtr,ytr = x[train],labels[train].reshape(-1)
        for model in ("hidden","id_hidden"):
            base = prior if model == "id_hidden" else torch.zeros_like(prior)
            offset = base[train].reshape(-1,classes)
            w = torch.zeros((x.shape[1],targets.shape[1]*classes),requires_grad=True)
            optimizer = torch.optim.AdamW([w],lr=.06,weight_decay=.01)
            for _ in range(40):
                optimizer.zero_grad()
                z = (xtr @ w).reshape(-1,classes) + offset
                loss = cross_entropy(z,ytr)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                outputs[model][test] = ((x[test] @ w).reshape(-1,targets.shape[1],classes)+base[test]).numpy()
    return outputs


def evaluate(domain):
    data = np.load(ROOT/"scoped"/domain/"steps.npz")
    h = np.load(ROOT/"latent"/domain/"incremental.npy",mmap_mode="r")
    n = len(data["names"])
    y,user,fold,ep = (data[k] for k in ("y","user","fold","episode"))
    if h.shape != (len(y),2048):
        raise ValueError("inconsistent cached features")
    ix,target = align(y,ep,user,fold,n)
    logits = fit_predict(h[ix],y[ix],target,fold[ix],n)
    result = {}
    for j,k in enumerate(HORIZONS):
        out = {}
        for metric in ("including_stop","future_exists","known_continuation"):
            mask = target[:,j] < n if metric != "including_stop" else np.ones(len(ix),dtype=bool)
            labels = target[mask,j]
            width = n if metric=="known_continuation" else n+1
            correct = {m:(z[mask,j,:width].argmax(1)==labels).astype(int) for m,z in logits.items()}
            out[metric] = dict(n=len(labels),users=len(set(user[ix][mask])),
                               accuracy={m:float(ok.mean()) for m,ok in correct.items()},
                               delta_id_hidden_vs_id=bootstrap(user[ix][mask],correct["id_hidden"]-correct["id"]))
        result[str(k)] = out
        print(domain,k,out["future_exists"],flush=True)
    return result


if __name__ == "__main__":
    report = dict(protocol="pre-call final hidden + observed current call ID, before receipt. "
                  "kth subsequent call in episode, replies skipped. STOP if absent. User-disjoint 3/1/1. "
                  "Log smoothed transition prior plus linear residual. 5000 user-cluster bootstrap samples.",
                  results={domain:evaluate(domain) for domain in DOMAINS})
    write(ROOT/"joint"/"horizon.json",report)
