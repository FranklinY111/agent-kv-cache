"""Compile a prefix hierarchy directly from raw skill documents and tool declarations.

A leaf is anchored by a skill. Tools shared by multiple skill routes are
assigned to ancestors or to verified read replicas. Seeing a definition does
not add a capability to the dispatcher's allowlist. All paths are proposals.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import argparse
import hashlib
import json
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from construct_data import OUT, read, write, digest, extract_latent_space, normalize
from construct_select import PROFILE
from construct_dp import mask,bits
from construct_laminar import BlockProblem,candidate_sets
from latent_policy import Compiler, load, ids
from data import ROOT,OUT as OLD, WF, TOOLS, LINKS, refs, sha, dump

HOME = OUT / 'car'
PERMS = ROOT/'CockpitAgent'/'trace_pilot'/'simulator'/'car_bench_tools.json'
LIMIT = 12288


@lru_cache(maxsize=1)
def source_car():
    c = Compiler(load('car'))
    assert len(c.docs)==30 and len(c.names)==70
    for j,name in enumerate(c.docs):
        raw = ''.join(c.pack['texts'][i] for i in c.units[j])
        assert digest(raw) == c.pack['documents'][j]['sha256']
        assert raw in c.parts[f'p{j}'] and set(LINKS[name])=={c.names[i] for i in np.flatnonzero(c.allowed[:,j])}
    for i,name in enumerate(c.names):
        assert json.loads(c.pack['tool_texts'][i])==TOOLS[name]
    return c


def stream_car(split):
    data = read(OLD/'split.json')
    assert not set(data['dev']) & set(data['pool'])
    assert len(data['dev'])==300 and len(data['pool'])==700
    subset = data[split]
    records = refs(set(subset))
    c = source_car()
    trajectories = []
    for task in subset:
        path = []
        for turn in records[task]['turns']:
            for call in turn['calls']:
                i,j = c.names.index(call['name']),c.docs.index(call['skill'])
                assert c.allowed[i,j]
                path.append((j,i))
        trajectories.append((task,path))
    return trajectories


def flow(c,trajectories):
    n = len(c.docs)
    trans = np.zeros((n,n))
    cold = np.zeros(n)
    freq = np.zeros(n)
    for _,seq in trajectories:
        last = None
        for j,t in seq:
            if last is None:
                cold[j] += 1
            elif last!=j:
                trans[last,j] += 1
            freq[j] += 1
            last = j
    return cold, trans, freq


def kernel(c):
    """A continuous affinity from frozen/transfer keys and original SOP bodies."""
    a = extract_latent_space('car',0)
    assert a['pack']['names']==c.names
    # Down-weight generic, high-degree actions like retrieving preferences.
    w = c.allowed.T / np.maximum(1,c.allowed.sum(1))**.5
    z = normalize(w) @ a['feat']
    z = z / np.maximum(1.e-8,np.linalg.norm(z,axis=1,keepdims=True))
    docs = [''.join(c.pack['texts'][i] for i in u).replace('_',' ') for u in c.units]
    f = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english').fit_transform(docs)
    aff = .5*(z@z.T)+.5*(f@f.T).toarray()
    np.fill_diagonal(aff,1.)
    return np.clip(aff,0,1)


def definitions(c):
    perms = read(PERMS)
    reads = {k for k,v in perms.items() if k in TOOLS and v['kind']=='read'
             and all(v.get(a)==TOOLS[k]['function'].get(a) for a in ('description','parameters'))}
    orphan = [i for i in range(len(c.names)) if not c.allowed[i].any()]
    eligible = [i for i in range(len(c.names)) if c.allowed[i].any()]
    cross = [c.names[i] for i in eligible if c.allowed[i].sum()>1 and c.names[i] not in reads]
    return reads,orphan,eligible,cross


def spec(c,seq,*,mode='joint'):
    cold,tr,freq = flow(c,seq)
    alpha = float(read(PROFILE)['fit']['resident_price'])
    rent = .05 * cold.sum()
    sim = kernel(c)
    reads,orphan,eligible,cross = definitions(c)
    names = [f'p{j}' for j in c.all]+[f't{i}' for i in eligible]
    demand = [1<<j for j in c.all]+[mask(np.flatnonzero(c.allowed[i])) for i in eligible]
    single = np.asarray([k[0]=='p' or c.names[int(k[1:])] not in reads for k in names])
    sizes = np.array([c.size[k] for k in names])
    exposure = np.asarray([1.-sim[list(bits(s))].max(0) for s in demand])
    # All terms are measurable per-token weights. An extra dissimilar
    # exposure pays up to one more resident-token charge. No authorization
    # is gained by co-location. The scope ablation sets this surcharge to 0.
    memory = alpha * freq[None,:] * (1. + (exposure if mode!='no_affinity' else 0.*exposure))
    use_tr = tr.copy()
    if mode=='no_sequence':
        # Independence null with matched source mass, destination proportional
        # to the training marginal. Does not have access to test dialogs.
        use_tr = np.outer(tr.sum(1),freq/freq.sum())
    if mode=='no_resident':
        memory *= 0.
    if mode=='nocopy':
        single[:] = True
    if mode in ('replicate','strict_scope'):
        # Structural counterfactual, not an authorization policy.
        single[len(c.docs):] = False
    local = use_tr+use_tr.T
    scale = np.sqrt(np.maximum(1.,local.sum(0)))
    local /= scale[:,None]*scale[None,:]
    joint = (sim+local)/2
    matrices = [local] if mode=='no_affinity' else [sim,local,joint]
    proposals = candidate_sets(len(c.docs),demand,matrices)
    p = BlockProblem(demand,sizes,single,cold,use_tr,memory,rent,
                     LIMIT-c.size['root']-c.size['end'])
    return p,names,proposals,sim


def source_hashes():
    files = [OLD/'split.json',OLD/'latent'/'policy'/'car.json',OLD/'latent'/'car'/'link.npy',
             WF/'tools.json',WF/'skills_index.json',WF/'dataset'/'supervision_1000.jsonl',PERMS,
             Path(__file__),Path(__file__).with_name('construct_laminar.py'),PROFILE]
    return {p.name:sha(p) for p in files}


def materialize(c,path):
    assert len(set(path))==len(path)
    text = ''.join(c.parts[k] for k in path)
    enc = tuple(n for k in path for n in c.ids[k])
    assert tuple(ids(text))==enc
    return enc


def fit(mode):
    c = source_car()
    train = stream_car('dev')
    contract = source_hashes()
    target = HOME/(mode+'.json')
    if target.exists():
        data = read(target)
        assert data['signature']==contract
        return data
    p,keys,sets,sim = spec(c,train,mode=mode)
    result = p.optimize(sets,allow_extra=mode!='strict_scope',seconds=120.)
    label = lambda s: [c.docs[i] for i in bits(s)]
    paths = [['root',*[keys[b] for b in z],'end'] for z in result['paths']]
    owners = {k:[] for k in keys}
    for b,s in result['rows']:
        owners[keys[b]].append(list(bits(s)))
    for j,path in enumerate(paths):
        assert f'p{j}' in path and all(f't{i}' in path for i in np.flatnonzero(c.allowed[:,j]))
        assert len(materialize(c,path))<=LIMIT
    r = result['certificate']
    print(mode,'columns',r['columns'],'nodes',len(set(s for b,s in result['rows'])),
          'seconds',round(r['seconds'],2),'global gap <=',round(100*r['gap_to_bound'],3),
          'pool gap',r['mip_gap'],'copies',r['occurrences']-len(keys),'extra',r['extra'],flush=True)
    reads,orphan,eligible,cross = definitions(c)
    if mode not in ('replicate','strict_scope'):
        assert all(len(owners[f't{i}'])==1 for i in eligible if c.names[i] not in reads)
    # Inventory-only partition. No policy is fabricated for unlinked tools.
    orphan_path = ['root',*[f't{i}' for i in orphan],'end']
    orphan_size = len(materialize(c,orphan_path))
    a = dict(signature=contract,mode=mode,documents=c.docs,tools=c.names,blocks=keys,
             candidates=len(sets),certificate=r,limit=LIMIT,paths=paths,nodes=owners,
             affinity=sim.tolist(),roles={k:dict(declared=label(p.demand[b]),length=int(p.sizes[b]),
                     single=bool(p.single[b])) for b,k in enumerate(keys)},
             unavailable=[c.names[i] for i in orphan],reserve_tokens=orphan_size,
             verified_read=sorted(reads),common_nonread=cross,
             dev_episodes=len(train),dev_calls=sum(len(v) for _,v in train))
    write(target,a)
    return a


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=['joint','strict_scope','no_affinity','no_sequence',
                                                 'nocopy','replicate','no_resident'])
    a = p.parse_args()
    for mode in a.modes:
        fit(mode)


if __name__=='__main__':
    main()
