"""Trace isolation, raw document spans and tokenizer-audited catalogs for joint construction."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
import hashlib
import json
import numpy as np
from scipy.special import softmax

from integrated_plan import ROOT, LATENT, PLANS, DOMAINS, read, write
from integrated_data import steps
from integrated_history import PREAMBLE, TOOLS, CLOSE, documents, catalog, MAX_STATIC, encode
from integrated_kv import lcp
from latent_subagent import extract_latent_space
from latent_policy import Compiler, load
from construct_dp import entering, mask, bits

OUT = ROOT / 'construct'
OPEN = 'opener'
HEAD = '<|im_start|>system\n' + PREAMBLE


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def normalize(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(1.e-12, a.sum(axis=-1, keepdims=True))


@dataclass
class Streams:
    idx: np.ndarray
    user: np.ndarray
    ep: np.ndarray
    y: np.ndarray
    top: np.ndarray
    prob: np.ndarray
    prior: np.ndarray
    history: np.ndarray
    start: np.ndarray

    def flow(self):
        n = self.prob.shape[1]
        counts = np.zeros((n,n))
        histories = np.zeros((n,n))
        misses = np.zeros((n,n))
        valid = np.flatnonzero(~self.start)
        ij = self.top[valid-1], self.top[valid]
        np.add.at(counts, ij, 1.)
        np.add.at(histories, ij, self.prior[valid])
        np.add.at(misses, (self.top,self.y), 1.)
        cold = np.bincount(self.top[self.start], minlength=n)
        freq = np.bincount(self.top, minlength=n)
        assert np.array_equal(freq, counts.sum(0) + cold)
        return dict(cold=cold, flows=counts, history_flow=histories,
                    incoming=entering(cold,counts), lost=entering(np.zeros(n),histories),
                    mistakes=misses, freq=freq, count=len(self.y))


@lru_cache(maxsize=2)
def histories(d):
    # These two columns depend only on the *past* transcript and the episode
    # boundary. No target, router output, prompt length or other arm is reused.
    with np.load(ROOT/'integrated'/'replay'/'calls'/f'{d}.npz') as source:
        mat, cols = source['full'], source['columns'].tolist()
        assert np.array_equal(steps(d)['y']>=0,mat[:,cols.index('count')].astype(bool))
        assert not mat[:,cols.index('overflow')].any()
        return mat[:,cols.index('history_hit')], mat[:,cols.index('history')]


def stream(d,f,split):
    if split not in ('train','cal','test'):
        raise ValueError(split)
    s = steps(d)
    prior, length = histories(d)
    with np.load(LATENT/'stream_fusion'/d/f'fold{f}.npz') as z:
        tr, ca, te = [z[k] for k in ('train','cal','test')]
        groups = [set(s['user'][a]) for a in (tr,ca,te)]
        assert all(not x & y for x,y in combinations(groups,2))
        assert np.array_equal(np.sort(np.r_[tr,ca,te]),np.arange(len(s['y'])))
        assert (s['fold'][ca] == (f+1)%5).all() and (s['fold'][te] == f).all()
        rows = z[split]
        idx = rows[s['y'][rows] >= 0]
        assert np.all(np.diff(idx) > 0)
        raw = z['oof_tool' if split=='train' else 'tool'][idx]
        assert np.isfinite(raw).all() and np.all(np.std(raw,axis=1) > 0)
    prob = softmax(raw.astype(float),axis=1)
    ep = s['episode'][idx]
    first = np.r_[True, ep[:-1] != ep[1:]]
    assert (prior[idx[first]] == 0).all()
    assert np.all(prior[idx] <= length[idx])
    return Streams(idx, s['user'][idx], ep, s['y'][idx], raw.argmax(axis=1), prob,
                   prior[idx], length[idx], first)


@lru_cache(maxsize=2)
def source(d):
    c = Compiler(load(d))
    p = c.pack
    assert p['domain'] == d and p['names'] == steps(d)['names'].tolist()
    text = ''.join(p['texts'])
    policy, names, schema = documents(d)
    assert digest(text) == p['documents'][0]['sha256'] and text.strip() == policy
    assert list(schema) == p['tool_texts'] and list(names) == p['names']
    assert all(digest(t) == m['sha256'] for t,m in zip(p['texts'],p['meta']))
    return c


class Catalog:
    """The all-section path exactly equals the prior experiment's ChatML request."""
    def __init__(self,d,adaptive=False):
        c = source(d)
        self.d,self.adaptive = d,adaptive
        self.names = c.names
        self.n = len(c.names)
        self.docs = list(c.all)
        self.reads = sorted(self.names.index(t) for t in read(ROOT/'scoped'/'flow'/f'{d}.json')['read_tools'])
        self.tools = [f't{t}' for t in range(self.n)]
        self.sections = [f'p{u}' for u in c.all]
        p = c.pack
        self.original = [''.join(p['texts'][j] for j in unit) for unit in c.units]
        core = ''.join(p['texts'][j] for j in p['core'])
        assert core + ''.join(self.original) == ''.join(p['texts'])
        def separate(s):
            # Preserve every byte of each retained span, including terminal whitespace.
            if s.endswith('\n\n'):
                return s
            return s + ('\n' if s.endswith('\n') else '\n\n')
        head = HEAD + separate(core)
        end = CLOSE[1:]
        opener = TOOLS[2:]
        assert TOOLS[:2]=='\n\n' and CLOSE.startswith('\n')
        self.texts = {'root':head,'end':end,OPEN:opener}
        self.texts.update({k:separate(s) for k,s in zip(self.sections,self.original)})
        self.texts.update({k:s+'\n' for k,s in zip(self.tools,p['tool_texts'])})
        self.ids = {k:tuple(encode(text)) for k,text in self.texts.items()}
        self.size = {k:len(z) for k,z in self.ids.items()}
        self.root = ['root'] if adaptive else ['root',*self.sections,OPEN]
        self.movable = ([*self.sections,OPEN] if adaptive else []) + [self.tools[i] for i in self.reads]
        self.fixed_docs = len(self.root)-1
        self.lengths = np.array([self.size[b] for b in self.movable],dtype=float)
        self.head_size = self.volume(self.root)
        self.all_docs = self.volume(self.sections)
        self.full_len = self.volume(['root',*self.sections,OPEN,*self.tools,'end'])
        self.tool_sizes = np.asarray([self.size[k] for k in self.tools])
        self.required = np.zeros(len(self.movable), np.int64)
        self.forbidden = np.zeros_like(self.required)
        if adaptive:
            k = self.movable.index(OPEN)
            # Sections retain their source order even if some are absent.
            # Tools may never precede a policy span.
            for j in range(k):
                self.forbidden[j] = mask(range(j+1,k+1))
            self.required[k+1:] = 1 << k
        self._cache = {}
        for a,b in product(self.ids,self.ids):
            # Check every *legal* local boundary once, then every finished path.
            if b=='root' or a=='end' or (b in self.sections and a not in ['root',*self.sections]):
                continue
            if a in ['root',*self.sections] and b not in [*self.sections,OPEN]:
                continue
            if a in self.tools and b==OPEN:
                continue
            if self.ids[a]+self.ids[b] != tuple(encode(self.texts[a]+self.texts[b])):
                raise ValueError(('Tokenizer boundary',d,a,b))
        all_path = self.path(range(self.n), self.docs)
        assert self.materialize(all_path) == catalog(d,tuple(range(self.n)))
        assert self.full_len <= MAX_STATIC

    def path(self, tools, units=None):
        units = self.docs if units is None else units
        return ['root',*[self.sections[i] for i in units],OPEN,*[self.tools[t] for t in tools],'end']

    def volume(self,items):
        return sum(self.size[k] for k in items)

    def materialize(self,path):
        key = tuple(path)
        if key not in self._cache:
            if key[0]!='root' or key[-1]!='end' or len(set(key))!=len(key):
                raise ValueError(key)
            j = key.index(OPEN)
            docs,tools = key[1:j],key[j+1:-1]
            if tuple(k for k in self.sections if k in docs) != docs:
                raise ValueError("Unknown or reordered policy")
            if not tools or not all(k in self.tools for k in tools):
                raise ValueError("Unknown or empty tool menu")
            ids = tuple(x for k in key for x in self.ids[k])
            text = ''.join(self.texts[k] for k in key)
            assert len(ids)<=MAX_STATIC and tuple(encode(text)) == ids
            if list(docs)==self.sections:
                assert catalog(self.d,tuple(int(k[1:]) for k in tools)) == ids
            self._cache[key] = ids
        return self._cache[key]


@lru_cache(maxsize=4)
def book(d,adaptive=False):
    return Catalog(d,adaptive)


def make_plan(c,cores,paths,*,verify=True,**metadata):
    """Audits ownership, exposures, raw policy bytes and actual token LCPs."""
    cores = [list(map(int,z)) for z in cores]
    assert sorted(sum(cores,[])) == list(range(c.n)) and all(cores)
    assert len(cores)==len(paths)
    paths = [list(z) for z in paths]
    orders,docs,ids = [],[],[]
    for core,path in zip(cores,paths):
        shards = [int(k[1:]) for k in path if k in c.sections]
        order = [int(k[1:]) for k in path if k in c.tools]
        if verify:
            assert set(core)<=set(order)
            assert set(order)-set(core)<=set(c.reads)
        if not c.adaptive:
            assert shards==c.docs
        docs.append(shards)
        orders.append(order)
        ids.append(c.materialize(path))
    assert set(sum(docs, [])) == set(c.docs)
    k = len(ids)
    dist = [[len(y)-lcp(x,y) for y in ids] for x in ids+[()]]
    unique = sorted(set(ids))
    trie = sum(len(row)-(lcp(row,unique[i-1]) if i else 0) for i,row in enumerate(unique))
    return dict(cores=cores, paths=paths, orders=orders, docs=docs,
                dist=dist, trie=trie, leaves=k, **metadata)


def links(d,f,space):
    """Weak section evidence. No evaluation annotation is used to allocate documents."""
    c = source(d)
    # Likelihood ratio counteracts section length and 'popular' common sections.
    def corrected(mat):
        a = normalize(np.asarray(mat) @ c.membership)
        return normalize(a / np.maximum(a.mean(0,keepdims=True), 1e-8))
    prior = corrected(c.weak)
    learned = corrected(space['link'])
    # Blend evidence from the learned probe with exact original text relevance.
    score = normalize(np.sqrt((prior+1e-4)*(learned+1e-4)))
    return score


def signatures(d):
    """Descriptive audits only. No contribution to the training or the solver."""
    sch = [json.loads(t)['function'] for t in source(d).pack['tool_texts']]
    args = [set(s.get('parameters',{}).get('properties',{})) for s in sch]
    names = [set(s['name'].split('_')[1:]) for s in sch]
    def jaccard(sets):
        return np.asarray([[len(i&j)/max(1,len(i|j)) for i in sets] for j in sets])
    return dict(fields=jaccard(args), nouns=jaccard(names))


def old_plan(c,f,variant='balanced'):
    a = read(PLANS/c.d/f'fold{f}.json')
    assert a['names'] == c.names
    b = a['plans'][variant]
    return make_plan(c,b['cores'],[c.path(menu) for menu in b['orders']],original=b['params'])
