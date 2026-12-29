"""Freeze exploratory second-round recurrent construction. No call to a test split."""
from __future__ import annotations
from itertools import product
from pathlib import Path
import argparse
import torch
from construct_data import OUT, DOMAINS, read
from construct_select import PL, signature as previous
from construct_roll import Search
from data import dump, sha


ROOT = OUT/'v2'
POLICIES = dict(reference=None,sticky=dict(mode='owner_sticky',stay_delta=.10,kv_beta=0.),
                owner=dict(mode='owner_only',stay_delta=0.,kv_beta=0.))


def signature(d,f):
    return dict(frozen=sha(PL/d/f'fold{f}.json'),code=sha(Path(__file__)),
                search=sha(Path(__file__).with_name('construct_roll.py')))


def address(d,f,family):
    return ROOT/'plans'/family/d/f'fold{f}.json'


def run(d,f,family):
    path = address(d,f,family)
    sig = signature(d,f)
    if path.exists():
        assert read(path)['signature']==sig
        return
    assert read(PL/d/f'fold{f}.json')['signature']==previous(d,f)
    s = Search(d,f,POLICIES[family])
    ans = s.run()
    ans.update(signature=sig,family=family)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.part')
    temp.write_text(dump(ans),encoding='utf8')
    assert read(temp)['signature']==sig
    temp.replace(path)
    print(family,d,f,ans['training_evaluations'],len(ans['rounds']),ans['selected'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('--families',nargs='+',default=list(POLICIES),choices=POLICIES)
    args=p.parse_args()
    for family,d,f in product(args.families,DOMAINS,range(5)):
        run(d,f,family)
