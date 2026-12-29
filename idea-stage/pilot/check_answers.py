"""Independently recover targets from rendered model inputs. No task metadata as features."""
from collections import Counter
import probe
import probe_choices

def choose_full(item):
    table,request=item.split('\nFirst choice: ')
    in_stock=[]
    for line in table.splitlines()[2:]:
        code,available,features=line.split(' | ')
        if available=='yes':
            in_stock.append((code,features))
    first,second=request[:-1].split('. If out of stock: ')
    for choice in (first,second):
        for code,features in in_stock:
            if features==choice:
                return code
    return 'X'

def choose_short(item):
    _,requested,substitute,pref=item.split(' | ')
    assert substitute=='substitute: in stock'
    if requested.endswith('in stock'):
        return 'primary'
    if pref=='No preference stated.':
        return 'ask'
    if 'refuse' in pref:
        return 'keep'
    assert 'accept' in pref
    return 'backup'

def main():
    for dataset,fn,sep in [(probe.manifest(),choose_full,''),(probe_choices.manifest(),choose_short,',')]:
        correct=sum(sep.join(fn(text) for text in row['evidence'])==row['gold'] for row in dataset)
        assert correct==len(dataset)
        print(fn.__name__,correct,len(dataset),'position counts', dict(Counter(row['changed'] for row in dataset)))

if __name__=='__main__':
    main()
