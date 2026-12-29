"""Descriptive audit only. Public train references are not delegation targets."""
from pathlib import Path
from hashlib import sha256
from urllib.request import Request, urlopen
from collections import Counter, defaultdict
import argparse
import json

HERE = Path(__file__).resolve().parent
COMMIT = 'fc0055dc4e0a316c3f83133267fbd6faaa770992'
ROOT = HERE / '.data' / COMMIT
HASHES = json.loads((HERE / 'input_hashes.json').read_bytes())


def read_data(path, download=False):
    target = ROOT / path
    if not target.is_file() and download:
        url = f'https://raw.githubusercontent.com/sierra-research/tau2-bench/v1.0.1/data/tau2/domains/{path}'
        with urlopen(Request(url, headers={'User-Agent':'tau2-prefix-audit'}), timeout=90) as response:
            payload = response.read()
        if sha256(payload).hexdigest() != HASHES[path]:
            raise ValueError('Unexpected upstream version: ' + path)
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(payload)
    payload = target.read_bytes()
    if sha256(payload).hexdigest() != HASHES[path]:
        raise ValueError('Local data mismatch: ' + path)
    return json.loads(payload) if path.endswith('.json') else payload.decode('utf-8')


def results():
    result = {'commit': COMMIT, 'interpretation':'Train reference lists only, not dependencies, successes or measured delegation benefits.'}
    db = read_data('retail/db.json')
    for domain in ('retail','airline','telecom'):
        splits = read_data(f'{domain}/split_tasks.json')
        train = set(splits['train'])
        test = set(splits['test'])
        assert not train & test and train | test == set(splits['base'])
        rows = [x for x in read_data(f'{domain}/tasks.json') if x['id'] in train]
        assert len(rows) == len(train) == len(set(x['id'] for x in rows))
        policy = read_data(domain + ('/main_policy.md' if domain == 'telecom' else '/policy.md'))
        assert 'one tool call at a time' in policy
        data = result[domain] = dict(n_train=len(rows), n_test=len(test), one_tool_at_a_time=True)
        actions = {x['id']:x['evaluation_criteria']['actions'] or [] for x in rows}
        data['empty_reference_actions'] = sum(not a for a in actions.values())
        if domain == 'telecom':
            data['actors_per_task'] = dict(Counter('+'.join(sorted({t['requestor'] for t in a})) for a in actions.values()))
            continue
        keys = [('reservation_id','get_reservation_details',None)] if domain=='airline' else [
            ('order_id','get_order_details','orders'),('product_id','get_product_details','products')]
        for mode in (['raw','in_db'] if domain=='retail' else ['raw']):
            flags = {}
            for field,tool,table in keys:
                flags[field] = [i for i,acts in actions.items() if len({
                    t['arguments'][field] for t in acts if t['name']==tool
                    and (mode=='raw' or t['arguments'][field] in db[table])
                }) >= 2]
            data[mode] = dict(at_least_two_distinct={k:len(v) for k,v in flags.items()},
                              union=len(set().union(*flags.values())), task_ids=flags)
        if domain=='retail':
            valid = set().union(*data['in_db']['task_ids'].values())
            writes = ('cancel_', 'exchange_', 'return_', 'modify_')
            # One reference write can cover many items. This is not a causal DAG.
            writes_per_task = [sum(t['name'].startswith(writes) for t in actions[k]) for k in valid]
            data['valid_read_sample'] = {
                'n': len(valid),
                'no_business_write': writes_per_task.count(0),
                'one_business_write': writes_per_task.count(1),
                'many_business_writes':sum(n>1 for n in writes_per_task),
            }
            by_person = defaultdict(list)
            odd_ids = defaultdict(list)
            for k in sorted(actions, key=int):
                for t in actions[k]:
                    for fld,tool,table in keys:
                        if t['name']==tool and t['arguments'][fld] not in db[table]:
                            odd_ids[fld].append(k)
                if k not in valid:
                    continue
                orders = {t['arguments'].get('order_id') for t in actions[k]} & db['orders'].keys()
                users = {db['orders'][item]['user_id'] for item in orders}
                assert len(users)==1
                by_person[next(iter(users))].append(k)
            data['read_ids_not_in_db'] = {key:sorted(set(v),key=int) for key,v in odd_ids.items()}
            data['tasks_grouped_by_referenced_customer'] = list(by_person.values())
            data['n_distinct_customers_in_valid_sample'] = len(by_person)
            # A synthetic split for pilot planning only. Validation does not look at official test outcomes.
            assert sum(map(len,by_person.values()))==len(valid)
            def before_exchange(i):
                assert actions[i][-1]['name']=='exchange_delivered_order_items'
                return [(t['name'],t['arguments']) for t in actions[i][:-1]]
            assert before_exchange('0') == before_exchange('1')
            assert all(t['initial_state'] is None for t in rows if t['id'] in ('0','1'))
            assert all(t['initial_state'] is None for t in rows if t['id'] in ('2','3','4','46','47'))
            data['pair_0_1'] = dict(same_prior_reference_calls=len(before_exchange('0')),
                num_exchanges=[len(actions[i][-1]['arguments']['new_item_ids']) for i in ('0','1')])
            assert data['pair_0_1']['num_exchanges']==[2,1]
            assert before_exchange('6')==before_exchange('7')==before_exchange('8')
            new_variants={tuple(actions[i][-1]['arguments']['new_item_ids']) for i in ('6','7','8')}
            assert len(new_variants)==3
            data['group_6_7_8'] = dict(same_prior_reference_calls=len(before_exchange('6')),
                                        distinct_new_variant_sets=len(new_variants))
            prod = db['products']['1656367028']['variants'].values()
            for light,stock in [('RGB',False),('none',True)]:
                selected=[v for v in prod if v['options']=={'switch type':'clicky','backlight':light,'size':'full size'}]
                assert len(selected)==1 and selected[0]['available']==stock
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true',help='Download absent public inputs. No credentials required.')
    args=p.parse_args()
    if args.fetch:
        for path in HASHES:
            read_data(path,download=True)
    res=results()
    print(json.dumps(res,indent=2))
    (HERE/'audit.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf-8')
