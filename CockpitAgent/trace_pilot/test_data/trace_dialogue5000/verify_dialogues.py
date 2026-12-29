"""Check complete JSON dialogue datasets against their shared executable supervision."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from generate_dialogues import HERE, SUPERVISION, read_jsonl, norm


def records(path):
    with path.open(encoding='utf-8') as stream:
        assert stream.readline().strip()=='['
        for line in stream:
            text=line.strip()
            if text==']':
                assert not stream.read().strip()
                return
            assert text.startswith('{')
            yield json.loads(text.removesuffix(','))
    raise AssertionError(f'Unclosed JSON array {path}')


def numbers(text):
    return Counter(re.findall(r'\d+(?:\.\d+)?',text))


def check(path, supervision, allow_partial=False):
    count=Counter(); ids=set(); variants=defaultdict(set); conversations=defaultdict(set)
    skills=set(); tools=set(); personas=set(); turn_distribution=Counter(); examples=[]
    for row in records(path):
        rid=row['task_id']; sid=row['supervision_id']; source=supervision[sid]; variant=row['variant_id']
        assert rid not in ids and 1<=variant<=5 and variant not in variants[sid]
        ids.add(rid); variants[sid].add(variant); count['records']+=1
        assert row['supervision_signature']==source['supervision_signature']
        for field in ('context_init_config','initial_state','expected_final_state','actions','skills','persona','persona_source_task_id','task_type','profile'):
            assert row[field]==source[field],(rid,field)
        assert len(row['turns'])==len(source['turns'])
        cursor=0; user_sequence=[]
        for index,(turn,reference) in enumerate(zip(row['turns'],source['turns'])):
            assert len(turn['calls'])>=2 and turn['calls']==reference['calls'] and turn['expected_results']==reference['expected_results']
            for field in ('goal_state','expected_state','user_requirements','answer_facts','skills'):
                assert turn[field]==reference[field],(rid,index,field)
            assert turn['supervised_user']==reference['input'] and turn['supervised_reply']==reference['reference_reply']
            assert turn['input'].strip() and turn['reference_reply'].strip()
            assert numbers(turn['input'])==numbers(reference['input']),(rid,index,'user numbers')
            assert numbers(turn['reference_reply'])==numbers(reference['reference_reply']),(rid,index,'assistant numbers')
            assert row['messages'][cursor]=={'role':'user','content':turn['input']}
            cursor+=1; user_sequence.append(norm(turn['input'])); count['user_turns']+=1
            for position,(action,result) in enumerate(zip(turn['calls'],turn['expected_results'])):
                call=row['messages'][cursor]; receipt=row['messages'][cursor+1]
                assert call['role']=='assistant' and len(call['tool_calls'])==1
                actual=call['tool_calls'][0]
                assert actual['function']['name']==action['name'] and json.loads(actual['function']['arguments'])==action['kwargs']
                assert receipt['role']=='tool' and receipt['tool_call_id']==actual['id'] and receipt['name']==action['name']
                assert json.loads(receipt['content'])=={'status':'SUCCESS','result':result}
                assert receipt['result_ref']==f'/turns/{index}/expected_results/{position}'
                tools.add(action['name']); cursor+=2; count['tool_calls']+=1
            assert row['messages'][cursor]=={'role':'assistant','content':turn['reference_reply']}
            cursor+=1
        assert cursor==len(row['messages'])
        signature=tuple(user_sequence); assert signature not in conversations[sid],(rid,'duplicate dialogue')
        conversations[sid].add(signature); skills.update(row['skills']); personas.add(row['persona_source_task_id']); turn_distribution[len(row['turns'])]+=1
        if len(examples)<3 and variant==1:
            examples.append({'task_id':rid,'title':row['title'],'turns':[{'user':t['input'],'assistant':t['reference_reply'],'tool_count':len(t['calls'])} for t in row['turns']]})
    assert set(variants)<=set(supervision) and all(len(v)==5 for v in variants.values())
    if not allow_partial:
        assert set(variants)==set(supervision)
    assert count['records']==5*len(variants)
    assert count['user_turns']==5*sum(len(supervision[key]['turns']) for key in variants)
    assert count['tool_calls']==5*sum(len(t['calls']) for key in variants for t in supervision[key]['turns'])
    with path.open('rb') as stream: checksum=hashlib.file_digest(stream,'sha256').hexdigest()
    report={**count,'supervisions':len(variants),'trace_skills':len(skills),'tools':len(tools),'official_personas':len(personas),'turn_distribution':dict(turn_distribution),'min_tools_per_user_turn':min(len(t['calls']) for r in supervision.values() for t in r['turns']),'sha256':checksum,'size_bytes':path.stat().st_size,'examples':examples,'verified':True}
    path.with_suffix('.verified.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(path.name,json.dumps({k:v for k,v in report.items() if k!='examples'},ensure_ascii=False),flush=True)
    return conversations


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('datasets',nargs='+',type=Path); parser.add_argument('--allow-partial',action='store_true'); args=parser.parse_args()
    supervision={row['task_id']:row for row in read_jsonl(SUPERVISION)}; assert len(supervision)==1000
    all_dialogues=[check(path,supervision,args.allow_partial) for path in args.datasets]
    if len(all_dialogues)==2:
        shared=set(all_dialogues[0])&set(all_dialogues[1]); overlap=sum(len(all_dialogues[0][key]&all_dialogues[1][key]) for key in shared)
        print('Exact normalized user-dialogue overlap between datasets:',overlap,flush=True)
        (HERE/'paired_dataset_overlap.json').write_text(json.dumps({'same_supervision_count':len(shared),'complete_user_dialogue_overlap':overlap},ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
