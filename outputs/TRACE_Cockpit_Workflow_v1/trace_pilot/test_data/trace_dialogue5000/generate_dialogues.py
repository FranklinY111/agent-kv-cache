"""Realize executable supervision into five Chinese dialogue variants with local Qwen3."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener


SCRIPT_DIR=Path(__file__).resolve().parent
PILOT=SCRIPT_DIR.parents[1]
HERE=Path(os.environ.get('TRACE_WORKFLOW_DATA_DIR',str(PILOT.parent/'dataset')))
HERE.mkdir(parents=True,exist_ok=True)
MODEL=Path(os.environ.get('TRACE_QWEN_MODEL',str(PILOT/'models'/'Qwen3-1.7B-Q4_K_M.gguf')))
SERVER=Path(os.environ.get('TRACE_LLAMA_SERVER','llama-server.exe' if os.name=='nt' else 'llama-server'))
SEED=20261219
PORT=int(os.environ.get('TRACE_QWEN_PORT','18191'))
GENERATION=HERE/'text_variants_v3.jsonl'
SUPERVISION=HERE/'supervision_1000.jsonl'
FINAL=HERE/'dialogues_5000.json'
SYSTEM='你是中文车载语音对话撰写员。根据用户画像、历史和监督语义，把语义片段组织成自然口语。严格保留每个标记且不增添事实、操作、数值、目的地或承诺。助手实际完成或询问的内容由提供的事实决定。'


def dump(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def read_jsonl(path):
    if not path.exists(): return []
    result=[]
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                try: result.append(json.loads(line))
                except json.JSONDecodeError: continue
    return result


def norm(text):
    return re.sub(r'[\s，。！？、：；,.!?;:“”"‘’\-]', '', text)


def literal(s):
    return json.dumps(s,ensure_ascii=False)


def alternatives(options):
    return ' | '.join(literal(s) for s in options)


USER_PREFIX_GROUPS=[['请','请帮我','帮我'],['麻烦你','麻烦一下，','劳驾，'],['能帮我','我想请你','我想让你'],['这样吧，','接下来请','对了，'],['','嗯，','好，']]
CONFIRM_PREFIX_GROUPS=[['好，'],['嗯，'],['可以，'],['没问题，'],['那就']]
USER_JOIN=['，','。','，再','，然后','，并且','，同时','，另外','，顺便','。接着','。再','，也请','，还要','，还有','，请','，最后','，接下来','，还想','，就']
USER_SUFFIX=['。','吧。','，好吗？','，可以吗？','，麻烦了。','，谢谢。','，行吗？','就行。','，辛苦了。','。谢谢！','，可以吧？','？']
ANSWER_PREFIX=['','好的，','好，','明白，','嗯，','可以，','没问题，','好的。','了解，','行，']
ANSWER_JOIN=['，','。','，另外','，同时','。另外，','，并且','，目前','。']
ANSWER_SUFFIX=['。','。','，请留意。','。']

SYNONYMS=[('查询','查一下'),('当前','现在'),('设为','调到'),('改为','改成'),('调成','设成'),('打开','开启'),('关闭','关掉'),('主副驾','主驾和副驾'),('剩余电量','还剩的电量'),('启动导航','开始导航'),('每段走','各段都走'),('查看','看一下'),('报告','告诉我'),('直接去','直接前往'),('依次导航到','按顺序导航到'),('前往','去'),('先不启动导航','暂时先别导航'),('只查询','只看一下'),('已开启','已经打开'),('已关闭','已经关掉'),('已经','已'),('均为','都是'),('两侧','主副驾两侧'),('已发送','已经发送'),('约','大约')]


def options(clauses,role):
    result={}
    alphabet='abcdefghijklmnopqrstuvwxyz' if role=='U' else 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    offset=0
    for i,clause in enumerate(clauses,1):
        variants=[clause]
        for old,new in SYNONYMS:
            if old in clause:
                altered=clause.replace(old,new,1)
                if altered not in variants: variants.append(altered)
            if len(variants)==3: break
        result[f'{role}{i}']={alphabet[offset+j]:item for j,item in enumerate(variants)}
        offset+=len(variants)
    return result


def realization_grammar(user_options,answer_options,confirmation):
    lines=['root ::= "[" ws entry0 "," ws entry1 "," ws entry2 "," ws entry3 "," ws entry4 ws "]"','ws ::= [ \\t\\r\\n]*']
    groups=CONFIRM_PREFIX_GROUPS if confirmation else USER_PREFIX_GROUPS
    for n,group in enumerate(groups):
        lines.append(f'entry{n} ::= "[\\"" up{n} user{n} "\\",\\"" answer{n} "\\"]"')
        lines.append(f'up{n} ::= '+alternatives(group))
    for role,choice_map in [('user',user_options),('answer',answer_options)]:
        for i,(key,choices) in enumerate(choice_map.items()):
            if i:
                connector=('uj' if role=='user' else 'aj')+str(i)
                # Avoid duplicate sequencing words when a protected clause already starts with one.
                original=next(iter(choices.values()))
                join=['，','。'] if original.startswith(('先','再','确认','随后','接着','然后','最后','只')) else (USER_JOIN if role=='user' else ANSWER_JOIN)
                if '后' in original[:10] and original.endswith(('拨打家人陈晨','拨打同事陈晨','拨打王萍')): join=['，','。']
                lines.append(connector+' ::= '+alternatives(join))
        for n in range(5):
            seq=[]
            for i,(key,choices) in enumerate(choice_map.items()):
                label=key.lower()+'v'+str(n); markers=list(choices)
                # Make five independent realizations meaningfully different, while leaving
                # Qwen a choice on every unconstrained lexical and connective decision.
                if len(markers)>1 and n==1: markers=markers[1:]
                elif len(markers)>1 and n==2: markers=[markers[(i+1)%len(markers)]]
                elif len(markers)>1 and n==3 and i%2==0: markers=markers[1:]
                lines.append(label+' ::= '+alternatives(markers))
                if i: seq.append(('uj' if role=='user' else 'aj')+str(i))
                seq.append(label)
            lines.append(role+str(n)+' ::= '+' '.join(seq+['us'] if role=='user' else ['ap',*seq,'as']))
    lines+=['us ::= '+alternatives(['。','，麻烦了。','，谢谢。'] if confirmation else USER_SUFFIX),
            'ap ::= '+alternatives(ANSWER_PREFIX),'as ::= '+alternatives(ANSWER_SUFFIX)]
    return '\n'.join(lines)+'\n'


def realize(text,choice_map):
    markers=re.findall(r'[a-zA-Z]',text)
    if len(markers)!=len(choice_map): return None
    selected=[]
    for marker,choices in zip(markers,choice_map.values()):
        if marker not in choices: return None
        clause=choices[marker]; selected.append(clause)
    mapping={marker:clause.rstrip('。') for marker,clause in zip(markers,selected)}
    text=re.sub(r'[a-zA-Z]',lambda m:mapping[m.group()],text)
    text=clean(text)
    text=re.sub(r'([？?！!])。',r'\1',text)
    text=text.replace('然后再','然后').replace('再再','再').replace('先先','先')
    return text if all(norm(clause) in norm(text) for clause in selected) else None


def clean(text):
    text=re.sub(r'([。？！？，、；])\1+',r'\1',text)
    text=re.sub(r'。([？，。！？])',r'\1',text)
    text=re.sub(r'([，。])再再',r'\1再',text)
    return text.strip(' \t\n，、')


def polish_user(text):
    # Repair a grammatical particle at the boundary between the generated
    # spoken prefix and a noun-led protected request clause.
    return re.sub(r'^(请帮我|帮我|麻烦你|能帮我|我想请你|我想让你|请)(?=(?:主驾|副驾|前排|两侧|两边|风量|风机|氛围灯|四扇|所有阅读灯|方向盘|遮阳帘|最终目的地|最后一站|后窗|侧窗|右后窗|左后窗))',r'\1把',text)


class LocalModel:
    def __init__(self,slots):
        self.slots=slots
        self.log=(HERE/'qwen_generation_server.log').open('a',encoding='utf-8')
        args=[str(SERVER),'-m',str(MODEL),'-ngl','99','-c',str(1536*slots),'-np',str(slots),'-b','2048','-ub','512','-fa','on','--cache-ram','0','--no-ui','--reasoning','off','--host','127.0.0.1','--port',str(PORT),'-lv','2']
        self.process=subprocess.Popen(args,stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        self.base=f'http://127.0.0.1:{PORT}'
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            try:
                with build_opener(ProxyHandler({})).open(self.base+'/health',timeout=2) as response:
                    if json.load(response).get('status')=='ok': return
            except Exception:
                if self.process.poll() is not None: break
                time.sleep(.4)
        self.close()
        raise RuntimeError('Qwen3 server could not start; check qwen_generation_server.log')

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(timeout=15)
            except subprocess.TimeoutExpired: self.process.kill()
        self.log.close()

    def request(self,prompt,rule,seed,number,temperature):
        payload={'model':'Qwen3-1.7B-Q4_K_M','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],
                 'grammar':rule,'max_tokens':max(160,number*220),'temperature':temperature,'top_p':.93,'seed':seed,
                 'chat_template_kwargs':{'enable_thinking':False},'stream':False,'cache_prompt':True}
        req=Request(self.base+'/v1/chat/completions',data=dump(payload).encode('utf-8'),headers={'Content-Type':'application/json'})
        try:
            with build_opener(ProxyHandler({})).open(req,timeout=180) as response:
                value=json.load(response)
            content=value['choices'][0]['message']['content']; parsed=json.loads(content)
            return parsed,value.get('usage',{}),content
        except HTTPError as exc:
            raise RuntimeError(f'Qwen HTTP {exc.code}: {exc.read().decode("utf-8",errors="replace")[:500]}') from exc


def generate_turn(model,row,index):
    turn=row['turns'][index]; u=options(turn['user_requirements'],'U'); a=options(turn['answer_facts'],'A')
    tokens=0; calls=0; failures=[]
    base_seed=SEED+int(row['task_id'].rsplit('-',1)[-1])*100+index*10
    confirmation=bool(turn.get('confirmation_of_previous_reply'))
    rule=realization_grammar(u,a,confirmation)
    labels='\n'.join(' / '.join(f'{marker}={phrase}' for marker,phrase in choices.items()) for choices in [*u.values(),*a.values()])
    history=row['turns'][index-1]['input'] if index else '首次请求'
    prompt=(f'模拟用户：{row["persona"]}。主题：{row["title"]}。上一轮：{history}\n{labels}\n'
            '生成5组不同的中文用户说法和助手回复。每组按顺序为每个语义片段选一种字母标记，用合理的连接词组织自然的口语句子。用户句式各不相同。助手语气简洁。输出JSON数组，每组两个字符串，不展开字母标记。')
    for attempt in range(4):
        try:
            parsed,usage,raw=model.request(prompt,rule,base_seed+attempt,5,.8 if attempt==0 else 1.0)
            calls+=1; tokens+=usage.get('completion_tokens',0)
            accepted=[]; user_seen=set()
            for user_template,assistant_template in parsed:
                user=realize(user_template,u); assistant=realize(assistant_template,a)
                if not user or not assistant or norm(user) in user_seen: continue
                user_seen.add(norm(user))
                accepted.append({'user':user,'assistant':assistant,'user_template':user_template,'assistant_template':assistant_template,
                                 'mode':'supervised_clause_realization','attempt':attempt})
            if len(accepted)==5:
                return {'task_id':row['task_id'],'turn_index':index,'variants':accepted,'model_calls':calls,'output_tokens':tokens,'supervision_signature':row['supervision_signature']}
            failures.append(f'{len(accepted)} accepted')
        except Exception as exc:
            failures.append(str(exc)[:260])
            if 'HTTP 400' in str(exc) and 'grammar' in str(exc).lower(): raise
    raise RuntimeError(f'{row["task_id"]} turn {index+1}: {failures[-3:]}')


def generation(model,rows,limit=None):
    known={(r['task_id'],r['turn_index']):r for r in read_jsonl(GENERATION)}
    selected=rows if limit is None else rows[:limit]
    work=[(row,i) for row in selected for i in range(len(row['turns']))
          if not ((row['task_id'],i) in known and known[(row['task_id'],i)]['supervision_signature']==row['supervision_signature'])]
    print(f'Qwen3 generation: already {len(known)} turns, remaining {len(work)} turns',flush=True)
    if not work: return
    start=time.monotonic(); done=0; total_tokens=0; errors=[]
    with GENERATION.open('a',encoding='utf-8',newline='\n') as stream, ThreadPoolExecutor(max_workers=model.slots) as pool:
        futures={pool.submit(generate_turn,model,row,index):(row['task_id'],index) for row,index in work}
        for future in as_completed(futures):
            try:
                item=future.result(); stream.write(dump(item)+'\n'); stream.flush(); done+=1; total_tokens+=item['output_tokens']
                if done<=5 or done%25==0:
                    elapsed=time.monotonic()-start; print(f'completed {done}/{len(work)} turns; {total_tokens} output tokens; {elapsed:.1f}s; {done/max(elapsed,1):.2f} turns/s',flush=True)
            except Exception as exc:
                errors.append((futures[future],str(exc))); print(f'ERROR {errors[-1]}',flush=True)
    if errors:
        (HERE/'generation_errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding='utf-8')
        raise RuntimeError(f'{len(errors)} turns failed; resume generation to retry')


def merge(rows, generation_path=GENERATION, final_path=FINAL, text_model='Qwen3-1.7B-Q4_K_M', stats_path=None):
    texts={(r['task_id'],r['turn_index']):r for r in read_jsonl(generation_path)}
    assert all((row['task_id'],i) in texts and texts[(row['task_id'],i)]['supervision_signature']==row['supervision_signature'] for row in rows for i in range(len(row['turns'])))
    counts=Counter(); mode_counts=Counter(); calls=0; tokens=0; destination=final_path.with_suffix('.tmp')
    with destination.open('w',encoding='utf-8',newline='\n') as stream:
        stream.write('[\n'); first=True
        for row in rows:
            variants=[texts[(row['task_id'],i)] for i in range(len(row['turns']))]
            calls+=sum(x['model_calls'] for x in variants); tokens+=sum(x['output_tokens'] for x in variants)
            for v in range(5):
                record=deepcopy(row); record['supervision_id']=row['task_id']; record['task_id']=f'{row["task_id"]}-V{v+1}'
                record['variant_id']=v+1; record['text_model']=text_model; messages=[]
                for i,turn in enumerate(record['turns']):
                    selected=variants[i]['variants'][v]; mode_counts[selected['mode']]+=1
                    turn['supervised_user']=turn['input']; turn['supervised_reply']=turn['reference_reply']; turn['input']=polish_user(selected['user']); turn['reference_reply']=selected['assistant']; turn['generation_mode']=selected['mode']
                    turn['user_template']=selected['user_template']; turn['assistant_template']=selected['assistant_template']
                    messages.append({'role':'user','content':turn['input']})
                    for position,(action,result) in enumerate(zip(turn['calls'],turn['expected_results'])):
                        call_id=f'call_{action["index"]}'
                        messages.append({'role':'assistant','content':None,'tool_calls':[{'id':call_id,'type':'function','function':{'name':action['name'],'arguments':dump(action['kwargs'])}}]})
                        messages.append({'role':'tool','tool_call_id':call_id,'name':action['name'],'content':dump({'status':'SUCCESS','result':result}),'result_ref':f'/turns/{i}/expected_results/{position}'})
                    messages.append({'role':'assistant','content':turn['reference_reply']})
                    counts['turns']+=1; counts['tool_calls']+=len(turn['calls'])
                record['messages']=messages
                record['instruction']='\n'.join(f'第{i+1}轮：{t["input"]}' for i,t in enumerate(record['turns']))
                if not first: stream.write(',\n')
                stream.write(dump(record)); first=False; counts['records']+=1
        stream.write('\n]\n')
    assert counts['records']==5*len(rows)
    destination.replace(final_path)
    with final_path.open('rb') as source:
        checksum=hashlib.file_digest(source,'sha256').hexdigest()
    stats={**counts,'unique_supervisions':len(rows),'model_requests':calls,'model_completion_tokens':tokens,'generation_modes':dict(mode_counts),'model':str(MODEL) if text_model=='Qwen3-1.7B-Q4_K_M' else text_model,'dataset_size_bytes':final_path.stat().st_size,'sha256':checksum}
    (stats_path or HERE/'dialogue_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8'); print('DONE',dump(stats),flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--slots',type=int,default=16); parser.add_argument('--limit',type=int); parser.add_argument('--merge-only',action='store_true'); args=parser.parse_args()
    rows=read_jsonl(SUPERVISION); assert len(rows)==1000
    if not args.merge_only:
        model=LocalModel(args.slots)
        try: generation(model,rows,args.limit)
        finally: model.close()
    if args.limit is None: merge(rows)


if __name__=='__main__': main()
