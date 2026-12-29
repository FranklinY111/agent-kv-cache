from pathlib import Path
import sys,json,zipfile,xml.etree.ElementTree as ET
p,root=map(Path,sys.argv[1:]); z=zipfile.ZipFile(p);assert z.testzip() is None
def doc(q):return ET.fromstring(z.read('xl/'+q+'.xml'))
strings=[''.join(x.itertext()) for x in doc('sharedStrings').findall('{*}si')]
def sheet(n):
 t=doc(f'worksheets/sheet{n}')
 result={}
 for e in t.findall('.//{*}c'):
    v=e.findtext('{*}v');ty=e.get('t')
    if ty=='s':v=strings[int(v)]
    if ty=='inlineStr': v=''.join(e.find('{*}is').itertext())
    if v is not None:result[e.get('r')]=v
 return result
a,b,c,d=map(sheet,[1,2,3,4])
print([x.get('name') for x in doc('workbook').findall('.//{*}sheet')])
def data(q):return json.loads((root/q).read_text(encoding='utf-8-sig'))
base=data('test_data/car_bench_zh_500.json')
pred={x['id']:x for x in data('results/car_bench_zh_500_qwen3.json')['predictions']}
assert len(base)==len(pred)==500
t=6
for r,x in enumerate(base,6):
 y=pred[x['id']]
 assert a[f'F{r}']==x['input']==c[f'E{r}']==y['input']
 assert c[f'K{r}']==x['id'] and c[f'L{r}']==x['dialogue_id']
 assert a[f'J{r}']==('通过' if y['turn_pass'] else '未通过')
 assert (a[f'I{r}']=='匹配')==y['tool_match']
 gold=x['expected_tool_calls'];actual=y['predicted_tool_calls']
 for i in range(max(len(gold),len(actual))):
  assert d[f'J{t}']==x['id']
  for calls,col,params in [(gold,'D','E'),(actual,'F','G')]:
   if i<len(calls):
    assert d[col+str(t)]==calls[i]['name'],(t,calls[i])
    assert json.loads(d[params+str(t)])==calls[i]['arguments'],(t,calls[i])
  t+=1
assert t==782
totals=[float(b[k+'13']) for k in 'CDEFGHI']
print('Totals',totals,'matched calls but failed',b['E17'])
assert totals==[500,772,659,361,.722,342,.684]
assert float(b['E17'])==19
print('PASS 500 prompts, 500 tool and turn outcomes, 776 paired steps, all tool names and args, total formulas')

