"""Build a local, data-only exploration of the two separate paired experiments."""
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE/"results"
HOME=ROOT/"joint"
METHODS=("hidden","tfidf","proxy","letter")
DOMAINS=("retail","airline")
RUNS=("native_cold","native_trace","native_slots","large_trace","all_trace","all_slots")


def read(path):
    return json.loads(path.read_bytes())


def data():
    report=read(HOME/"delegate"/"report.json")["results"]
    groups={}
    rows=[]
    for domain in DOMAINS:
        source=read(HOME/"delegate"/(domain+".json"))
        steps=np.load(ROOT/"scoped"/domain/"steps.npz")
        members=groups[domain]=source["groups"]
        owner={name:g for g,names in members.items() for name in names}
        ix=np.array(source["pool"])
        folds=steps["fold"][ix]
        y=np.array([owner[t] for t in steps["names"][steps["y"][ix]]])
        for r in source["rows"]:
            f=r["fold"]
            train=(folds!=f)&(folds!=(f+1)%5)
            popular=max(members,key=lambda k:int(np.sum(train&(y==k))))
            assert popular==("A" if domain=="retail" else "C")
            rows.append(dict(domain=domain,index=r["index"],agent=r["agent"],expected=r["expected"],
                common=popular,choices={k:[a["agent"],a["final"],round(a["upper_ms"],6)]
                                for k,a in r["choices"].items()}))
    for domain,expected in report.items():
        chosen=[r for r in rows if domain in (r["domain"],"pooled")]
        for k in METHODS:
            assert sum(r["choices"][k][0]==r["agent"] for r in chosen)==expected[k]["covered"]
            assert sum(r["choices"][k][1]==r["expected"] for r in chosen)==expected[k]["correct"]
    runs={}
    for name in RUNS:
        doc=read(HOME/"runs"/name/"verified.json")
        runs[name]={}
        for phase in ("all","after_first","after_cycle"):
            if phase not in doc:
                continue
            runs[name][phase]={arm:[item["n"],item["app_ttft_ms"]["total"],item["app_wall_ms"]["total"],
                item["cache_fraction"],item["visible"],item["exact"]] for arm,item in doc[phase]["arms"].items()}
    return {"groups":groups,"rows":rows,"runs":runs}


HTML=r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>子 Agent 委派与长前缀实测</title>
<style>
*{box-sizing:border-box}body{background:#eff3f6;color:#132c43;margin:0;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:36px auto 60px;max-width:1080px;padding:0 18px}h1,h2,h3{line-height:1.35;margin:.5em 0}h1{font-size:clamp(25px,4vw,37px);letter-spacing:-.025em}h2{font-size:21px}
section{border:1px solid #d5e1ea;background:white;padding:clamp(16px,3vw,30px);border-radius:16px;margin:22px 0}
small,th,p{color:#51657a}p{margin:.55em 0}header small{letter-spacing:.12em;color:#11645e;font-weight:bold}
a{color:#086966;text-underline-offset:4px}select{background:#f4f8fa;color:inherit;font:inherit;border:1px solid #bed1dc;border-radius:7px;padding:6px 12px;max-width:100%}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:18px 0}.scroll{overflow:auto}
table{border-collapse:collapse;text-align:right;min-width:624px;width:100%;font-size:14px}td,th{padding:12px 9px;border-bottom:1px solid #e4ecef}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:600}
.key{background:#e6f5ee;color:#06564d}b{color:#056b56}.bad{color:#984215}.meta{background:#f4f7f9;padding:12px 16px;border-radius:8px;margin:14px 0;overflow-wrap:anywhere}
.bar{display:inline-block;height:6px;background:#219782;vertical-align:middle;margin-right:9px;border-radius:4px}
code{font:13px ui-monospace,monospace;overflow-wrap:anywhere}#cases td{text-align:left}#cases th{text-align:left}
</style><main>
<header><small>τ-BENCH　 /　 QWEN3-1.7B　 /　 RTX 5080 LAPTOP</small>
<h1>谁来执行，哪些前缀值得保留？</h1>
<p>两组独立测量。先看隐状态能否选中合适的子 Agent，再看规则范围对真实请求时间的影响。</p>
<a href="DELEGATION.md">委派与论文对照</a>　<a href="JOINT.md">四域缓存报告</a>　<a href="results/joint/delegate/report.json">原始统计</a></header>
<section><h2>01　上层选组后，下层能否选对函数？</h2>
<p>每域 6 个互斥组，已知需要调用。生成式使用约束解码，两个分类器各用同样的 360 条训练历史。这里只测单次委派。</p>
<div class="controls"><select aria-label="业务域" id="domain"><option value="all">两个业务域</option><option value="retail">零售</option><option value="airline">航空</option></select>
<select aria-label="按组筛选" id="group"><option value="all">全部组</option><option value="common">训练高频组</option><option value="tail">其余组</option></select><strong id="count"></strong></div>
<div class="scroll"><table><thead><tr><th>上层方法</th><th>选对组</th><th>组等权召回</th><th>下层选对函数</th><th>上层均时 / ms</th></tr></thead><tbody id="summary"></tbody></table></div>
<p id="note"></p><div class="controls"><label for="example">逐条复核</label><select id="example"></select></div>
<div id="caption" class="meta"></div>
<div class="scroll"><table id="cases"><thead><tr><th>方法</th><th>选中的组</th><th>传给下层的工具数</th><th>下层实际选名</th></tr></thead><tbody id="detail"></tbody></table></div>
<p>高频组按本折训练池决定。上层时间包含动态历史预填充与分类或解码，不含分词。实际执行工具和参数验证均未进行。</p></section>
<section><h2>02　冷启动对累计倍数有多大影响？</h2>
<p>四域交替，共 16 次提案。本组使用词法和近邻路由，与上方隐状态实验独立。95k 和 119k 为扩窗压力测试。</p>
<div class="controls"><select aria-label="缓存配置" id="run">
<option value="large_trace">95,481 · 单槽</option><option value="all_trace">119,104 · 单槽</option><option value="all_slots">119,104 · 四槽</option>
<option value="native_trace">30,470 · 单槽</option><option value="native_slots">30,470 · 四槽</option><option value="native_cold">30,470 · 逐次清槽</option>
</select><label><input id="hot" type="checkbox">去掉启动阶段</label></div>
<div class="meta" id="speed"></div>
<div class="scroll"><table><thead><tr><th>前缀范围与布局</th><th>首 token 合计 / s</th><th>完整响应合计 / s</th><th>缓存命中</th><th>工具可见</th><th>名参匹配</th></tr></thead><tbody id="timings"></tbody></table></div>
<p>单槽去掉首次请求，四槽去掉首次四域循环。倍数取两组累计时间之比。完整响应时间止于本机流式响应结束，排除外部工具和后续交互。仅投影章节为有损诊断。</p></section></main>
<script>
const d=__DATA__, el=x=>document.getElementById(x), pct=x=>(100*x).toFixed(1)+'%', sum=xs=>xs.reduce((a,b)=>a+b,0)
const methods={hidden:'隐状态选组',tfidf:'TF-IDF 选组',proxy:'生成函数名再映射',letter:'生成组 ID'}
const domains={retail:'零售',airline:'航空'}, labels={full:'全目录',tools:'只裁工具',domain:'整域',plain:'选中原文平铺',joint:'联合树',clause:'仅投影章节'}
let visible=[]
function render(){
 const g=el('group').value, domain=el('domain').value
 visible=d.rows.filter(r=>(domain=='all'||r.domain==domain)&&(g=='all'||(r.common==r.agent)==(g=='common')))
 const n=visible.length
 el('count').textContent=n+' 个历史前缀'
 const keys=[...new Set(visible.map(r=>r.domain+r.agent))]
 let hit={}
 el('summary').innerHTML=Object.entries(methods).map(([k,v])=>{
  const right=r=>r.agent===r.choices[k][0], groups=keys.map(id=>visible.filter(r=>r.domain+r.agent===id))
  hit[k]=visible.filter(right).length
  const macro=sum(groups.map(xs=>xs.filter(right).length/xs.length))/groups.length
  const correct=visible.filter(r=>r.expected===r.choices[k][1]).length
  return '<tr class="'+(k=='hidden'?'key':'')+'"><td>'+v+'</td><td><span class="bar" style="width:'+(hit[k]/n*80)+'px"></span>'+hit[k]+'/'+n+'</td><td>'+pct(macro)+'</td><td>'+correct+'/'+n+'</td><td>'+(sum(visible.map(r=>r.choices[k][2]))/n).toFixed(2)+'</td></tr>'
 }).join('')
 const diff=hit.hidden-hit.tfidf
 el('note').textContent='隐状态相对同监督文本头的命中数变化为 '+(diff>0?'+':'')+diff+'。当前筛选覆盖 '+keys.length+' 个组。'
 el('example').innerHTML=visible.map((r,i)=>'<option value="'+i+'">'+domains[r.domain]+' · '+r.index+' · 参考组 '+r.agent+'</option>').join('')
 el('example').value='0'
 detail()
}
function detail(){
 const r=visible[+el('example').value]
 el('caption').innerHTML='参考调用　<code>'+r.expected+'</code><br>参考组 '+r.agent+'　<code>'+d.groups[r.domain][r.agent].join('　')+'</code>'
 el('detail').innerHTML=Object.entries(methods).map(([k,v])=>{
  const [a,t]=r.choices[k]
  return '<tr><td>'+v+'</td><td class="'+(a==r.agent?'':'bad')+'">'+a+(a==r.agent?' ✓':' ×')+'</td><td>'+d.groups[r.domain][a].length+'</td><td class="'+(t==r.expected?'':'bad')+'"><code>'+t+(t==r.expected?' ✓':' ×')+'</code></td></tr>'
 }).join('')
}
function timing(){
 const id=el('run').value, run=d.runs[id], hot=el('hot')
 hot.disabled=id=='native_cold'
 if(hot.disabled)hot.checked=false
 const t=hot.checked?(run.after_first||run.after_cycle):run.all
 el('speed').innerHTML=t.full[0]+' 次请求　全目录相对联合树的耗时倍数　首 token <b>'+(t.full[1]/t.joint[1]).toFixed(2)+'×</b>　完整响应 <b>'+(t.full[2]/t.joint[2]).toFixed(2)+'×</b>'
 el('timings').innerHTML=Object.keys(labels).filter(k=>k in t).map(k=>{
  const [n,a,b,h,v,e]=t[k]
  return '<tr class="'+(k=='joint'?'key':'')+'"><td>'+labels[k]+'</td><td>'+(a/1000).toFixed(2)+'</td><td>'+(b/1000).toFixed(2)+'</td><td>'+pct(h)+'</td><td>'+v+'/'+n+'</td><td>'+e+'/'+n+'</td></tr>'
 }).join('')
}
el('domain').onchange=el('group').onchange=render
el('example').onchange=detail
el('run').onchange=el('hot').onchange=timing
render()
timing()
</script></html>"""


if __name__=="__main__":
    payload=json.dumps(data(),ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    (BASE/"joint.html").write_text(HTML.replace("__DATA__",payload),encoding="utf8")
