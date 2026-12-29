"""Render the local evidence as a standalone, offline HTML reader."""
from pathlib import Path
import json
import sys
import gzip

TEMPLATE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>一份权重，多路座舱任务</title>
<style>
*{box-sizing:border-box} body{background:#f6f5f0;color:#122b32;margin:0;font:16px/1.72 "Microsoft YaHei",sans-serif}
main{max-width:1160px;padding:36px 28px 90px;margin:auto} header{border-top:5px solid #0b6760;padding:24px 0}
label,small,.note{font-size:14px;color:#52696e} b{color:#075c55}h1{font-size:clamp(26px,4.4vw,53px);line-height:1.25;margin:10px 0}
h2{font-size:24px;margin:40px 0 6px} p{max-width:960px;margin:8px 0 16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(218px,1fr));gap:15px;margin:15px 0}
.box{background:#fff;border-top:3px solid #82aea6;padding:15px 18px}
.big{display:block;font:600 31px/1.6 system-ui;letter-spacing:-1px} .sub{color:#38565d;font-size:14px}
select{background:white;border:1px solid #99aba9;padding:9px;font:inherit;color:#143a40;margin:5px 10px 10px 0;max-width:100%}
.scroll{overflow:auto} table{border-collapse:collapse;width:100%;background:white;font-size:14px}
td,th{text-align:right;padding:9px 12px;border-bottom:1px solid #e0e7e3;white-space:nowrap;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left} th{background:#193f47;color:#fff}tr.hl{background:#e1f4eb}
details{background:white;margin:5px 0;border-left:3px solid #87a6a1;padding:9px 15px} summary{cursor:pointer}
.bad{color:#963c18}.ok{color:#08665c} .tag{font-size:13px;margin-right:10px;padding:2px 7px;background:#f1f2ed}
pre{overflow-wrap:anywhere;white-space:pre-wrap;max-height:330px;overflow:auto;background:#f6f7f5;padding:12px;font:13px/1.55 Consolas,monospace}
.bar{background:#e9efec;height:8px;margin:5px 0}.bar i{height:100%;display:block;background:#1c8075}
a{color:#0a635b} .line{padding:12px 0;border-top:1px solid #d9dfd9} .small{font-size:13px} 
</style><main><header><small>北京座舱仿真　 /　Qwen3-1.7B Q4_K_M　 /　单进程 · 6 个槽 · 每槽 8192 token</small>
<h1>一份权重，多路座舱任务</h1>
<p>Router 和 Memory 同时读取本轮指令。温控与照明分别生成参数，执行器核对参数后依次写入同一辆模拟车。聊天角色不持有工具。</p>
<div class="grid" id="kpi"></div></header>
<h2>01　偏好改变后，哪些请求需要重算？</h2>
<p>同一套 16 轮脚本替换 8 组参数，共 128 轮。选取一轮，展开请求即可查看该角色实际可见的记忆、原始输出、槽号与全部输入。系统提示包含调试时补充的相似示例。</p>
<label>实验组　<select id="mode"></select></label><label>会话　<select id="case"></select></label>
<label>轮次　<select id="turn"></select></label><section id="detail"></section>
<h2>02　相同脚本下的七组对照</h2>
<div class="scroll" id="comparison"></div>
<p class="note">严格通过要求路由、动作、回复状态、偏好和车况全部一致，聊天只查有回复。效果符合只检查本轮动作、状态码、终止及回复非空。需读历史共 40 轮。累计时间包括模型、编排和工具，按用户轮墙钟累计。后台负载有波动。</p>
<p id="paired"></p>
<p id="gate" class="box"></p>
<h2>03　原 500 段对话只切换缓存</h2>
<p>V2 检索路由和规则动作，模型从菜单复核部分参数。这里没有使用上方的新增记忆和聊天协议。每段开始清槽。对照只改变 cache_prompt。</p>
<div class="scroll" id="trace"></div><p id="flips"></p>
<details><summary>逐条查看相同输入下的不同输出</summary><div id="diff"></div></details>
<h2>04　技能和工具怎样占用上下文？</h2>
<label>实验条件　<select id="sweep"><option>固定 1 个技能头部，改变工具数</option><option>固定 5 个工具，改变技能头部数</option><option>固定 5 个工具，改变完整技能数</option></select></label>
<div class="scroll" id="catalog"></div><p class="note">每格 5 对实测中位数，只改指令尾部的温度值。超长只统计输入长度。头部已有工具名，工具数量指额外给出的完整 schema 数。</p>
<div class="scroll" id="roles"></div>
<h2>05　跨会话能保留多少公共目录？</h2>
<p>以下是 738 条 V2 存档请求的 token 前缀推演。保留公共目录时，每域一槽、不驱逐，跨会话只允许目录前缀命中。数值用于选择要实测的方案，无法直接预测用时或质量。</p>
<div class="scroll" id="policy"></div>
<p class="note">本页内嵌实验数据，断网可查看。<a href="V3.md">方法与复现</a>　<a href="../refine-logs/V3_RELATED.md">文献与边界</a></p></main>
<script>
const DATA=__PAYLOAD__;
const $=id=>document.getElementById(id), fmt=n=>Number(n.toFixed(2)).toLocaleString("zh-CN");
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function table(id,labels,rows){$(id).innerHTML='<table><thead><tr>'+labels.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr class="'+(row[0]=='按需读取'?'hl':'')+'">'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const names={demand:'按需读取',serial:'按需读取 · 串行',off:'按需读取 · 关闭缓存',no_read:'禁读历史',scoped:'本域全部历史字段',late:'全局记忆放目录后',early:'全局记忆放目录前'};
const {dialogues,trace,cat,policy,audit,changes}=DATA, {modes,pairs}=DATA.scores, d=modes.demand, tr=trace.totals;
const gain=(a,b)=>((1-b/a)*100).toFixed(1)+'%';
$('kpi').innerHTML=[['脚本 · 按需读取',d.strict+'/128','严格通过轮数'],['脚本 · 收回偏好后',audit.diagnostics.demand.post_delete_writes+' 次','16 轮缺值请求中的实际写入'],['原 500 段 · 开缓存',gain(tr.off.prompt_n,tr.on.prompt_n),'重算 token 降幅'],['原 500 段 · 答案分歧',changes.length+' 对','相同输入下的菜单选择变化']].map(([a,b,c])=>'<div class="box"><small>'+a+'</small><b class="big">'+b+'</b><div class="sub">'+c+'</div></div>').join('');
function options(id,items){$(id).innerHTML=items.map(([k,s])=>'<option value="'+k+'">'+esc(s)+'</option>').join('')}
options('mode',Object.entries(names));options('case',Object.keys(dialogues).map(k=>[k,Number(k)+1]));
function rebuild(){const prev=$('turn').value;const list=dialogues[$('case').value][$('mode').value];options('turn',list.map(t=>[t.turn,t.turn+'　'+t.user]));$('turn').value=prev||'7';detail()}
function detail(){let t=dialogues[$('case').value][$('mode').value][$('turn').value-1],s=t.score;
let str='<div class="box"><b class="'+(s.strict?'ok':'bad')+'">'+(s.strict?'严格通过':'不通过')+'</b>　实际路由 '+t.route+'　预期 '+t.expected.route+'　耗时 '+fmt(t.elapsed_ms)+' ms<br>'+esc(t.reply)+'<br><small>风量 '+t.state.fan+' 档　灯色 '+t.state.light+'　偏好 '+esc(JSON.stringify(t.preferences))+'</small></div>';
str+=t.requests.map(q=>'<details><summary>'+q.role+'　槽 '+q.slot+'　命中 '+fmt(q.cache_n)+'　重算 '+fmt(q.prompt_n)+'　输出 '+esc(q.text)+'</summary><div class="bar"><i style="width:'+100*q.cache_n/q.input_n+'%"></i></div>可读记录 '+esc(JSON.stringify(q.view))+'<pre>'+esc(DATA.prompts[q.sha256])+'</pre></details>').join('');
$('detail').innerHTML=str+'<details><summary>实际工具回执与预期动作</summary><pre>'+esc(JSON.stringify({steps:t.steps,expected:t.expected,score:t.score},null,2))+'</pre></details>'}
$('case').onchange=$('mode').onchange=rebuild;$('turn').onchange=detail;rebuild();
table('comparison',['方案','严格通过','效果符合','需读历史','重算 token','累计秒','P95 ms','每次解码忙槽数'],Object.entries(names).map(([key,name])=>{let m=modes[key];return [name,m.strict,m.effect,m.recall_ok+'/40',fmt(m.prompt_n),fmt(m.elapsed_ms/1000),fmt(m.p95_ms),m.busy_slots]}));
let p=pairs.serial_vs_demand;
$('paired').textContent='串行与并行有 '+p.same_inputs+' 轮全部请求输入一致，其中 '+p.matched+' 轮输出也相同。后者累计耗时由 '+fmt(p.left_ms/1000)+' 秒变为 '+fmt(p.right_ms/1000)+' 秒。';
table('trace',['缓存','整段严格通过','额外写入','输入','命中','重算','累计秒','P95 ms'],['off','on'].map(k=>{let m=tr[k];return [k,m.session_strict+'/500',m.extra_writes,fmt(m.input_n),fmt(m.cache_n),fmt(m.prompt_n),fmt(m.elapsed_ms/1000),fmt(m.turn_p95_ms)]}));
$('flips').textContent=trace.request_pairing.same_hash+' 对模型输入一致，其中 '+changes.length+' 对输出不同。不能将正确率差解释成缓存提高了模型能力。'+(DATA.probe?'开启缓存后分别清槽和预热，复现 '+DATA.probe.counts.repeat_flip+' 对分歧。':'');
if(DATA.gate){let {each:a,selective:b}=DATA.gate.totals;$('gate').textContent='独立补测　只在明确写入或修改偏好时启用记忆模型。调用由 '+a.memory_calls+' 次降至 '+b.memory_calls+' 次，累计时间从 '+fmt(a.elapsed_ms/1000)+' 秒变为 '+fmt(b.elapsed_ms/1000)+' 秒。'+DATA.gate.paired.same_actions+' 轮工具动作相同。两组分别有 '+a.effect+' 和 '+b.effect+' 轮效果符合。'}
$('diff').innerHTML=changes.map(x=>'<p class="line"><b>'+esc(x.case)+'　关闭时 '+esc(x.a)+'　开启时 '+esc(x.b)+'</b><br>'+esc(x.user)+'</p>').join('');
function sweep(){let n=$('sweep').selectedIndex;let rows=cat.cells.filter(c=>n===0?c.scope==='header'&&c.skills===1:n===1?c.scope==='header'&&c.tools===5:c.scope==='full').sort((a,b)=>a.tools-b.tools||a.skills-b.skills);table('catalog',['技能数','工具数','输入 token','冷 prefill ms','暖重算 token','暖 prefill ms'],rows.map(c=>[c.skills,c.tools,fmt(c.input_n),c.cold?fmt(c.cold.prompt_ms):'超长',c.warm?c.warm.prompt_n:'—',c.warm?fmt(c.warm.prompt_ms):'—']))}
$('sweep').onchange=sweep;sweep();
table('roles',['领域','技能','去重工具','头部版输入 token','完整版输入 token'],cat.profiles.map(c=>[c.role,c.skills,c.tools,fmt(c.header_prompt_n),fmt(c.full_prompt_n)]));
table('policy',['目录策略','输入 token','每段清空时重算','公共目录可保留时重算'],Object.entries(policy.totals).map(([k,m])=>[({active:'当轮技能',core2048:'常驻上限 2048 + 补充',domain:'固定本域全部'})[k],fmt(m.input_n),fmt(m.cold_prompt_n),fmt(m.warm_prompt_n)]))
</script></html>"""


def build(dest,out):
    def load(name):
        return json.loads((dest/name).read_bytes())
    payload=dict(scores=load('dialogue_summary.json'),trace=load('trace_summary.json'),
                 cat=load('catalog.json'),policy=load('policy.json'),audit=load('audit.json'),
                 changes=[],dialogues={},prompts={})
    for key,name in [('probe','flip_probe.json'),('gate','gate.json')]:
        if (dest/name).exists():
            payload[key]=load(name)
    with gzip.open(dest/'dialogues.jsonl.gz','rt',encoding='utf8') as f:
        for row in map(json.loads,f):
            for t in row['turns']:
                for q in t['requests']:
                    payload['prompts'][q['sha256']]=q.pop('prompt')
            payload['dialogues'].setdefault(row['index'],{})[row['mode']]=row['turns']
    with gzip.open(dest/'trace.jsonl.gz','rt',encoding='utf8') as f:
        rows=map(json.loads,f)
        for x,y in zip(rows,rows,strict=True):
            if x['mode']=='on':
                x,y=y,x
            for a,b in zip(x['requests'],y['requests']):
                if a['sha256']==b['sha256'] and a['text']!=b['text']:
                    payload['changes'].append(dict(case=x['case_id'],user=x['turns'][a['turn']]['user'],
                                                   a=a['text'],b=b['text']))
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    out.write_text(TEMPLATE.replace('__PAYLOAD__',data),encoding='utf8')


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
