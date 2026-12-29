"""Render the two scoped-prefix experiments as one offline comparison page."""
import json
from pathlib import Path
from scoped_plan import distances

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "scoped"


def load(name):
    return json.loads((ROOT / name).read_bytes())


def data():
    nav = load("nav/report.json")
    orders = load("nav/layout.json")["orders"]
    x, y = (orders["navigation-"+k] for k in ("start","replace-waypoint"))
    assert x[:-1] == y[:-1] and set(x[:-1]) == set(nav["navigation"]["shared_reads"])
    example = nav["examples"]["header"]["from_start"]["navigation-replace-waypoint"]
    before, after = example["role_first"], example["tools_dp"]
    assert before["second"] == after["second"]
    for row in (before,after):
        assert row["lcp"]+row["rewritten"]==row["second"]
    result = dict(nav=dict(shared=x[:-1], a=x[-1], b=y[-1], before=before, after=after,
                           alpha=example["tools_alpha"]["rewritten"]))
    for domain,report in load("summary.json").items():
        plans = []
        for fold in range(5):
            p = load(f"{domain}/plan{fold}.json")
            g = p["groups"]
            small = [{k:r[k] for k in ("parent","tools","tokens","common")} for r in g]
            item = dict(groups=small,owner=p["owner"],trunk=p["trunk"])
            for key in ("prefix","flat"):
                m = distances([s[key] for s in g])
                assert m[-1].tolist()==[s["tokens"] for s in g]
                assert all(m[i,i]==0 for i in range(len(g)))
                item["tree" if key=="prefix" else key] = m[:-1].tolist()
            assert len(g)==report["methods"]["full"]["leaves"][fold]
            assert all(p["owner"][name]==i for i,s in enumerate(g) for name in s["owned"])
            plans.append(item)
        methods = report["methods"]
        result[domain] = dict(plans=plans, scores=[
            {k:methods[m][k] for k in ("coverage","shown","per_episode","early_per_episode",
                                         "top1","calls","episodes","leaves","dep_cuts")}
            for m in ("prior","disjoint","full")])
    return result


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>子智能体与前缀复用</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f0;color:#183738;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1060px;margin:auto;padding:24px 20px 60px}header,.row,.between{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header,.between{justify-content:space-between}
header{border-bottom:1px solid #baccc8;padding-bottom:14px}header,b{font-weight:650}a{color:#056960}h1,h2,p{margin:8px 0 12px}h1{font-size:clamp(24px,4vw,38px);line-height:1.28}h2{font-size:21px}
section{background:white;padding:24px;border:1px solid #d8e0dd;border-radius:16px;margin-top:20px}small,.detail{font-size:13px;color:#54686a}small{display:block}code{font-size:12px;overflow-wrap:anywhere;display:block;padding:2px 0}
.dark{background:#133939;color:#faffff;border-color:#133939}.dark small{color:#c3d6d5}.kicker{font-size:13px;color:#4e7775;font-weight:700;letter-spacing:.09em}.dark .kicker{color:#87e3cf}
.flex{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:15px 0}.shared,.arm,.leaf,.parent,.root{padding:11px 14px;border-radius:9px;min-width:0}
.shared{background:#1c5351}.arm{border:1px solid #56847b}.shared code{color:#a7f4e1}
.bar{display:grid;grid-template-columns:105px 1fr 180px;gap:15px;align-items:center;margin:12px 0;font-size:14px}.bar span:last-child{text-align:right}
.track{height:16px;border-radius:4px;overflow:hidden;background:#f1a66e}.track i{background:#57cdb8;height:100%;display:block}.reuse{color:#57cdb8}.cost{color:#f1a66e}
select,button{color:inherit;font:inherit;background:white;border:1px solid #a5bab5;border-radius:7px;padding:6px 10px;cursor:pointer;max-width:100%}button:hover{background:#e7efee}
.controls{background:#f2f6f5;padding:15px;border-radius:10px;margin:12px 0}.controls .track i{background:#168274}
.root{background:#174545;color:white;margin:18px 0 10px}
.parent{margin:10px 0 10px 12px;background:#f4f7f6;border-left:3px solid #98b5b1;overflow-wrap:anywhere}
.parent .flex:has(>.leaf:only-child){grid-template-columns:1fr}
.parent .flex{margin:7px 0 0}.leaf{background:white;border:1px solid #d8e0dd}.source{border:2px solid #078373}.target{border:2px solid #bf682f}.source.target{border-style:dashed}
.common{color:#006154;font-weight:700}.label{font-size:12px;background:#dcebe7;color:#115450;padding:1px 7px;border-radius:6px;margin-left:8px}
.scroll{overflow-x:auto}table{width:100%;white-space:nowrap;border-collapse:collapse}td,th{padding:10px 12px;border-bottom:1px solid #e2e8e6;text-align:right}td:first-child,th:first-child{text-align:left}tbody tr:last-child{background:#e3f3ef}
@media(max-width:710px){main{padding:12px}section{padding:16px}.flex{grid-template-columns:1fr}.bar{grid-template-columns:1fr 1.5fr;gap:4px}.track{grid-column:1/-1;grid-row:2}.parent{margin-left:0;padding:10px}h2{font-size:18px}}
</style></head><body><main><header>工具分组与 KV 缓存 <a href="SCOPED.md">实验报告 ↗</a></header>
<section class="dark"><div class="kicker">01　座舱案例　·　已有技能目录</div>
<h1>启动导航后，替换途经点要重算多少？</h1>
<p>把两项技能都需要的查询声明放到前面，直到各自的操作出现才分叉。下图表示提示词顺序，工具实际执行顺序由任务决定。</p>
<div id="nav"></div><small><span class="reuse">■</span> 可复用前缀　<span class="cost">■</span> 要重算的后缀　单位为 token</small>
<small id="explain"></small>
</section>
<section><div class="kicker">02　τ-bench　·　从工具自动划分</div>
<div class="between"><h2>选择两个子智能体，比较前缀</h2>
<div class="row"><label>领域 <select id="domain"><option value="retail">零售</option><option value="airline">航空</option></select></label>
<label>测试折 <select id="fold"><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option></select></label></div></div>
<p>每个工具只归属一个叶节点。相邻的两个叶可以把一项共用的只读工具声明提前，保留各自的专属工具。共享声明不改变调用权限。</p>
<div class="controls"><div class="row"><label>从 <select id="a"></select></label>
<button id="swap" aria-label="交换来源和目标">交换 ⇄</button><label>到 <select id="b"></select></label>
<button id="sibling">查看共享示例</button></div>
<div id="bars" aria-live="polite"></div><small>每行总长为目标叶静态 token 数。绿色表示连续复用的 token，橙色表示要重新预填充的 token。使用完整提示词分词后逐个比较。</small></div>
<div id="root" class="root"></div><div id="tree"></div>
<small>主责叶接收路由到该工具的请求。借用叶也能看到共享声明。以上只计算同一物理槽内连续切换或后端支持共享时的静态开销。</small>
</section>
<section><div class="kicker">03　五折合计　·　仅统计含工具调用的对话</div>
<h2 id="title"></h2><p id="sample"></p><div class="scroll"><table>
<thead><tr><th>工具目录</th><th>叶数</th><th>平均展示数</th><th>目标覆盖率</th><th>每段静态 token</th></tr></thead>
<tbody id="scores"></tbody></table></div><p id="note"></p>
<small>已知需要调用工具时，目标覆盖率指所选叶中包含历史调用工具的比例。它不衡量模型最后选对工具、填对参数或完成任务的能力。上表的独立分组重新优化了布局，上方的叶标记前置对照只改变相同目录的顺序。</small>
</section>
</main><script>
const D=__DATA__, $=id=>document.getElementById(id), count=n=>n.toLocaleString('zh-CN'), pct=n=>(100*n).toFixed(2)+'%';
function bar(title,total,cost){
 return '<div class="bar"><span>'+title+'</span><div class="track"><i style="width:'+100*(total-cost)/total+'%"></i></div><span>复用 '+count(total-cost)+'　重算 '+count(cost)+'</span></div>';
}
function navigation(){
 const n=D.nav;
 $('nav').innerHTML='<div class="shared"><b>固定模板 → 四个公共查询</b>'+n.shared.map(k=>'<code>'+k+'</code>').join('')+'</div><div class="flex"><div class="arm">↳ 启动导航<code>'+n.a+'</code></div><div class="arm">↳ 替换途经点<code>'+n.b+'</code></div></div>'+
 bar('技能头在前',n.before.second,n.before.rewritten)+bar('公共工具在前',n.after.second,n.after.rewritten);
 $('explain').textContent='第二个目录保持 '+count(n.after.second)+' token，公共工具前置少算 '+(n.before.rewritten-n.after.rewritten)+' token。此例按工具名字典序也只需重算 '+n.alpha+' token。数字来自离线分词，未测时延。';
}
const source=()=>D[$('domain').value], current=()=>source().plans[+$('fold').value];
function compare(){
 const p=current(),a=+$('a').value,b=+$('b').value,g=p.groups,t=g[b].tokens;
 const first=p.flat[a][b],second=p.tree[a][b];
 const why=a===b?'同一叶，整个静态目录都能复用。':g[a].parent===g[b].parent?'两叶共享 '+g[a].common.join('、')+'，公共工具前置少算 '+(first-second)+' token。':'两叶属于不同父节点，只能沿用公共主干。';
 $('bars').innerHTML=bar('叶标记在前',t,first)+bar('公共工具在前',t,second)+'<p>'+why+'</p>';
 $('root').textContent='公共策略与模板　'+count(p.trunk)+' token　·　'+Object.keys(p.owner).length+' 个工具　·　'+g.length+' 个叶';
 const parents=[...new Set(g.map(r=>r.parent))];
 $('tree').innerHTML=parents.map(k=>{
  const ids=g.map((r,i)=>r.parent===k?i:-1).filter(i=>i>=0), c=g[ids[0]].common;
  const title='父节点 '+String.fromCharCode(65+k)+(c.length?'　共享 '+c[0]+'　<span class="label">主责叶 '+p.owner[c[0]]+'</span>':'　单叶');
  return '<div class="parent"><strong>'+title+'</strong><div class="flex">'+ids.map(i=>{
   const s=g[i], cls=(i===a?' source':'')+(i===b?' target':'');
   return '<div class="leaf'+cls+'"><b>叶 '+i+'</b>　'+count(s.tokens)+' token '+(i===a?' · 来源':'')+(i===b?' · 目标':'')+s.tools.map(t=>'<code class="'+(c.includes(t)?'common':'')+'">'+t+(p.owner[t]===i?'':' · 借用')+'</code>').join('')+'</div>';
  }).join('')+'</div></div>';
 }).join('');
}
function example(){
 const p=current(),g=p.groups;
 let a=0,b=0,max=-1;
 g.forEach((x,i)=>g.forEach((y,j)=>{let k=p.flat[i][j]-p.tree[i][j];if(k>max){max=k;a=i;b=j}}));
 $('a').value=String(a);$('b').value=String(b);compare();
}
function refresh(){
 const p=current(),s=source().scores,v=s[2],d=$('domain').value==='retail'?'零售':'航空';
 for(const field of ['a','b'])$(field).innerHTML=p.groups.map((r,i)=>'<option value="'+i+'">叶 '+i+' · 父 '+String.fromCharCode(65+r.parent)+'</option>').join('');
 $('title').textContent=d+'领域的目录覆盖和预填充';
 $('sample').textContent=count(v.episodes)+' 段含调用的对话，共 '+count(v.calls)+' 次调用。使用同一个工具预测器，具体工具首选与历史匹配的比例为 '+pct(v.top1)+'。';
 $('scores').innerHTML=s.map((m,i)=>{
  let lo=Math.min(...m.leaves),hi=Math.max(...m.leaves);
  return '<tr><td>'+['原接口先验','独立分组','允许共享的分组'][i]+'</td><td>'+lo+(hi===lo?'':'–'+hi)+'</td><td>'+m.shown.toFixed(2)+'</td><td>'+pct(m.coverage)+'</td><td>'+m.per_episode.toFixed(2)+'</td></tr>';
 }).join('');
 const gap=v.per_episode-s[1].per_episode;
 $('note').textContent='保持共享目录不变，公共声明前置平均每段少算 '+(v.early_per_episode-v.per_episode).toFixed(2)+' token。与独立优化的分组相比，允许共享的方案平均每段'+(gap>0?'多':'少')+'算 '+Math.abs(gap).toFixed(2)+' token。';
 example();
}
for(const k of ['domain','fold'])$(k).onchange=refresh;
for(const k of ['a','b'])$(k).onchange=compare;
$('swap').onclick=()=>{const a=$('a').value;$('a').value=$('b').value;$('b').value=a;compare()};
$('sibling').onclick=example;
navigation();refresh();
</script></body></html>"""


if __name__=="__main__":
    content=json.dumps(data(),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    HERE.joinpath("scoped.html").write_text(PAGE.replace("__DATA__",content.replace("<","\\u003c")),encoding="utf8")

