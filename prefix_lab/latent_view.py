"""Generate a standalone, local comparison. All controls select recorded runs."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
HOME=HERE/"results"/"latent"


def load(name):
    return json.loads((HOME/(name+".json")).read_bytes())


def gather():
    data={}
    train=load("train")
    for domain,t in train.items():
        methods={}
        for v in ("sets","fusion","stream","stream_fusion"):
            d=t["held"] if v=="sets" else load(f"{v}/{domain}_decisions")
            metrics=load(f"{v}/{domain}")["pooled"]
            methods[v]=dict(mode=d["mode"],top1=d["top1"],top3=d["top3"],levels={
                k:dict(coverage=x["mask"]["all_calls"],width=x["mask"]["width"],
                       fresh=x["fresh"],focus=x["focus"]["count"],accuracy=x["focus"]["top1"],
                       sampled=x["mask"]["sampled_hits"],users=x["mask"]["sampled_users"],
                       fallback=x["rank_fallback"]) for k,x in metrics.items()})
        data[domain]=dict(methods=methods,eps=load(f"epsilon/{domain}")["levels"],
                          base=t["hash_known"],transfer=t["transfer"],
                          latency=load("latency")[domain])
    nav=load("policy/navigation_example")
    data["nav"]=dict(shared=[dict(tokens=x["tokens"],name=x["tool"] or "角色指令") for x in nav["shared"]],
                     total=nav["shared_tokens"],before=nav["new_static_before"],after=nav["new_static_after"],
                     branches={k:sum(x["tokens"] for x in values) for k,values in nav["branches"].items()})
    rec=load("exec/report")["groups"]["all"]
    step=load("exec/stream/report")["groups"]["all"]
    data["proposal"]=[(label,r["name_match"],r["exact"]) for label,r in [
        ("全目录",rec["full"]),("校准集合",rec["set"]),
        ("全程首选",load("exec/top1/report")["groups"]["all"]["top1"]),
        ("低熵聚焦",rec["gated"]),("低熵单工具",rec["single"]),
        ("逐步追加 · 隐状态",step["stream"]),("逐步追加 · 融合",step["stream_fusion"])]]
    return data


PAGE="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>工具分派与前缀复用 · τ-bench</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#1a302f;background:#f5f6f2;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:44px 24px 56px}h1,h2,p{margin:0 0 12px}h1{font-size:clamp(27px,4vw,44px);letter-spacing:-.03em;line-height:1.24}h2{font-size:19px;line-height:1.45}
small,.note{color:#586c69;font-size:13px}header small{display:block;letter-spacing:.1em;color:#10695f;font-weight:700;margin-bottom:14px}
header p{color:#4c625d}article,.filters{background:#fff;padding:22px;border:1px solid #dce5de;border-radius:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
.filters{display:flex;gap:15px;flex-wrap:wrap;align-items:end;padding:15px 22px}label{color:#49635d;display:grid;gap:5px;font-size:13px;flex:1}select{padding:8px;border:1px solid #cbd9d1;background:#f8fcfa;color:#173d37;font:inherit;font-weight:600;border-radius:6px}
.row{display:grid;grid-template-columns:7em 1fr 4.8em;gap:8px;align-items:center;padding:4px 0;font-size:14px}
.row b{text-align:right}i{display:block;background:#eef2ee;border-radius:4px;height:12px}i span{display:block;height:100%;background:#11786e;border-radius:4px}.muted i span{background:#a6bdb5}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:right}td,th{padding:7px 1px;border-bottom:1px solid #eff1ed}td:first-child,th:first-child{text-align:left}th{color:#657671;font-size:13px}
.cards{display:flex;gap:12px;margin-bottom:12px;flex-wrap:wrap}.cards div{flex:1;background:#eff6f3;padding:10px 14px;border-radius:10px;min-width:105px}.cards b{display:block;font:700 24px/1.4 system-ui;color:#126656}
.note{margin:12px 0 0}.warn{padding:11px;border-left:3px solid #c58939;background:#fff8ee;font-size:14px;margin-top:12px}
input{width:100%;accent-color:#11786e}code{overflow-wrap:anywhere;font-size:13px}.branch{border-left:2px solid #7fb4a8;margin:0 0 0 12px;padding:8px 0 1px 17px}.branch div{background:#f5f6f2;margin:0 0 7px;padding:4px 8px;border-radius:5px;font-size:13px}strong{color:#10695f}a{color:#116b64}article{min-width:0}footer{color:#586c69}
@media(max-width:760px){.grid{grid-template-columns:1fr}main{padding:25px 12px}article,.filters{padding:16px}.row{font-size:13px;grid-template-columns:7em 1fr 4.5em}}
</style>
<main><header><small>τ-BENCH　 /　 QWEN3-1.7B　 /　 5 折用户隔离</small>
<h1>选对工具，能省下多少预填充？</h1><p>26,316 个历史决策 · 14,285 次工具调用。切换实验条件，区分调用时机、候选覆盖及物理缓存开销。</p></header>
<section class="filters">
<label>目标领域<select id="domain"><option value="retail">零售 · 16 个工具</option><option value="airline">航空 · 14 个工具</option></select></label>
<label>路由与前向方式<select id="model"><option value="stream">逐步追加 · 隐状态</option><option value="stream_fusion">逐步追加 · 融合</option><option value="sets">批量 · 隐状态</option><option value="fusion">批量 · 融合</option></select></label>
<label>名义边际覆盖<select id="level"><option>90</option><option>80</option></select></label>
</section>
<div class="grid" aria-live="polite">
<article><h2>01　先判断是否调用，再选择工具</h2><div id="acc"></div><p class="note">时机按全部决策计，首选与前三仅按示范中真实调用计。融合权重在训练用户内部拟合。</p><div class="warn" id="transfer"></div></article>
<article><h2>02　候选集合与低熵聚焦</h2><div id="menu"></div><p class="note">用户抽样每人随机取一次调用。全调用覆盖与名义边际覆盖衡量的对象不同。焦点提示保留改选资格。</p></article>
<article><h2>03　多留一些已缓存的工具</h2><p class="note">固定批量隐状态头，跟随上方领域与覆盖档。拖动滑块，查看低熵时允许额外保留的工具描述上限。</p>
<label>ε　<strong id="epsVal"></strong><input type="range" id="eps" min="0" max="4" step="1" value="3"></label>
<div id="expand"></div><p class="note">单槽静态目录上限 4,096 token。节省量按 ε = 0 的同档重放计算。额外工具只出现在已命中的连续前缀中。</p></article>
<article><h2>04　路由在本机实际用了多久？</h2><div id="clock"></div><p class="note">纯隐状态头测 500 次。逐步耗时含新增输入的 GPU 预填充、取向量、分类与规划，排除首步、分词、加载、静态拼接和下游生成。两种计时分别采样。</p></article>
<article><h2>05　填参实验 · 固定 114 步</h2><div id="exec"></div><p class="note">两域合计，90% 档。前五行是批量对照，末两行按历史逐步追加。每步给出完整规则并约束输出语法。工具与参数全部匹配只说明复现了示范。</p></article>
<article><h2>06　导航的三个子任务复用什么？</h2><div id="nav"></div><p class="note">座舱示例的首段为角色和四份公共工具定义。分支数字为还需追加的静态 token，已知技能，未验证路由正确性。</p></article>
</div>
<footer><a href="LATENT.md">方法、限制和复现</a>　·　<a href="results/latent/policy/navigation_example.json">查看导航原文</a>　·　<a href="results/latent/exec/report.json">配对实验记录</a></footer>
</main><script>
const D=__DATA__;
const el=id=>document.getElementById(id),pct=n=>(100*n).toFixed(2)+'%',f=(n,k=2)=>n.toFixed(k);
const cards=rows=>'<div class="cards">'+rows.map(([a,b])=>'<div><small>'+a+'</small><b>'+b+'</b></div>').join('')+'</div>';
const table=(heads,rows)=>'<table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function render(){
 const d=D[el('domain').value],m=d.methods[el('model').value],k=el('level').value,r=m.levels[k],eps=[0,128,256,512,1024][el('eps').value],e=d.eps[k][eps],b=d.eps[k]['0'];
 el('acc').innerHTML=[['调用时机',m.mode],['原词袋首选',d.base.top1,1],['当前首选',m.top1],['原词袋前三',d.base.top3,1],['当前前三',m.top3]].map(([a,n,t])=>'<div class="row '+(t?'muted':'')+'"><span>'+a+'</span><i><span style="width:'+pct(n)+'"></span></i><b>'+pct(n)+'</b></div>').join('');
 el('transfer').textContent='跨域检查　仅用另一域训练的批量隐状态头，在该域首选命中 '+pct(d.transfer.top1)+'。同域融合不能直接迁移到新目录。';
 el('menu').innerHTML=cards([['全调用覆盖',pct(r.coverage)],['平均工具数',f(r.width)],['用户抽样命中',r.sampled+'/'+r.users]])+
 '低熵 '+r.focus.toLocaleString()+' 步，首选命中 '+pct(r.accuracy)+'。平均新增静态 token 为 '+f(r.fresh,1)+'。'+(r.fallback?'<div class="warn">校准用户不足，'+r.fallback+' 步回退全目录。覆盖率包含回退带来的收益。</div>':'');
 el('epsVal').textContent=eps+' token';
 el('expand').innerHTML=cards([['新增 token',f(e.fresh,1)],['节省比例',pct(1-e.fresh/b.fresh)],['多展示工具',f(e.extra_tools,3)]])+'候选覆盖 '+pct(e.coverage)+'，每步平均多留 '+f(e.extra_tokens,1)+' 个静态 token。';
 const t=d.latency;el('clock').innerHTML=table(['计时边界','P50 / ms','P95 / ms'],[['CPU 分类头',t.head_ms],['CPU 分类加候选规划',t.head_and_plan_ms],['增量预填充',t.incremental.prefill],['增量路由合计',t.incremental.total]].map(([a,x])=>[a,f(x.p50,3),f(x.p95,3)]));
}
el('exec').innerHTML=table(['目录策略','工具名一致','名与参数一致'],D.proposal);
const n=D.nav;el('nav').innerHTML='<strong>共用 '+n.total+' token</strong>'+n.shared.slice(1).map(x=>'<div><code>'+x.name+'</code> · '+x.tokens+'</div>').join('')+'<div class="branch">'+Object.values(n.branches).map((v,i)=>'<div>'+['开始导航','增加途经点','替换途经点'][i]+'　+'+v+'</div>').join('')+'</div>开始导航切到增加途经点，新增量由 '+n.before+' 降至 '+n.after+'。';
document.querySelectorAll('select,input').forEach(x=>x.addEventListener('input',render));render();
</script></html>"""


if __name__=="__main__":
    data=json.dumps(gather(),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    (HERE/"latent.html").write_text(PAGE.replace("__DATA__",data.replace("</","<\\/")),encoding="utf8")
