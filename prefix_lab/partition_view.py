"""Standalone local display. Only aggregate statistics and public tool names."""
import json
from pathlib import Path

from partition_run import read, OUT, MAIN, DOMAINS
from partition_tau import catalog, inventory, INPUT
from partition_serial import compiled, EXTRA
from partition_eval import packing


def export():
    data = {}
    history = read(OUT / "historical.json")
    for d in DOMAINS:
        folder = OUT / d / "serial"
        p = read(folder / str(MAIN) / "plans.json")
        p.update(read(folder / "ablation_plans.json"))
        p["lexical"] = read(folder / "lexical.json")
        cat = catalog(*inventory(INPUT / d))
        p["per_tool"] = compiled(cat, cat.compile(list(cat.ids.values()), MAIN-EXTRA))
        p["balanced_open"] = compiled(cat, packing(cat, MAIN-EXTRA, len(p["uncapped"]["slots"])))
        methods = ("serial", "balanced_k", "lexical", "uncapped", "balanced_open", "per_tool", "switch_only")
        def sums(raw):
            result = {}
            for m in methods:
                value = raw["methods"][m]
                assert value["sizes"] == [s["tokens"] for s in p[m]["slots"]]
                result[m] = [value["mean_tokens"], value["mean_switches"], value["switches"]]
            return result
        data[d] = dict(trunk=p["serial"]["trunk"],
            groups={m:[dict(n=s["tokens"], tools=s["tools"]) for s in p[m]["slots"]] for m in methods},
            reference=dict(n=len(read(OUT / d / "events.json")), values=sums(read(folder / "checks.json"))))
        for model in ("gpt-4o", "sonnet-35-new"):
            item = history[model+"-"+d]
            data[d][model] = dict(n=item["trajectories"], values=sums(item))
    body = PAGE.replace("PAYLOAD", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    Path(__file__).with_name("partition_tau.html").write_text(body, encoding="utf8")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>τ-bench · Agent 目录实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f6f1;color:#142e39;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1080px;margin:auto;padding:36px 24px 64px}h1{font-size:clamp(27px,4vw,44px);line-height:1.25;letter-spacing:-1px;margin:14px 0}
p{margin:5px 0 16px}small,.muted{color:#526570}strong{color:#00675e}header{display:flex;justify-content:space-between;align-items:center;gap:8px;border-bottom:1px solid #c9d5d4;padding-bottom:13px;font-weight:700}
a{color:#00675e}section{background:#fff;padding:22px;border:1px solid #dbe2df;border-radius:12px;margin:18px 0}
.flex{display:flex;align-items:center;gap:18px;flex-wrap:wrap}label{font-size:14px;display:grid;gap:5px;flex:1;min-width:160px}
select{font:inherit;border-radius:6px;border:1px solid #aac0c1;padding:8px;background:white;color:inherit}input{accent-color:#007565;width:100%}
h2{font-size:19px;margin:0 0 10px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #e1e7e6;padding:10px 8px}th{font-size:13px;color:#63717b;font-weight:500}
th:first-child,td:first-child{text-align:left}button{cursor:pointer;color:#00665c;text-underline-offset:4px;text-decoration:underline;background:none;font:inherit;border:none;padding:0}
tr.selected{background:#e7f4f0}tr.selected button{font-weight:700}.track{display:flex;min-width:130px;max-width:240px;height:11px}i{background:#007767}b{background:#e7a343}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(285px,100%),1fr));gap:12px}.slot{padding:12px 14px;border-radius:8px;border:1px solid #dce5e2}
code{display:block;font-size:13px;overflow-wrap:anywhere}.slot strong{display:block;margin-bottom:6px}.kv{background:#142e39;color:white;border-radius:7px;padding:10px 16px;margin:10px 0 14px}
#note{margin-top:12px;font-weight:550}.legend{display:inline-block;width:10px;height:10px;margin:0 4px 0 8px}footer{font-size:13px;color:#526570}
</style>
<main>
<header><span>τ-bench　/　工具目录与 KV 缓存</span><a href="PARTITION_TAU.md">方法与复现 ↗</a></header>
<h1>工具分成几组，才值得切换？</h1>
<p class="muted">一个物理槽，每个逻辑组最多 2,560 个静态 token。每次切换保留相同的策略前缀，只重写后面的工具目录。</p>
<section><div class="flex">
<label>任务领域<select id="domain"><option value="retail">零售</option><option value="airline">航空</option></select></label>
<label>调用顺序来源<select id="source"><option value="gpt-4o">GPT-4o 历史调用</option><option value="sonnet-35-new">Claude 3.5 Sonnet 历史调用</option><option value="reference">官方参考动作</option></select></label>
<label><span>每次切换折算 <strong id="price"></strong> token</span><input type="range" id="weight" min="0" max="2048" step="16" value="512"></label></div>
<div id="note" aria-live="polite"></div><small>滑块只为已有方案重新计分。分数 = 每段静态预填充 + 每段切换数 × 切换代价。512 是实验偏好，不代表硬件实测。</small>
</section>
<section><h2>七个固定布局 <small id="sample"></small></h2>
<p><i class="legend"></i>静态预填充 <b class="legend"></b>切换代价　<span class="muted">点击方案名查看下方分组</span></p>
<div class="scroll"><table><thead><tr><th>方案</th><th>组数</th><th>token / 段</th><th>切换总数</th><th>代价构成</th><th>分数 ↓</th></tr></thead><tbody id="rows"></tbody></table></div>
</section>
<section><h2 id="title"></h2><div id="trunk" class="kv"></div><div class="grid" id="slots"></div></section>
<footer>历史轨迹与参考动作都用同一套 Qwen3 分词器离线计量。真实硬件仅复测参考动作中的六组自动与六组均衡布局，未评估任务完成率。空动作段按零计算。<a href="results/partition/historical.json">历史回放记录</a> · <a href="results/partition/serial_probe/report.json">实机计数</a></footer>
</main><script>
const data=PAYLOAD;
const labels={serial:'自动划分 · 至多六组',balanced_k:'长度均衡 · 六组',lexical:'词集聚类 · 六组',uncapped:'自动划分 · 放开组数',balanced_open:'长度均衡 · 放开组数后匹配',per_tool:'每个工具单独一组',switch_only:'仅优化切换次数'};
const el=x=>document.getElementById(x);
let choice='serial';
function draw(){
 const d=data[el('domain').value], s=d[el('source').value], w=+el('weight').value;
 const score=k=>s.values[k][0]+s.values[k][1]*w;
 const keys=Object.keys(labels).sort((a,b)=>score(a)-score(b)),best=keys[0],max=score(keys.at(-1));
 el('price').textContent=w;
 el('note').textContent='当前样本中折算分数最低的是「'+labels[best]+'」，每段 '+score(best).toFixed(1)+'。';
 el('sample').textContent=' / '+s.n+' 段';
 el('rows').replaceChildren();
 for(const k of keys){
  const r=document.createElement('tr'),a=s.values[k];
  r.className=k===choice?'selected':'';
  r.innerHTML='<td><button>'+labels[k]+'</button></td><td>'+d.groups[k].length+'</td><td>'+a[0].toFixed(1)+'</td><td>'+a[2]+'</td><td><span class="track"><i style="width:'+100*a[0]/max+'%"></i><b style="width:'+100*a[1]*w/max+'%"></b></span></td><td>'+score(k).toFixed(1)+'</td>';
  r.querySelector('button').onclick=()=>{choice=k;draw()};
  el('rows').append(r);
 }
 el('title').textContent=labels[choice]+'的工具目录';
 el('trunk').textContent='所有组共享相同开头　'+d.trunk+' token　／　组内显示完整长度及换入时需重算的部分';
 el('slots').replaceChildren();
 d.groups[choice].forEach((g,i)=>{
  const box=document.createElement('div');box.className='slot';
  const head=document.createElement('strong');head.textContent='组 '+i+'　'+g.n+' token　换入 +'+(g.n-d.trunk);box.append(head);
  for(const t of g.tools){const c=document.createElement('code');c.textContent=t;box.append(c)}
  el('slots').append(box);
 });
}
for(const key of ['source','domain','weight'])el(key).oninput=draw;
draw();
</script></html>"""


if __name__ == "__main__":
    export()
