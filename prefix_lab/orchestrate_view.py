"""Generate an offline view from aggregate metrics and public tool names only."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "orchestration"


def load(path):
    return json.loads((ROOT / path).read_bytes())


def export():
    summary = load("summary.json")["domains"]
    conditional = load("conditional.json")
    diagnostics = load("diagnostic.json")
    ablate = load("layout_only.json")
    topology = load("topology.json")
    transfer = load("transfer.json")["directions"]
    support = load("support.json")["domains"]
    fields = {"slot_ok": "call_group_hit", "route_tokens": "kv_per_episode",
              "switches": "switches_per_episode"}
    data = {}
    for domain in ("retail", "airline"):
        s, c, check = summary[domain], conditional[domain], diagnostics[domain]
        methods = s["methods"]
        selected = methods["selected"]
        assert check["exact_path"] and check["tokens"] == selected["route_tokens"]
        assert check["decisions"] == selected["steps"] and c["conditional"]["n"] == selected["calls"]
        diff = c["selected_minus_fixed_tuned"]
        for key, metric in fields.items():
            assert math.isclose(diff[key][0], selected[metric] - methods["fixed_tuned"][metric],
                                abs_tol=1e-9)
        folds = []
        for index in range(5):
            folder = Path(domain) / f"fold_{index}"
            model, plans = load(folder / "model.json"), load(folder / "plans.json")
            winner = model["winner"]
            assert model["test_fold"] == index and model["layout"] == plans[winner.split("_")[0]]
            groups = {}
            for name, plan in plans.items():
                slots = plan["slots"]
                assert len(slots) == 6 and all(row["tokens"] <= 2560 for row in slots)
                assert sorted(t for row in slots for t in row["tools"]) == s["names"]
                groups[name] = [[row["tokens"], row["tools"]] for row in slots]
            folds.append(dict(winner=winner, beta=model["beta"], fixed=model["fixed_beta"],
                              trunk=model["layout"]["trunk"], groups=groups))
        direction = "retail_to_airline" if domain == "airline" else "airline_to_retail"
        held = topology[direction]["methods"]
        learned = transfer[direction]["results"]["all"]
        pure = ablate[domain]["methods"]
        assert pure["fixed"]["route_tokens"] == methods["fixed_tuned"]["route_tokens"]
        data[domain] = dict(episodes=selected["episodes"], steps=check["decisions"],
                            pure=[[pure[k][m] for m in (*fields.values(), "tools_per_dispatch")]
                                  for k in ("fixed","transition","joint")],
                            transfer=[learned[k]["slot_top1"] for k in ("previous","learned")],
                            cold=[held[k]["static_tokens"]["mean"] for k in ("frozen","learned","mix")],
                            few=[support[domain]["results"]["12_"+k]["tokens"]["mean"]
                                 for k in ("empirical","schema","mix")],
                            calls=selected["calls"], missing=selected["missed_call"],
                            wrong=selected["slot_wrong"], folds=folds,
                            values={m: [x[k] for k in fields.values()] for m, x in methods.items()},
                            diff=[diff[k] for k in fields],
                            rank=[c["conditional"][k] for k in ("top1", "top2")])
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    HERE.joinpath("orchestration.html").write_text(
        PAGE.replace("__DATA__", payload.replace("<", "\\u003c")), encoding="utf8")


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>τ-bench · 工具分组与路由</title>
<style>
*{box-sizing:border-box}body{background:#f7f6f1;color:#142e39;margin:0;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1080px;padding:28px 22px 50px}header,.flex{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #c9d5d4;padding-bottom:12px;font-weight:700}
h1{font-size:clamp(25px,4vw,40px);line-height:1.3;margin:22px 0 8px}h2{font-size:19px;margin:0 0 10px}p{margin:6px 0 14px}
select{font:inherit;border-radius:6px;background:white;color:inherit;padding:6px 14px;border:1px solid #aac0c1}
section{border:1px solid #dbe2df;background:white;border-radius:12px;padding:20px;margin:18px 0}
small,footer,.muted{font-size:13px;color:#526570}strong{color:#00675e}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.card{border:1px solid #dce5e2;border-radius:8px;padding:12px 14px}
.dark{background:#142e39;color:white;border:none}.dark b{display:block;font-size:26px;font-weight:650;color:#8de1ce}.dark small{color:#deebee}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{padding:9px 10px;text-align:right;border-bottom:1px solid #e1e7e6}
th{font-size:13px;color:#526570;font-weight:500}th:first-child,td:first-child{text-align:left}
tr.chosen{background:#e7f4f0;color:#005a50;font-weight:700}tr.base{background:#fff3dc;color:#794909;font-weight:650}
.cell{display:flex;align-items:center;justify-content:flex-end;gap:8px}.track{width:clamp(65px,9vw,110px);height:8px;display:block;background:#dce6e6}
i{display:block;height:100%;background:#7b959e}.base i{background:#d68b20}.chosen i{background:#007767}
.num{min-width:66px}code{display:block;font-size:12px;overflow-wrap:anywhere}
td code{color:#526570;display:inline;margin-left:10px;font-weight:400}
.legend{background:#eef4f2;padding:10px 13px;margin:12px 0;border-radius:6px}
.card small{display:block;margin-bottom:5px}.condition{border-left:5px solid #d68b20}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.track{display:none}td code{display:block;margin:0}}
@media(max-width:600px){main{padding:15px 10px 32px}section{padding:14px}.grid{grid-template-columns:1fr;gap:7px}.dark b{display:inline;font-size:20px;margin-left:12px}.dark small{margin:0}td,th{padding:7px 4px}.num{min-width:0}table{font-size:13px}}
</style></head><body><main>
<header><span>τ-bench　/　工具分组与路由</span>
<label>领域　<select id="domain"><option value="retail">零售</option><option value="airline">航空</option></select></label></header>
<h1>调过切换代价后，重新分组还有多少收益？</h1>
<p id="sample"></p>
<div class="grid" id="delta" aria-live="polite"></div>
<p class="muted">验证集选出的策略减去调参后的固定分组。括号内为按用户配对重采样的 95% 区间。入选策略可改变分组、训练损失和切换权重，差值反映三者的综合影响。</p>
<section><h2>完整路由　先判断是否调用，再选择工具组</h2>
<p>命中率按历史工具调用步计算，漏派也计错。静态 token 和切换次数按整条轨迹平均，包含误派，不含纠错。每列条形从零起算。</p>
<div class="scroll"><table><thead><tr><th>方案</th><th>首派命中 ↑</th><th>静态 token ↓</th><th>切换次数 ↓</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p id="errors" class="legend"></p>
<small>固定分组由工具定义生成。转移分组使用历史调用顺序，联合分组还考虑训练折外的工具混淆。风险训练在交叉熵上增加错派代价。只有强基准与入选策略在验证集选择切换权重。</small>
</section>
<section><h2>单独改变分组，保持路由模型和切换权重相同</h2>
<p>本表统一使用交叉熵分类器和强基准的切换权重。工具数量按实际派发次数平均，候选越多，覆盖目标也可能更容易。</p>
<div class="scroll"><table><thead><tr><th>分组依据</th><th>首派命中 ↑</th><th>静态 token ↓</th><th>切换次数 ↓</th><th>展示工具数</th></tr></thead>
<tbody id="pure"></tbody></table></div></section>
<section><h2>查看每折的六组工具</h2>
<div class="flex"><label>测试折　<select id="fold"><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option></select></label>
<label>分组　<select id="plan"><option value="selected">入选策略</option><option value="fixed">固定分组</option><option value="transition">转移分组</option><option value="joint">联合分组</option></select></label></div>
<div class="legend" id="info"></div>
<div class="grid" id="slots"></div>
<p class="muted">每组上限 2,560 token。单个物理槽首次载入完整前缀，换组只重写共享部分之后的内容。留在原组不增加静态开销。</p>
</section>
<section><h2 id="xname"></h2><p id="xhit"></p>
<p>以下按历史真实调用顺序衡量分组成本。每列均为每段静态 token，数值越小越好。此处没有漏派，不能与上面的预测路径直接比较。</p>
<div class="scroll"><table><thead><tr><th>每折目标域示范数</th><th>仅接口先验</th><th>仅源域迁移</th><th>仅目标样本</th><th>接口与样本</th><th>混合先验加可用样本</th></tr></thead><tbody id="xcost"></tbody></table></div>
<small>零示范时，接口先验为上轮冻结方案。混合先验由源域预测与接口各占一半。少样本结果取三个种子的平均。</small></section>
<section class="condition"><h2>条件实验　已知本步需要调用工具</h2>
<div id="conditional"></div><small>只回放历史工具步，跳过调用判断。前两组命中指目标工具出现在任一候选组中，只有第一组更新缓存。这组结果不能直接与完整路由比较。</small></section>
<footer>按用户划分五折，每折用三折训练、一折选策略、一折测试。使用历史对话前缀进行离线回放，当前步的预测不会改写后续对话。成本仅计静态前缀，未测任务成功率或端到端延迟。</footer>
</main><script>
const data=__DATA__;
const labels={fixed_ce:'固定分组',fixed_tuned:'强基准 · 固定分组调参',selected:'入选策略',fixed_risk:'固定分组 + 风险',transition_ce:'转移分组',transition_risk:'转移分组 + 风险',joint_ce:'联合分组',joint_risk:'联合分组 + 风险',markov:'上次工具转移概率',last_text:'仅最近用户文本'};
const el=id=>document.getElementById(id), current=()=>data[el('domain').value];
const pct=x=>(100*x).toFixed(2)+'%', count=x=>x.toLocaleString('zh-CN');
function layout(){
 const f=current().folds[+el('fold').value], mode=el('plan').value;
 const key=mode==='selected'?f.winner.split('_')[0]:mode;
 el('info').textContent='本折入选「'+labels[f.winner]+'」，切换权重 '+f.beta+'，强基准权重 '+f.fixed+'。各组共享 '+count(f.trunk)+' token。';
 el('slots').innerHTML=f.groups[key].map(([n,tools],i)=>
  '<div class="card"><strong>组 '+i+'</strong><small>'+count(n)+' token　换入 +'+count(n-f.trunk)+'</small>'+tools.map(t=>'<code>'+t+'</code>').join('')+'</div>').join('');
}
function draw(){
 const d=current(), nums=d.values;
 const name=el('domain').value==='retail'?'航空 → 零售':'零售 → 航空';
 const row=(label,values)=>'<tr><td>'+label+'</td>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 el('pure').innerHTML=d.pure.map(([hit,t,s,w],i)=>row(['接口先验','调用顺序','调用顺序与混淆'][i],[pct(hit),t.toFixed(2),s.toFixed(3),w.toFixed(2)])).join('');
 el('xname').textContent='跨域迁移　'+name;
 el('xhit').textContent='已知要调用工具、保持目标域分组不变。沿用上个工具的基准命中 '+pct(d.transfer[0])+'，只在源域训练的排序器命中 '+pct(d.transfer[1])+'。';
 const [baseline,raw,mix]=d.cold.map(v=>v.toFixed(2)),[sample,prior,both]=d.few.map(v=>v.toFixed(2));
 el('xcost').innerHTML=row('0',[baseline,raw,'—','—',mix])+row('12',['—','—',sample,prior,both]);
 el('sample').textContent=count(d.episodes)+' 条历史轨迹，'+count(d.steps)+' 个决策步，其中 '+count(d.calls)+' 步调用工具。'+(d.diff[1][2]<0?'入选策略平均使用更少的静态 token。':'静态 token 的差异区间包含零，节省效果尚不明确。');
 el('delta').innerHTML=d.diff.map(([v,lo,hi],i)=>{
  const fmt=x=>(x>0?'+':'')+(x*(i===0?100:1)).toFixed(i===2?3:2);
  return '<div class="card dark">'+['首派组命中率 · 百分点','静态 token / 轨迹','切换次数 / 轨迹'][i]+'<b>'+fmt(v)+'</b><small>95% 区间 ['+fmt(lo)+', '+fmt(hi)+']</small></div>';
 }).join('');
 const max=[1,...[1,2].map(i=>Math.max(...Object.values(nums).map(v=>v[i])))];
 el('rows').innerHTML=Object.keys(labels).map(k=>{
  const kind=k==='selected'?'chosen':k==='fixed_tuned'?'base':'';
  const cells=nums[k].map((v,i)=>'<td><div class="cell"><span class="track"><i style="width:'+100*v/max[i]+'%"></i></span><span class="num">'+(i?v.toFixed(i===1?2:3):pct(v))+'</span></div></td>').join('');
  return '<tr class="'+kind+'"><td>'+labels[k]+'<code>'+k+'</code></td>'+cells+'</tr>';
 }).join('');
 el('errors').textContent='入选策略在 '+count(d.calls)+' 个工具步中命中 '+count(d.calls-d.missing-d.wrong)+' 次，漏派 '+count(d.missing)+' 次，派错组 '+count(d.wrong)+' 次。';
 el('conditional').innerHTML='<p>入选策略的首组命中率为 <strong>'+pct(d.rank[0])+'</strong>，前两组命中率为 <strong>'+pct(d.rank[1])+'</strong>。</p>';
 layout();
}
el('domain').onchange=draw;
for(const id of ['fold','plan'])el(id).onchange=layout;
draw();
</script></body></html>"""


if __name__ == "__main__":
    export()
