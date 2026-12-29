"""生成双塔隐空间功能-前缀协同子智能体构造的离线交互可视化页面 subagent.html。

展示内容：
1. 三域（零售 / 航空 / 座舱 70 工具）功能内聚度与前缀复用全面对照；
2. 旧 partition 6 组 vs 本方案自动构造的 Subagent 树（区分共享只读前缀脊柱与专属功能核心）；
3. 真实测试折对话的逐轮路由与物理 KV Cache 命中回放器。
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from latent_subagent import (
    OUT,
    PRESETS,
    SubagentRouter,
    construct_subagents,
    lcp_ids,
)
from latent_train import DOMAINS, ROOT
from orchestrate_data import HISTORY, read


def collect_sample_traces(domain, max_episodes=5):
    """从 fold 0 独立测试折抽取典型多轮对话，逐轮记录 Subagent 路由与物理 KV 复用过程。"""
    router = SubagentRouter(domain, fold=0, preset="balanced", use_trace=True)
    with np.load(ROOT.parent / "scoped" / domain / "steps.npz") as s:
        y_all, ep_all, fold_all, names = s["y"], s["episode"], s["fold"], s["names"].tolist()
    with np.load(ROOT / "stream_fusion" / domain / "fold0.npz") as z:
        logits_all = z["tool"]

    raw_traces = [r["traj"] for p in sorted(HISTORY.glob(f"*-{domain}.json")) for r in read(p)]
    test_mask = (fold_all == 0) & (y_all >= 0)
    cand_eps = np.unique(ep_all[test_mask])

    # 挑选包含“查询 -> 写操作 -> 再次查询或切换”的多步测试对话，便于直观展示前缀复用与零切换
    scored_eps = []
    for ep in cand_eps:
        pos = np.flatnonzero((ep_all == ep) & test_mask)
        if 4 <= len(pos) <= 10:
            uniq_tools = len(set(y_all[pos].tolist()))
            has_write = any(not router.built["read_mask"][int(t)] for t in y_all[pos])
            scored_eps.append((int(has_write), uniq_tools, len(pos), int(ep)))
    scored_eps.sort(reverse=True)

    demos = []
    for _, _, _, ep in scored_eps[:max_episodes]:
        pos = np.flatnonzero((ep_all == ep) & test_mask)
        msgs = raw_traces[ep]
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        prev_agent = -1
        prev_order = []
        steps_out = []
        tot_static = tot_retained = tot_fresh = 0
        for step_no, idx in enumerate(pos):
            res = router.route_from_tool_logits(logits_all[idx], resident_agent=prev_agent)
            cur_order = res["tools"]
            # 计算逐块命中前缀的工具个数（用于前端绿色/橙色块着色）
            k_hit = 0
            while k_hit < len(prev_order) and k_hit < len(cur_order) and prev_order[k_hit] == cur_order[k_hit]:
                k_hit += 1
            truth_name = names[int(y_all[idx])]
            steps_out.append(dict(
                step=step_no + 1,
                truth=truth_name,
                top_tool=res["top_tool"],
                covered=truth_name in cur_order,
                agent_id=res["agent_id"],
                reused_resident=res["reused_resident"],
                shared_prefix=res["shared_prefix"],
                owned=res["owned"],
                tools=cur_order,
                matched_prefix_blocks=k_hit,
                static_tokens=res["static_tokens"],
                retained_tokens=res["retained_kv_tokens"],
                fresh_tokens=res["fresh_static_tokens"],
                policy=res["top_policy_section"],
            ))
            tot_static += res["static_tokens"]
            tot_retained += res["retained_kv_tokens"]
            tot_fresh += res["fresh_static_tokens"]
            prev_agent = res["agent_id"]
            prev_order = cur_order
        demos.append(dict(
            episode=ep,
            snippet=first_user[:160] + ("..." if len(first_user) > 160 else ""),
            calls=len(steps_out),
            hits=sum(1 for x in steps_out if x["covered"]),
            tot_static=tot_static,
            tot_retained=tot_retained,
            tot_fresh=tot_fresh,
            steps=steps_out,
        ))
    return demos


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>双塔隐空间 Subagent 功能-前缀协同构造</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f2;color:#142d36;font:14.5px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:28px auto 64px;padding:0 18px}
nav{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;color:#0f625c;font-weight:650;font-size:13px;letter-spacing:.03em}
nav a{color:#0f625c;text-decoration:none;border-bottom:1px solid #a7cec9}
h1{font-size:clamp(24px,3.6vw,34px);line-height:1.22;margin:10px 0 8px;letter-spacing:-.02em}
h2{font-size:18px;margin:0 0 10px}
h3{font-size:15px;margin:0 0 8px}
.lead{color:#3c5560;margin:0 0 18px;max-width:920px}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0 18px}
button.tab,select{font:inherit;padding:7px 14px;border-radius:9px;border:1px solid #c3d3d0;background:#fff;color:#16323c;cursor:pointer}
button.tab.active{background:#0f5c59;color:#fff;border-color:#0f5c59;font-weight:600}
.card{background:#fff;border:1px solid #d9e2df;border-radius:14px;padding:18px 22px;margin-bottom:18px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:16px}
.kpi{background:#f0f7f5;border:1px solid #cfe3df;border-radius:12px;padding:12px 14px}
.kpi small{display:block;color:#3d5c62;font-size:12px}
.kpi strong{font-size:22px;color:#0d534f}
.kpi span{display:block;font-size:12px;color:#4a666f;margin-top:2px}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;min-width:660px;text-align:right;font-size:13.5px}
th,td{padding:8px 10px;border-bottom:1px solid #e4ece9}
th{color:#3d5660;font-weight:650;background:#f8faf9}
td:first-child,th:first-child{text-align:left}
tr.hl{background:#eaf6f2;font-weight:600}
.agent-box{border:1px solid #dce5e2;border-radius:11px;padding:11px 13px;margin-bottom:10px;background:#fcfdfc}
.agent-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:13px}
.badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11.5px;font-weight:600}
.b-write{background:#f7ebe2;color:#994218}
.b-read{background:#e5f3ee;color:#11594f}
.b-bad{background:#fbe9e7;color:#a52c21}
.b-good{background:#e3f5ec;color:#0e6245}
.pill-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:4px}
.pill{font:12px/1.4 ui-monospace,Consolas,monospace;padding:3px 8px;border-radius:7px;border:1px solid transparent}
.p-shared{background:#e2f4ec;border-color:#9dd6be;color:#0c523b}
.p-own{background:#e8effb;border-color:#b2c8ef;color:#1d3f73}
.p-old{background:#f3f4f6;border-color:#d5d9df;color:#334155}
.p-kv-hit{background:#d7f3e3;border-color:#5bbd8a;color:#094b2d;font-weight:600}
.p-kv-new{background:#fff0df;border-color:#f0ae67;color:#8c4308}
.step-row{border-left:3px solid #0f625c;padding:8px 12px;margin:10px 0;background:#fafcfb;border-radius:0 9px 9px 0}
.step-meta{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:12.5px;color:#3d5660}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12.5px;color:#445c66;margin:6px 0 12px}
code{font:12.5px ui-monospace,Consolas,monospace}
@media(max-width:820px){.grid2,.grid3{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
  <nav>
    <span>DUAL-TOWER LATENT ORCHESTRATOR · SUBAGENT CONSTRUCTION</span>
    <div>
      <a href="tower.html">双塔前向演示</a> ·
      <a href="latent.html">隐状态门控</a> ·
      <a href="joint.html">六组委派对照</a>
    </div>
  </nav>
  <h1>双塔隐空间下的功能内聚与前缀复用 Subagent 构造</h1>
  <p class="lead">
    三阶段协同求解：<b>① 隐空间模块度功能核心划分</b>（工具键余弦 + 去偏规则条款归属 + 扇出加权读写分离）→
    <b>② 共享只读前缀脊柱提升与精确子集 DP 前缀树编译</b>（写工具 0 复制，BPE 无漂移校验）→
    <b>③ 双塔 96 维原型键原生直连路由 &amp; 驻留零切换缓存复用</b>。
  </p>

  <div class="tabs" id="domainTabs">
    <button class="tab active" data-domain="retail">τ-bench 零售 (16 工具 · 5 折)</button>
    <button class="tab" data-domain="airline">τ-bench 航空 (14 工具 · 5 折)</button>
    <button class="tab" data-domain="car">CAR-bench 座舱 (70 工具 · 700 留出任务)</button>
  </div>

  <div id="kpiRow" class="grid3"></div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px">
      <h2 style="margin:0">定量对比与消融（严格用户隔离 / 精确 Qwen 分词）</h2>
      <div id="backendWrap">
        <label for="backendSel" style="font-size:13px;color:#415963">双塔路由后端：</label>
        <select id="backendSel">
          <option value="stream_fusion">流式融合双塔 (stream_fusion)</option>
          <option value="stream">纯隐状态双塔 (stream)</option>
        </select>
      </div>
    </div>
    <div class="scroll"><table id="metricsTable"></table></div>
    <p id="ciNote" style="font-size:12.5px;color:#47606b;margin:10px 0 0"></p>
  </div>

  <div class="card" id="structureCard">
    <h2>构造结果对比：功能内聚与共享前缀树</h2>
    <div class="legend">
      <span><span class="pill p-shared">绿色块</span> 提升到公共祖先的共享只读前缀（切槽物理复用 KV）</span>
      <span><span class="pill p-own">蓝色块</span> 该 Subagent 独占的功能内聚核心工具（写工具严格 0 复制）</span>
    </div>
    <div id="structureBody" class="grid2"></div>
  </div>

  <div class="card" id="traceCard">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px">
      <h2 style="margin:0">真实测试折对话：逐轮双塔路由与物理 KV Cache 命中回放</h2>
      <div>
        <label for="traceSel" style="font-size:13px;color:#415963">测试对话：</label>
        <select id="traceSel"></select>
      </div>
    </div>
    <p id="traceSnippet" style="font-size:13px;color:#3d5560;margin:4px 0 10px"></p>
    <div class="legend">
      <span><span class="pill p-kv-hit">深绿块</span> 连续物理 KV Cache 命中复用（0 prefill）</span>
      <span><span class="pill p-kv-new">橙色块</span> 分叉后增量 prefill 的新工具块</span>
    </div>
    <div id="traceSteps"></div>
  </div>
</main>
<script>
const DATA = /*DATA*/null;
let curDomain = 'retail';
let curBackend = 'stream_fusion';
const $ = id => document.getElementById(id);
const pct = x => (100 * x).toFixed(2) + '%';
const fmt = (x, d=1) => Number(x).toFixed(d);

function render() {
  const d = DATA[curDomain];
  $('backendWrap').style.display = curDomain === 'car' ? 'none' : 'block';
  $('traceCard').style.display = curDomain === 'car' ? 'none' : 'block';

  if (curDomain !== 'car') {
    const coh = d.cohesion;
    const bk = d.backends[curBackend];
    const bal = bk.arms.subagent_balanced;
    const part = bk.arms.partition_6;
    const flat = bk.arms.subagent_flat_order;
    const proto = d.prototype_routing;
    $('kpiRow').innerHTML = `
      <div class="kpi"><small>核心隐空间工具余弦 (功能内聚)</small>
        <strong>${coh.subagent_balanced.core_intra_key_cos >= 0 ? '+' : ''}${fmt(coh.subagent_balanced.core_intra_key_cos, 3)}</strong>
        <span>旧 6 组: ${fmt(coh.partition_6.core_intra_key_cos, 3)} · 轮廓系数 ${fmt(coh.partition_6.latent_silhouette, 3)} → ${fmt(coh.subagent_balanced.latent_silhouette, 3)}</span>
      </div>
      <div class="kpi"><small>双塔 96 维原型键直连路由 q′·eₐ</small>
        <strong>${pct(proto.subagent_balanced.coverage)}</strong>
        <span>旧 6 组: ${pct(proto.partition_6.coverage)}（净提升 +${fmt((proto.subagent_balanced.coverage - proto.partition_6.coverage)*100, 2)} pp，支持开放集）</span>
      </div>
      <div class="kpi"><small>Subagent 覆盖率 / 纯前缀树 KV 节省</small>
        <strong>${pct(bal.coverage)} · 省 ${fmt(flat.fresh_per_ep - bal.fresh_per_ep, 0)} tok/段</strong>
        <span>旧 6 组覆盖 ${pct(part.coverage)} (${part.probe_hits}/${part.probe_n}) → 本方案 ${bal.probe_hits}/${bal.probe_n}</span>
      </div>`;

    const order = [
      ['partition_6', '旧 partition 6 组（互斥基线）'],
      ['scoped_auto', '上轮 scoped 自动划分'],
      ['subagent_zero_trace', '本方案 · 零样本无轨迹冷启动'],
      ['subagent_core_only', '消融 · 仅阶段 1 功能核心'],
      ['subagent_flat_order', '消融 · 同集合但共享放末尾（平铺）'],
      ['subagent_compact', '本方案 · 紧凑省 KV 档'],
      ['subagent_balanced', '本方案 · 均衡功能+前缀树（推荐）'],
      ['subagent_conformal_guard', '本方案 · 保形 90% 安全扩域'],
    ];
    let rows = `<thead><tr><th>方案</th><th>覆盖率</th><th>114 样本命中</th><th>每段新增 token</th><th>估算 prompt ms</th><th>零切换率</th><th>切换 LCP 复用</th><th>平均工具数</th></tr></thead><tbody>`;
    for (const [k, label] of order) {
      const m = bk.arms[k];
      const cls = k === 'subagent_balanced' || k === 'subagent_compact' ? ' class="hl"' : '';
      rows += `<tr${cls}><td>${label}</td><td>${pct(m.coverage)}</td><td>${m.probe_hits}/${m.probe_n}</td><td>${fmt(m.fresh_per_ep,1)}</td><td>${fmt(m.modeled_prompt_ms,2)}</td><td>${pct(m.zero_switch_rate)}</td><td>${pct(m.switch_lcp_ratio)}</td><td>${fmt(m.mean_width,2)}</td></tr>`;
    }
    rows += '</tbody>';
    $('metricsTable').innerHTML = rows;
    const ci = bk.paired_95ci;
    const fci = arr => `${arr[0]>=0?'+':''}${fmt(arr[0],2)} [${fmt(arr[1],2)}, ${fmt(arr[2],2)}]`;
    $('ciNote').innerHTML = `5,000 次用户簇配对 95% 置信区间：<b>均衡档 vs 旧 6 组</b> 覆盖率 ${fci(ci.balanced_minus_partition.coverage_pp)} pp，每段 token ${fci(ci.balanced_minus_partition.fresh_per_ep_delta)}；<b>前缀树排序 vs 平铺</b> 每段 token ${fci(ci.balanced_minus_flat_order.fresh_per_ep_delta)}（覆盖率严格相同）。`;

    // 对比结构
    const oldHtml = `<div><h3>旧 partition 6 组（无功能约束 / 无前缀共享）</h3>` +
      d.fold0.partition_6.map(g => `<div class="agent-box"><div class="agent-head"><strong>Slot ${g.id}</strong><span class="badge b-bad">扁平互斥</span></div><div class="pill-row">${g.owned.map(t => `<span class="pill p-old">${t}</span>`).join('')}</div></div>`).join('') + `</div>`;
    const newHtml = `<div><h3>本方案自动构造（Fold 0 · 均衡档 · ${d.fold0.balanced.agents.length} 个 Subagent）</h3>` +
      d.fold0.balanced.agents.map(a => `
        <div class="agent-box">
          <div class="agent-head">
            <strong>Subagent ${a.id} · ${a.top_policy_section.split('/').pop().trim()}</strong>
            <span>
              <span class="badge ${a.has_write ? 'b-write' : 'b-read'}">${a.has_write ? '写/业务核' : '只读/辅助核'}</span>
              <span class="badge b-good">key_cos ${a.core_key_cos >= 0 ? '+' : ''}${fmt(a.core_key_cos, 2)} · ${a.tokens} tok</span>
            </span>
          </div>
          <div class="pill-row">
            ${a.shared_prefix.map(t => `<span class="pill p-shared" title="共享只读前缀">${t}</span>`).join('')}
            ${a.owned.map(t => `<span class="pill p-own" title="专属功能核心">${t}</span>`).join('')}
          </div>
        </div>`).join('') + `</div>`;
    $('structureBody').className = 'grid2';
    $('structureBody').innerHTML = oldHtml + newHtml;

    // 渲染测试折对话回放
    const demos = DATA.traces[curDomain];
    $('traceSel').innerHTML = demos.map((x, idx) => `<option value="${idx}">测试对话 #${x.episode}（${x.calls} 步 · 命中 ${x.hits}/${x.calls} · 复用 ${pct(x.tot_retained/x.tot_static)}）</option>`).join('');
    renderTrace();
  } else {
    const a = d.arms;
    $('kpiRow').innerHTML = `
      <div class="kpi"><small>真实车辆业务子系统纯度（70 工具）</small>
        <strong>${pct(a.subagent_full.subsystem_purity)}（零样本 ${pct(a.subagent_zero_trace.subsystem_purity)}）</strong>
        <span>旧 scoped 70 工具: ${pct(a.scoped_car_dev.subsystem_purity)} · 读写混核 11 → 0</span>
      </div>
      <div class="kpi"><small>核心隐空间工具余弦 / 轮廓系数</small>
        <strong>+${fmt(a.subagent_full.core_intra_key_cos, 3)} / +${fmt(a.subagent_full.latent_silhouette, 3)}</strong>
        <span>旧 scoped: +${fmt(a.scoped_car_dev.core_intra_key_cos, 3)} / ${fmt(a.scoped_car_dev.latent_silhouette, 3)}</span>
      </div>
      <div class="kpi"><small>切换前缀复用率 LCP / 前缀树净省</small>
        <strong>${pct(a.subagent_full.switch_lcp_ratio)}（2.36×）</strong>
        <span>每段 ${fmt(a.subagent_full.fresh_per_ep, 1)} tok，较同集合平铺净省 ${fmt(a.subagent_flat_order.fresh_per_ep - a.subagent_full.fresh_per_ep, 1)} tok/段</span>
      </div>`;

    const order = [
      ['scoped_car_dev', '旧 scoped 70 工具（无功能约束）'],
      ['subagent_zero_trace', '本方案 · 零样本无轨迹冷启动'],
      ['subagent_core_only', '消融 · 仅阶段 1 功能核心'],
      ['subagent_flat_order', '消融 · 同集合但共享放末尾'],
      ['subagent_full', '本方案 · 70 工具完整功能+前缀树'],
    ];
    let rows = `<thead><tr><th>方案</th><th>叶数</th><th>每段新增 token</th><th>切换 LCP 复用</th><th>零切换率</th><th>核心 key_cos</th><th>轮廓系数</th><th>子系统纯度</th><th>平均工具数</th></tr></thead><tbody>`;
    for (const [k, label] of order) {
      const m = a[k];
      const cls = k === 'subagent_full' ? ' class="hl"' : '';
      rows += `<tr${cls}><td>${label}</td><td>${m.leaves}</td><td>${fmt(m.fresh_per_ep,1)}</td><td>${pct(m.switch_lcp_ratio)}</td><td>${pct(m.zero_switch_rate)}</td><td>+${fmt(m.core_intra_key_cos,3)}</td><td>${m.latent_silhouette>=0?'+':''}${fmt(m.latent_silhouette,3)}</td><td>${pct(m.subsystem_purity)}</td><td>${fmt(m.mean_width,2)}</td></tr>`;
    }
    rows += '</tbody>';
    $('metricsTable').innerHTML = rows;
    $('ciNote').textContent = `在 300 个开发任务构造、700 个留出测试任务（6,323 次调用）上回放；写工具零复制，全部通过真实 Qwen 分词边界无漂移校验。`;

    // 展示 CAR 构造出的代表性 Subagent（优先展示多工具与带共享前缀的 Subagent）
    const sortedAgents = [...d.agents].sort((x, y) => (y.shared_prefix.length + y.owned.length) - (x.shared_prefix.length + x.owned.length)).slice(0, 18);
    $('structureBody').className = 'grid2';
    $('structureBody').innerHTML = sortedAgents.map(ag => `
      <div class="agent-box">
        <div class="agent-head">
          <strong>Subagent ${ag.id} · ${ag.subsystems.join(' / ') || 'general'}</strong>
          <span class="badge ${ag.has_write ? 'b-write' : 'b-read'}">${ag.has_write ? '写/控制' : '只读/查询'}</span>
        </div>
        <div class="pill-row">
          ${ag.shared_prefix.map(t => `<span class="pill p-shared">${t}</span>`).join('')}
          ${ag.owned.map(t => `<span class="pill p-own">${t}</span>`).join('')}
        </div>
      </div>`).join('');
  }
}

function renderTrace() {
  const demos = DATA.traces[curDomain];
  const tr = demos[Number($('traceSel').value) || 0];
  $('traceSnippet').innerHTML = `<b>用户首轮：</b>${tr.snippet}<br><b>整段汇总：</b>总静态 ${tr.tot_static} tok · 物理 KV 复用 <b>${tr.tot_retained} tok (${pct(tr.tot_retained/tr.tot_static)})</b> · 实际新增 ${tr.tot_fresh} tok`;
  $('traceSteps').innerHTML = tr.steps.map(st => `
    <div class="step-row">
      <div class="step-meta">
        <span><b>Step ${st.step}</b> · 真实动作 <code>${st.truth}</code> · 双塔首选 <code>${st.top_tool}</code> ·
          <strong style="color:${st.covered?'#0c6b4e':'#a83226'}">${st.covered?'Subagent 覆盖 ✓':'漏覆盖 ✗'}</strong></span>
        <span>路由到 <b>Subagent ${st.agent_id}</b> ${st.reused_resident ? '<span class="badge b-good">零切换驻留复用</span>' : ''} ·
          KV 复用 <b>${st.retained_tokens}</b> / 新增 <b>${st.fresh_tokens}</b> tok</span>
      </div>
      <div class="pill-row">
        ${st.tools.map((t, idx) => `<span class="pill ${idx < st.matched_prefix_blocks ? 'p-kv-hit' : 'p-kv-new'}">${t}${t===st.truth?' ★':''}</span>`).join('')}
      </div>
    </div>`).join('');
}

document.querySelectorAll('#domainTabs .tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#domainTabs .tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curDomain = btn.dataset.domain;
    render();
  };
});
$('backendSel').onchange = e => { curBackend = e.target.value; render(); };
$('traceSel').onchange = renderTrace;
render();
</script>
</body>
</html>
"""


def render():
    """汇总三域评测结果与典型测试对话回放，输出独立离线页面 subagent.html。"""
    bundle = {
        "retail": read(OUT / "retail.json"),
        "airline": read(OUT / "airline.json"),
        "car": read(OUT / "car.json"),
        "traces": {d: collect_sample_traces(d) for d in DOMAINS},
    }
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    out_path = HERE / "subagent.html"
    out_path.write_text(HTML_TEMPLATE.replace("/*DATA*/null", payload), encoding="utf-8")
    print(f"已生成交互可视化页: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    render()
