import {icon} from "./icons.js";

const $ = id => document.getElementById(id);
function node(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}

export function download(filename, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url), 2000);
}

const sample = [
  {id:"climate",profile:"beijing",initial:{driver_c:21},calls:[
    {name:"set_climate_temperature",arguments:{temperature:23,seat_zone:"DRIVER"}},
    {name:"get_temperature_inside_car",arguments:{}}],expected_state:{driver_c:23}},
  {id:"cross-city",profile:"beijing",calls:[
    {name:"get_location_id_by_location_name",arguments:{location:"首都机场"}},
    {name:"get_routes_from_start_to_destination",arguments:{start_id:"HERE",destination_id:"sim-capital-airport"}},
    {name:"set_new_navigation",arguments:{route_ids:["sim-origin.sim-capital-airport.peak.F"]}}],
    expected_state:{navigation:{navigation_active:true,waypoint_ids:["sim-origin","sim-capital-airport"]}}}
];

async function parseFile(file) {
  if (!file) throw new Error("请先选择测试文件。");
  const text = (await file.text()).trim();
  if (file.name.toLowerCase().endsWith(".jsonl")) {
    return {cases:text.split(/\r?\n/).filter(s=>s.trim()).map((s,i)=>{
      try { return JSON.parse(s); } catch { throw new Error(`第 ${i+1} 条 JSONL 无法解析。`); }
    })};
  }
  const parsed = JSON.parse(text);
  if (Array.isArray(parsed)) return {cases:parsed};
  if (parsed && Array.isArray(parsed.cases)) return parsed;
  return {cases:[parsed]};
}

export function installTesting(api, showJson) {
  let dataset = "tools", report, stopping = false, page = 0;
  const options = [...document.querySelectorAll("[data-dataset]")];
  const pageSize = 25;
  const info = (text, error=false) => {
    $("test-feedback").textContent = text;
    $("test-feedback").dataset.tone = error ? "error" : "ok";
  };
  function render() {
    if (!report) return;
    $("test-report").hidden = false;
    const summary = $("report-summary");
    summary.replaceChildren();
    for (const [label,value] of [["执行用例",report.total],["通过",report.passed],["失败",report.failed],
      ["工具调用",report.calls],["回执比对",report.result_checks],["状态检查",report.state_checks]]) {
      const item = document.createElement("div");
      item.append(node("span",label),node("strong",value.toLocaleString("zh-CN"),label==="失败"&&value?"failure":""));
      summary.append(item);
    }
    const key = $("case-filter").value.trim().toLowerCase();
    const rows = report.cases.filter(row => (!$("failed-only").checked || !row.ok) &&
      (!key || [row.id,...row.turns.flatMap(t=>[t.input,...t.receipts.map(r=>r.tool)])].join(" ").toLowerCase().includes(key)));
    const pages = Math.max(1, Math.ceil(rows.length/pageSize));
    page = Math.max(0,Math.min(page,pages-1));
    $("prev-page").disabled = page === 0;
    $("next-page").disabled = page+1 >= pages;
    $("page-info").textContent = `${page+1} / ${pages} 页 · ${rows.length} 条`;
    const body = $("case-rows");
    body.replaceChildren();
    for (const row of rows.slice(page*pageSize,(page+1)*pageSize)) {
      const button = node("button","","log-row case-row");
      const errors = row.message || row.turns.flatMap(t=>t.errors).join(" / ");
      const calls = row.turns.flatMap(t=>t.receipts);
      const label = errors || row.turns[0]?.input || calls.map(r=>r.tool).join(" → ") || "无调用";
      button.append(node("code",String(row.id)),node("span",label),node("small",calls.length+" 次调用"),
        node("span",row.ok?"通过":"失败",row.ok?"success":"failure"),icon("arrow"));
      button.onclick = ()=>showJson(`用例 ${row.id}`,row);
      body.append(button);
    }
    if (!rows.length) body.append(node("p","无匹配用例","empty"));
  }
  options.forEach(btn=>btn.onclick=()=>{
    dataset=btn.dataset.dataset;
    options.forEach(b=>b.setAttribute("aria-pressed",b===btn));
    $("import-settings").hidden = dataset !== "custom";
    $("test-report").hidden = $("export-tests").disabled = true;
    report=null;
    info(dataset==="custom"?"每批最多 50 条。超过 1,000 条时保留失败详情和成功摘要。":"每条用例从独立初态运行，不影响当前工作台。");
  });
  $("sample-file").onclick = ()=>download("beijing-sample.json",sample);
  $("place-file").onclick = async () => {
    $("place-file").disabled = true;
    try {
      const all = [];
      let total;
      do {
        const data = await api("/api/places?limit=5000&offset=" + all.length);
        total = data.total;
        all.push(...data.places);
      } while (all.length < total);
      download("beijing-places.json", all);
      info(`已导出 ${all.length} 个地点，使用 id 作为工具的地点参数。`);
    } catch (err) { info(err.message, true); }
    finally { $("place-file").disabled = false; }
  };
  $("export-tests").onclick = ()=>download("cockpit-"+report.dataset+".json",report);
  $("case-filter").oninput = $("failed-only").onchange = ()=>{page=0;render();};
  $("prev-page").onclick = ()=>{page--;render();};
  $("next-page").onclick = ()=>{page++;render();};
  $("stop-tests").onclick = ()=>{ stopping=true; info("完成当前批次后停止。"); };
  $("run-tests").onclick = async ()=>{
    stopping=false;
    page=0;
    report=null;
    $("test-report").hidden = true;
    $("case-filter").value="";
    $("failed-only").checked=false;
    options.forEach(b=>b.disabled=true);
    $("run-tests").disabled = $("export-tests").disabled = $("profile").disabled = $("dataset-file").disabled = true;
    $("stop-tests").hidden=dataset!=="custom";
    info("正在回放工具调用…");
    try {
      if (dataset !== "custom") {
        report = await api("/api/replay",{dataset},120000);
      } else {
        const file = $("dataset-file").files[0];
        const {cases,profile} = await parseFile(file);
        if (!cases.length) throw new Error("测试文件没有用例。");
        const compact = cases.length>1000, tools = new Set();
        report = {dataset:file.name,compact,complete:false,requested:cases.length,total:0,passed:0,failed:0,
                  calls:0,turns:0,result_checks:0,state_checks:0,cases:[]};
        for (let i=0; i<cases.length && !stopping; i+=50) {
          const chunk = cases.slice(i,i+50).map((item,j)=> item && typeof item==="object" && !Array.isArray(item)
            ? {id:item.id??item.task_id??(i+j+1),...item}: item);
          const data = await api("/api/replay",{cases:chunk,profile:$("profile").value||profile,compact},180000);
          for(const key of ["total","passed","failed","calls","turns","result_checks","state_checks"]) report[key]+=data[key];
          data.tools.forEach(t=>tools.add(t));
          report.tools=[...tools].sort();
          report.cases.push(...data.cases);
          info(`已执行 ${report.total} / ${cases.length} 条 · 失败 ${report.failed} 条`);
        }
        report.complete=report.total===cases.length;
        report.ok=report.complete&&report.failed===0;
      }
      info(`${report.complete===false?"已停止":"回放完成"} · ${report.turns} 轮 · ${report.tools?.length||0} 项工具${report.compact?" · 成功用例仅保留摘要":""}`,report.failed>0);
    } catch (err) { info(err.message,true); }
    finally {
      $("stop-tests").hidden=true;
      $("run-tests").disabled = $("profile").disabled = $("dataset-file").disabled = false;
      options.forEach(b=>b.disabled=false);
      $("export-tests").disabled=!report?.total;
      if (report?.total) render();
    }
  };
}
