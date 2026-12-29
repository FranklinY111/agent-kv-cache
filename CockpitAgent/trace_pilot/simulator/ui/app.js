import {drawIcon, icon} from "./icons.js";
import {installTesting, download} from "./testing.js";
import {BeijingMap} from "./map.js";

const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("zh-CN");
const fmt = (value) => value == null ? "—" : number.format(value);
const duration = (value) => value == null ? "—" : `${Math.round(value)} ms`;
const prettify = (value) => JSON.stringify(value, null, 2);
const MEDIA_DESCRIPTION = "仅模拟播放状态，进度随导航行驶时间推进";
const VIEW_TITLES = {
  overview: ["仿真工作台", ""], navigation: ["导航地图", ""], vehicle: ["车辆控制", ""],
  media: ["媒体曲库", MEDIA_DESCRIPTION],
  tools: ["工具调试", ""], testing: ["测试集", "按参考调用验证回执和车况，不计模型准确率"],
  experiment: ["前缀实验", "比较相同请求在不同策略下的输入复用量与首 Token 延迟"],
};
const DOMAINS = {context: ["calendar", "blue", "日历与通讯"], charging: ["bolt", "aqua", "补能"],
  media: ["music", "blue", "媒体"],
  vehicle: ["sliders", "violet", "车控"], navigation: ["route", "blue", "导航"], weather: ["cloud", "violet", "天气"]};
const CACHE_PATH = {full: "全量计算", public_restore: "公共快照", dialog_resident: "会话内复用"};
const NAV_READS = new Set(["get_location_id_by_location_name", "search_poi_at_location", "search_poi_along_the_route",
  "get_routes_from_start_to_destination", "convert_route_distance_and_time", "get_current_navigation_state"]);
let bootstrap, mapData, session, result, view, busy = false, comparison = 0, focused, placeResults = [], routes = [], selected;
let toastTimer, media;

function el(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

function button(text, callback, options = {}) {
  const item = el("button", options.className || "button glass");
  item.type = "button";
  if (options.glyph) item.append(icon(options.glyph));
  item.append(el("span", "", text));
  if (options.pressed != null) item.setAttribute("aria-pressed", options.pressed);
  item.addEventListener("click", callback);
  return item;
}

function showToast(message, tone = "ok") {
  clearTimeout(toastTimer);
  const toast = $("toast");
  toast.textContent = message;
  toast.dataset.tone = tone;
  toast.hidden = false;
  toastTimer = setTimeout(() => { toast.hidden = true; }, 3100);
}

function feedback(id, message, tone = "ok") {
  $(id).textContent = message;
  $(id).dataset.tone = tone;
}

let connecting = false, checking = false, retryTimer, mapRetry, lastReady = 0;

function connection(ready, hint = "") {
  $("connection").dataset.state = ready ? "ready" : "error";
  $("connection").querySelector("span").textContent = ready ? "本地已连接" : "正在重连";
  $("offline").hidden = ready;
  $("offline-message").textContent = hint || "本地仿真服务已断开。请双击“启动仿真平台.cmd”，恢复后会自动重连。";
  if (ready) {
    lastReady = Date.now();
    clearTimeout(retryTimer);
  } else {
    clearTimeout(retryTimer);
    retryTimer = setTimeout(connect, 3500);
  }
}

async function api(path, body, timeout = 15000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(path, {signal: controller.signal, cache: "no-store",
      ...(body == null ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)})});
    const value = await response.json();
    if (!response.ok) {
      const err = new Error(value.message || `请求返回 HTTP ${response.status}`);
      err.code = value.error;
      if (err.code === "unknown_session" && !connecting) connection(false, "会话已过期，正在恢复场景。未自动重做上次操作。");
      throw err;
    }
    return value;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("请求超时，请先核对调用记录，避免重复操作。");
    if (error instanceof TypeError) {
      connection(false);
      throw new Error("本地服务暂时不可用，正在重新连接。");
    }
    throw error;
  } finally { clearTimeout(timer); }
}

function navState() { return session?.state.navigation; }

function selectOptions(element, entries) {
  element.replaceChildren(...entries.map(([value, text]) => {
    const option = el("option", "", text);
    option.value = value;
    return option;
  }));
}

function changeView(name, updateAddress = true) {
  view = Object.hasOwn(VIEW_TITLES, name) ? name : "overview";
  if (updateAddress) history.replaceState(null, "", `#${view}`);
  $("workspace").dataset.workspace = view;
  $("page-title").textContent = VIEW_TITLES[view][0];
  $("page-description").textContent = VIEW_TITLES[view][1];
  for (const tab of document.querySelectorAll("[data-view]")) tab.setAttribute("aria-pressed", tab.dataset.view === view);
  $("map-panel").hidden = !["overview", "navigation"].includes(view);
  $("task-panel").hidden = view !== "overview";
  $("work-grid").hidden = !["overview","navigation","vehicle","media"].includes(view);
  $("telemetry").hidden = !["overview","navigation"].includes(view);
  $("log-panel").hidden = $("work-grid").hidden;
  $("scene-select").hidden = view !== "overview";
  $("reset").hidden = $("work-grid").hidden;
  $("run").hidden = $("step").hidden = view !== "overview";
  $("tools-panel").hidden = view !== "tools";
  $("testing-panel").hidden = view !== "testing";
  if (view === "tools" && bootstrap && !activeTool) openCatalog();
  if (view === "experiment" && session && !result && !$("compare").disabled) loadComparison();
  $("navigation-panel").hidden = view !== "navigation";
  $("car-panel").hidden = view !== "vehicle";
  $("vehicle-panel").hidden = view !== "vehicle";
  $("player-panel").hidden = $("library-panel").hidden = view !== "media" || !media || !session;
  if (view === "media" && session) media?.render(session.state);
  $("experiment-panel").hidden = view !== "experiment";
  renderMap(true);
  if (updateAddress) window.scrollTo(0, 0);
}

const map = new BeijingMap($("map"), (id) => {
  choosePlace(id);
  if (view !== "navigation") changeView("navigation");
});

function renderMap(fit = false) {
  if (!session || !mapData) return;
  const nav = navState();
  const showPreview = !nav?.routes?.length && (view==="overview" || (!focused && !session.manual.length && !session.steps.length));
  const actual = showPreview ? session.preview : nav;
  rememberPlaces();
  const preview = view === "navigation" && selected ? selected : null;
  const exploring = view === "navigation" && focused && !preview && !nav.navigation_active;
  if (exploring && fit && mapData.places[focused]) map.focusPlace(mapData.places[focused].point);
  const path = preview ? [preview] : actual.routes;
  const waypointIds = preview ? [preview.start_id, preview.destination_id] : actual.waypoint_ids;
  map.setScene({routes: path, waypointIds, position: nav.position, traffic: session.state.traffic,
    focused: view === "navigation" ? focused : null, places: view === "navigation" ? placeResults.map((place) => place.location_id) : []}, fit && !exploring);
  const status = preview ? "候选路线" : nav.navigation_active ? "导航进行中" : nav.completed ? "已抵达" : "行程预览";
  $("route-card").hidden = path.length === 0;
  $("route-status").textContent = status;
  const remaining = nav.navigation_active || nav.completed;
  $("route-distance").textContent = path.length ? (preview?.distance_km ?? (remaining ? nav.remaining_m / 1000 : actual.distance_km)).toFixed(2) : "—";
  const minutes = preview?.minutes ?? (remaining ? nav.remaining_minutes : Math.ceil((actual.duration_s || 0) / 60));
  $("route-time").textContent = path.length ? fmt(minutes) : "—";
  $("route-name").textContent = waypointIds?.length ? waypointIds.map((id) => mapData.places[id]?.name || id).join(" → ") : "请选择目的地";
  $("route-name").title = $("route-name").textContent;
  $("traffic").dataset.peak = session.state.traffic === "peak";
  $("traffic").querySelector("span").textContent = session.state.traffic === "peak" ? "晚高峰" : "畅通";
}

function showStep(item, planned) {
  $("receipt-title").textContent = planned.title;
  const content = $("receipt-content");
  content.replaceChildren(el("p", "trace-prompt", planned.user));
  if (!item) content.append(el("p", "result-summary", "步骤待执行。"));
  else {
    content.append(el("p", "result-summary", item.summary));
    for (const call of item.calls) {
      const details = el("details", "trace");
      details.append(el("summary", "", `${call.label} · ${call.ok ? "成功" : "失败"}`), el("pre", "", prettify(call)));
      content.append(details);
    }
  }
  $("receipt-dialog").showModal();
}

function renderTask() {
  const {steps, scenario, complete, failed} = session;
  $("task-progress").textContent = `${steps.filter((step) => step.ok).length} / ${scenario.stages.length} 步完成`;
  $("progress").replaceChildren(...scenario.stages.map((_, i) => el("span", steps[i]?.ok ? "done" : "")));
  $("task-instruction").textContent = complete || failed ? steps.at(-1).summary : scenario.stages[steps.length].user;
  $("scenario").disabled = $("reset").disabled = busy;
  $("run").querySelector("span").textContent = busy ? "执行中…" : complete || failed ? "重新运行" : "运行场景";
  $("run").disabled = busy;
  $("step").disabled = busy || complete || failed;
  $("timeline").replaceChildren(...scenario.stages.map((stage, index) => {
    const item = steps[index], [glyph, color, domain] = DOMAINS[stage.domain];
    const row = el("button", "step-row");
    row.type = "button";
    row.dataset.status = item ? (item.ok ? "done" : "failed") : steps.length === index ? "next" : "pending";
    const indicator = el("span", `step-icon ${color}`);
    if (item) indicator.append(icon(item.ok ? "check" : "close"));
    else indicator.textContent = index + 1;
    const text = el("span", "step-copy");
    text.append(el("strong", "", stage.title), el("span", "", item ? `${item.calls.length} 次工具调用 · ${item.summary}` : domain));
    const check = el("span", "step-check");
    check.append(icon("arrow"));
    row.append(indicator, text, el("span", "step-meta", item ? (item.ok ? "完成" : "失败") : steps.length === index ? "待执行" : ""), check);
    row.addEventListener("click", () => showStep(item, stage));
    const li = el("li");
    li.append(row);
    return li;
  }));
}

async function perform(operation, feedbackId) {
  if (busy || !session) return;
  busy = true;
  renderTask();
  try {
    await operation();
  } catch (error) {
    if (session) $("scenario").value = session.scenario.id;
    if (feedbackId) feedback(feedbackId, error.message, "error");
    else showToast(error.message, "error");
  } finally {
    busy = false;
    renderAll();
  }
}

async function tool(name, args = {}) {
  const value = await api("/api/tool", {session: session.id, tool: name, arguments: args});
  session = value.session;
  if (!value.receipt.ok) throw new Error(value.receipt.message);
  return value.receipt.result;
}

function storage(key, value) {
  try {
    if (value === undefined) return sessionStorage.getItem(key);
    sessionStorage.setItem(key, value);
  } catch { return null; }
}

async function create(id, restore = false) {
  const saved = restore && storage("cockpit.session");
  let loaded;
  if (saved) {
    try { loaded = await api("/api/state", {session: saved}); }
    catch (err) {
      if (err.code !== "unknown_session") throw err;
      showToast("旧会话已结束，已恢复所选场景的初态。");
    }
  }
  session = loaded || await api("/api/session", {scenario: id});
  id = session.scenario.id;
  storage("cockpit.session", session.id);
  storage("cockpit.scene", id);
  activeTool = null;
  focused = null; selected = null; routes = []; placeResults = [];
  $("scenario").value = id;
  $("experiment-scenario").value = id;
  feedback("nav-feedback", "");
  feedback("car-feedback", "");
  media?.reset(bootstrap.media_library);
  $("player-panel").hidden = $("library-panel").hidden = view !== "media" || !media;
  renderAll(true);
  if (view === "tools") openCatalog();
  if (view === "experiment" && !result) loadComparison();
}

function choosePlace(id) {
  focused = id; selected = null; routes = [];
  if (!placeResults.some((place) => place.location_id === id)) placeResults = [mapData.places[id]];
  renderNavigation();
  if (mapData.places[id]) map.focusPlace(mapData.places[id].point);
  renderMap();
}

function placeLabel(place) {
  const bits = [];
  if (mapData?.categories[place.category]) bits.push(mapData.categories[place.category]);
  if (place.distance_km != null) bits.push(`${place.distance_km.toFixed(2)} km`);
  if (place.open === true && place.detour_from_route_time) bits.push("绕行 " + place.detour_from_route_time.minutes + " 分钟");
  if (place.open === false) bits.push("已打烊");
  return bits.join(" · ") || mapData.categories[place.category] || "地点";
}

function navRow(label, detail, pressed, onClick) {
  const entry = el("button", "nav-result");
  entry.type = "button";
  entry.setAttribute("aria-pressed", pressed);
  entry.append(el("span", "", label), el("small", "", detail));
  entry.addEventListener("click", onClick);
  return entry;
}

async function computeRoutes() {
  if (!focused) throw new Error("请先选择一个目的地。");
  routes = (await tool("get_routes_from_start_to_destination", {start_id: "HERE", destination_id: focused})).routes;
  selected = routes[0];
  if (!selected) throw new Error("当前位置与目的地相同，或该地点没有可用路线。");
  renderMap(true);
  feedback("nav-feedback", `已计算 ${routes.length} 条路线。`);
}

async function segment(start, destination) {
  const result = await tool("get_routes_from_start_to_destination", {start_id: start, destination_id: destination});
  if (!result.routes.length) throw new Error("未找到可连接这两个地点的路线。");
  return result.routes[0].route_id;
}

async function editRoute(action, id) {
  const nav = navState(), ids = nav.waypoint_ids;
  const destination = ids.at(-1), before = ids.at(-2);
  if (action === "add") {
    const left = await segment(before, focused), right = await segment(focused, destination);
    await tool("navigation_add_one_waypoint", {waypoint_id_to_add: focused, waypoint_id_before_new_waypoint: before,
      waypoint_id_after_new_waypoint: destination, route_id_leading_to_new_waypoint: left, route_id_leading_away_from_new_waypoint: right});
  } else if (action === "destination") {
    const segmentId = await segment(before, focused);
    await tool("navigation_replace_final_destination", {new_destination_id: focused, route_id_leading_to_new_destination: segmentId});
  } else if (action === "drop-end") {
    await tool("navigation_delete_destination", {destination_id_to_delete: destination});
  } else {
    const index = ids.indexOf(id);
    if (action === "remove") {
      const bridge = await segment(ids[index-1], ids[index+1]);
      await tool("navigation_delete_waypoint", {waypoint_id_to_delete: id, route_id_without_waypoint: bridge});
    } else {
      const left = await segment(ids[index-1], focused), right = await segment(focused, ids[index+1]);
      await tool("navigation_replace_one_waypoint", {waypoint_id_to_replace: id, new_waypoint_id: focused,
        route_id_leading_to_new_waypoint: left, route_id_leading_away_from_new_waypoint: right});
    }
  }
  selected = null; routes = [];
  renderMap(true);
  feedback("nav-feedback", "已更新当前行程。");
}

function renderNavigation() {
  if (!session) return;
  const nav = navState();
  $("origin-name").textContent = "当前位置 · " + session.state.location_name;
  $("place-results").replaceChildren(...placeResults.map((place) => navRow(place.name, placeLabel(place),
    place.location_id === focused, () => choosePlace(place.location_id))));
  $("route-options").replaceChildren(...routes.map((route) => navRow(route.name_via && route.name_via!==route.label ? route.label+" · "+route.name_via : route.label, `${route.distance_km.toFixed(2)} km · ${route.minutes} 分钟`,
    route.route_id === selected?.route_id, () => { selected = route; renderNavigation(); renderMap(true); })));
  const container = $("route-tools");
  container.replaceChildren();
  if (focused) {
    container.append(button("计算路线", () => perform(computeRoutes, "nav-feedback"), {glyph: "route"}));
    if (!nav.navigation_active && !session.steps.length && focused!==session.state.location) {
      container.append(button("设为起点", () => perform(async ()=>{
        session = await api("/api/origin", {session:session.id,location_id:focused});
        routes=[]; selected=null; focused=null; placeResults=[];
        $("place-query").value="";
        renderMap(true);
        feedback("nav-feedback", "起点已更新，请选择目的地。");
      }, "nav-feedback"), {glyph:"pin"}));
    }
    if (nav.navigation_active && !nav.waypoint_ids.includes(focused)) {
      container.append(button("加为途经点", () => perform(() => editRoute("add"), "nav-feedback")),
        button("设为终点", () => perform(() => editRoute("destination"), "nav-feedback")));
    }
  }
  if (selected && !nav.navigation_active) {
    container.append(button("启动导航", () => perform(async () => {
      await tool("set_new_navigation", {route_ids: [selected.route_id]});
      selected = null; routes = [];
      renderMap(true);
      feedback("nav-feedback", "模拟导航已启动。");
    }, "nav-feedback"), {className: "button primary", glyph: "play"}));
  }
  if (!nav.navigation_active) return;
  container.append(button("推进 500 m", () => perform(async () => {
    const result = await tool("sim_advance_navigation", {meters: 500});
    selected = null;
    feedback("nav-feedback", result.completed ? "已抵达最终目的地。" : `已推进 ${fmt(result.advanced_m)} m，电量 ${result.soc_pct.toFixed(1)}%。`);
  }, "nav-feedback"), {className: "button primary", glyph: "navigation"}));
  container.append(button("删除终点", () => perform(() => editRoute("drop-end"), "nav-feedback")));
  container.append(button("结束导航", () => perform(async () => {
    await tool("delete_current_navigation");
    selected = null; routes = []; focused=null; placeResults=[];
    feedback("nav-feedback", "已结束模拟导航。");
  }, "nav-feedback")));
  for (const waypoint of nav.waypoints.slice(1, -1)) {
    container.append(el("span", "nav-caption", waypoint.name),
      button("移除", () => perform(() => editRoute("remove", waypoint.location_id), "nav-feedback"), {glyph: "close"}));
    if (focused && !nav.waypoint_ids.includes(focused)) {
      container.append(button("替换", () => perform(() => editRoute("replace", waypoint.location_id), "nav-feedback")));
    }
  }
}

function carWrite(name, args) {
  return perform(async () => {
    await tool(name, args);
    feedback("car-feedback", `${bootstrap.catalog.find((item) => item.name === name).label}已执行。`);
  }, "car-feedback");
}

function control(label, glyph, ...actions) {
  const row = el("div", "control-row"), title = el("span", "control-label"), buttons = el("div", "control-buttons");
  title.append(icon(glyph), el("span", "", label));
  buttons.append(...actions);
  row.append(title, buttons);
  return row;
}

function temperatureControl(name, zone, value) {
  const set = (temperature) => carWrite("set_climate_temperature", {seat_zone: zone, temperature});
  const minus = button("−", () => set(value - 0.5));
  minus.disabled = value <= 16;
  minus.setAttribute("aria-label", `${name}降低`);
  const plus = button("+", () => set(value + 0.5));
  plus.disabled = value >= 28;
  plus.setAttribute("aria-label", `${name}升高`);
  return control(name, "thermo", minus, el("span", "temp-value", `${value}°C`), plus);
}

function toggle(label, toolName, args, on) {
  return button(label, () => carWrite(toolName, args), {pressed: on});
}

function renderVehicle() {
  const car = session.state;
  $("vehicle-place").textContent = car.location_name;
  $("car-soc").textContent = `${car.soc.toFixed(1).replace(/\.0$/, "")}%`;
  $("car-temperature").textContent = `${car.driver_c}°C`;
  $("car-weather").textContent = car.weather_label;
  $("footer-car").textContent = `仿真时间  ${car.clock.replace("T"," ")}   ·   ${car.location_name}`;
  $("soc").textContent = $("car-soc").textContent;
  $("soc-bar").style.width = car.soc + "%";
  $("range").textContent = `${Math.round(car.soc*4)} km`;
  $("temp").textContent = `${car.driver_c} °C`;
  $("weather").textContent = car.weather_label;
  const window = (pct) => toggle(`${pct}%`, "open_close_window", {window: "ALL", percentage: pct}, Object.values(car.windows).every((value) => value === pct));
  $("car-controls").replaceChildren(
    temperatureControl("主驾温度", "DRIVER", car.driver_c), temperatureControl("副驾温度", "PASSENGER", car.passenger_c),
    control("空调与风量", "fan", toggle(car.ac_on ? "空调开" : "空调关", "set_air_conditioning", {on: !car.ac_on}, car.ac_on),
      ...[0, 1, 2, 3, 4, 5].map((level) => toggle(`${level} 档`, "set_fan_speed", {level}, car.fan_level === level))),
    control("全车车窗开度", "window", window(0), window(25), window(100)),
    control("前挡风玻璃", "thermo", toggle(car.defrost.FRONT ? "除霜开" : "除霜关", "set_window_defrost",
      {defrost_window: "FRONT", on: !car.defrost.FRONT}, car.defrost.FRONT)),
    control("车外灯光", "light", toggle("近光", "set_head_lights_low_beams", {on: !car.low_beam}, car.low_beam),
      toggle("远光", "set_head_lights_high_beams", {on: !car.high_beam}, car.high_beam),
      toggle("雾灯", "set_fog_lights", {on: !car.fog_lights}, car.fog_lights)),
    control("主驾座椅加热", "seats", ...[0, 1, 2, 3].map((level) => toggle(`${level} 档`, "set_seat_heating",
      {seat_zone: "DRIVER", level}, car.seat_heat.DRIVER === level))),
    control("氛围灯", "light", ...[["青", "CYAN"], ["蓝", "BLUE"], ["紫", "PURPLE"], ["关", "NONE"]].map(([label, color]) =>
      toggle(label, "set_ambient_lights", {on: color !== "NONE", lightcolor: color}, car.ambient.color === color))),
  );
}

function showJson(title, value) {
  $("receipt-title").textContent = title;
  $("receipt-content").replaceChildren(el("pre", "", prettify(value)));
  $("receipt-dialog").showModal();
}

function trace() {
  return [...session.steps.flatMap(step => step.calls), ...session.manual].sort((a,b)=> b.sequence - a.sequence);
}

function renderLog() {
  const log = trace();
  $("log-count").textContent = log.length;
  $("export-log").disabled = !log.length;
  const content = $("log-rows");
  content.replaceChildren();
  if (!log.length) {
    const empty = el("div", "empty");
    empty.append(icon("terminal"), el("span", "", "运行场景或手动调用工具后，可在这里查看参数与回执。"));
    content.append(empty);
    return;
  }
  for (const item of log) {
    const row = el("button", "log-row");
    row.append(el("span","serial",String(item.sequence).padStart(2,"0")),el("strong","",item.label),
      el("code","",item.tool),el("span",item.ok ? "success":"failure",item.ok?"成功":"失败"),icon("arrow"));
    row.onclick = ()=>showJson(item.label, item);
    content.append(row);
  }
}

function renderAll(fit = false) {
  if (!session) return;
  renderTask(); renderNavigation(); renderVehicle(); renderMap(fit); renderLog();
  if (view === "media") media?.render(session.state);
}

function stat(label, value, hint) {
  const item = el("div", "experiment-stat");
  item.append(el("span", "", label), el("strong", "", value));
  if (hint) item.append(el("small", "", hint));
  return item;
}

function renderComparison(value) {
  const {baseline, candidate, policy_label: strategy, unit, mode} = value;
  const live = mode === "llama.cpp", rate = `${(candidate.cache_ratio * 100).toFixed(1)}%`;
  const base = Math.max(baseline.input_n, candidate.input_n);
  const chart = $("chart");
  chart.replaceChildren();
  for (const [label, row] of [["无复用", baseline], [strategy, candidate]]) {
    const entry = el("div", "chart-row"), rail = el("div", "chart-rail");
    rail.title = `新计算 ${fmt(row.prefill_n)} · 复用 ${fmt(row.cached_n)} ${unit}`;
    const fresh = el("span", "chart-new"), reused = el("span", "chart-reused");
    fresh.style.width = `${row.prefill_n / base * 100}%`;
    reused.style.width = `${row.cached_n / base * 100}%`;
    rail.append(fresh, reused);
    entry.append(el("span", "", label), rail, el("span", "", fmt(row.prefill_n)));
    chart.append(entry);
  }
  const key = el("div", "chart-key");
  for (const [label, kind] of [[`新计算 · ${unit}`, "chart-new"], ["复用前缀", "chart-reused"]]) {
    const item = el("span"); item.append(el("i", kind), el("span", "", label)); key.append(item);
  }
  chart.append(key);
  const stats = [stat("前缀命中率", rate, "按输入长度加权"), stat("同输入规划请求", `${candidate.requests} / ${baseline.requests}`, "两组输入逐条一致")];
  if (live) {
    stats.push(stat("首 Token 延迟中位数", duration(candidate.ttft_median_ms), `基线 ${duration(baseline.ttft_median_ms)}`),
      stat("新计算预填充总时间", duration(candidate.prefill_ms), `基线 ${duration(baseline.prefill_ms)}`),
      stat("公共快照准备 / 恢复", duration(value.snapshot_setup_ms), `恢复合计 ${duration(candidate.restore_ms)}`),
      stat("模型选择一致", `${value.output_match} / ${candidate.requests}`, "基线与复用逐请求对照"));
  }
  $("experiment-metrics").replaceChildren(...stats);
  const names = Object.fromEntries(value.scenarios.map(({id, title}) => [id, title]));
  const labels = Object.fromEntries(bootstrap.catalog.map(({name, label}) => [name, label]));
  $("request-rows").replaceChildren(...value.candidate_requests.map((row) => {
    const tr = el("tr");
    for (const cell of [`${names[row.scenario]} · ${row.index + 1}`, labels[row.tool], CACHE_PATH[row.cache_path],
      fmt(row.input_n), fmt(row.cached_n), fmt(row.prefill_n), duration(row.ttft_ms)]) tr.append(el("td", "", cell));
    return tr;
  }));
  const sceneNames = value.scenarios.map((scenario) => scenario.title).join(" + ");
  $("experiment-subtitle").textContent = `${sceneNames} · ${live ? "本机 Qwen3 实测" : `离线前缀记账 · ${unit}`}`;
}

async function loadComparison({scenario = $("experiment-scenario").value, mode = $("measurement").value} = {}) {
  const run = ++comparison;
  $("compare").disabled = true;
  $("export").disabled = true;
  feedback("experiment-feedback", mode === "live" ? "正在运行两组本机推理请求…" : "正在生成相同的规划请求序列…");
  try {
    const value = await api("/api/compare", {scenario, policy: $("policy").value || "both", mode}, mode === "live" ? 300000 : 30000);
    if (run !== comparison) return;
    result = value;
    renderComparison(value);
    feedback("experiment-feedback", mode === "offline" ? "离线记账展示可复用输入长度。首 Token 延迟由本机 Qwen3 实测提供。" : "预设轨迹实测完成。首 Token 延迟包含槽擦除与恢复，公共快照准备单列。");
  } catch (error) {
    if (run === comparison) feedback("experiment-feedback", error.message, "error");
  } finally {
    if (run === comparison) { $("compare").disabled = false; $("export").disabled = !result; }
  }
}

let activeTool;
const categories = {vehicle:"车辆控制",media:"媒体曲库",navigation:"导航地图",charging:"电量与补能",communication:"通讯与日历",weather:"天气",planning:"规划与偏好"};

function openCatalog() {
  const first = bootstrap.catalog.find((item) => item.name === "get_charging_specs_and_status");
  activeTool = first.name;
  $("tool-filter").value = "";
  $("tool-category").value = "";
  renderCatalog(); showTool(first);
}

function renderCatalog(filter = "") {
  const text = filter.trim().toLowerCase();
  const category = $("tool-category").value;
  const matches = bootstrap.catalog.filter((item) => (!category || item.category === category) &&
    `${item.name} ${item.label} ${categories[item.category]}`.toLowerCase().includes(text));
  if (matches.length && !matches.some(item => item.name === activeTool)) {
    activeTool = matches[0].name; showTool(matches[0]);
  }
  $("tool-list").replaceChildren(...matches.map((item) => {
    const choice = el("button", "", item.label);
    choice.type = "button";
    choice.append(el("small", "", item.name));
    choice.setAttribute("aria-pressed", item.name === activeTool);
    choice.addEventListener("click", () => { activeTool = item.name; showTool(item); renderCatalog(filter); });
    return choice;
  }));
  if (!matches.length) $("tool-list").append(el("p", "inline-feedback", "未找到匹配的工具。"));
}

function showTool(item) {
  const container = $("tool-detail");
  const schema = el("details", "trace");
  schema.append(el("summary", "", "参数定义"), el("pre", "", prettify(item.parameters)));
  const argumentsInput = el("textarea");
  argumentsInput.setAttribute("aria-label", "工具参数 JSON");
  const example = item.example;
  argumentsInput.value = prettify(example.calls.at(-1).arguments);
  const receipt = el("pre", "", "回执将显示在这里。");
  const tryCase = button("独立试跑", async () => {
    try {
      tryCase.disabled = true;
      const calls = [...example.calls.slice(0,-1), {name:item.name,arguments:JSON.parse(argumentsInput.value)}];
      const report = await api("/api/replay", {cases:[{...example,calls}]});
      receipt.textContent = prettify(report.cases[0].turns[0]?.receipts.at(-1) || report.cases[0]);
    } catch (err) { receipt.textContent = err.message; }
    finally { tryCase.disabled = false; }
  });
  const invoke = button("在当前场景执行", async () => {
    try {
      const args = JSON.parse(argumentsInput.value);
      invoke.disabled = true;
      const reply = await api("/api/tool", {session: session.id, tool: item.name, arguments: args});
      session = reply.session;
      receipt.textContent = prettify(reply.receipt);
      if (item.category === "navigation" && !NAV_READS.has(item.name)) { selected = null; routes = []; }
      renderAll();
    } catch (error) {
      receipt.textContent = error.message;
    } finally { invoke.disabled = false; }
  }, {className: "button primary", glyph: "play"});
  const actions = el("div", "test-bar"); actions.append(invoke,tryCase);
  const badge = item.registered ? "CAR-bench" : item.benchmark ? "燃油扩展" : "本地扩展";
  const note = el("p", "tool-desc", "独立试跑使用全新车况" +
    (example.calls.length > 1 ? "，先执行" + example.calls.slice(0,-1).map(c => bootstrap.catalog.find(t=>t.name===c.name).label).join("、") : "") +
    (example.initial.weather ? "，天气设为小雨" : "") + "。");
  container.replaceChildren(el("small", "tool-badge", badge + "  /  " + categories[item.category]), el("h2","",item.label),
    el("code","",item.name),el("p","tool-desc",item.description),schema,
    el("h3","","调用参数"),argumentsInput,actions,note,el("h3","","执行回执"),receipt);
  container.scrollTop = 0;
}

async function loadMap() {
  clearTimeout(mapRetry);
  try {
    mapData = await api("/api/map");
    map.load(mapData);
    rememberPlaces();
    selectOptions($("poi-type"), Object.entries(mapData.categories).filter(([key])=>key !== "all"));
    $("poi-type").value = "charging_stations";
    $("place-count").textContent = `北京 · ${fmt(mapData.place_count)} 个地点`;
    $("map-failure").hidden = true;
    renderMap(true);
  } catch {
    $("map-failure").hidden = false;
    mapRetry = setTimeout(loadMap, 5000);
  }
}

function rememberPlaces() {
  if (mapData) for (const place of [...placeResults,...(navState()?.waypoints || [])]) mapData.places[place.location_id] = place;
}

async function connect() {
  if (connecting) return;
  connecting = true;
  clearTimeout(retryTimer);
  try {
    bootstrap = await api("/api/bootstrap");
    // Older running processes can serve this HTML but do not expose the media module.
    if (bootstrap.media_library && !media) {
      const {installMedia} = await import("./media.js");
      media = installMedia({tool, perform, showToast, showJson, selectOptions, el});
    }
    if (!bootstrap.media_library) media = null;
    VIEW_TITLES.media[1] = media ? MEDIA_DESCRIPTION : "当前后台仍是旧版。请双击“启动仿真平台.cmd”打开新版曲库。";
    const scenes = bootstrap.scenarios.map(({id, title}) => [id, title]);
    selectOptions($("scenario"), scenes);
    selectOptions($("experiment-scenario"), scenes);
    const groups = Object.entries(categories).filter(([key]) => media || key !== "media");
    selectOptions($("tool-category"), [["",`全部 · ${bootstrap.catalog.length} 项工具`], ...groups.map(([key,label])=>[key, label+" · "+bootstrap.catalog.filter(t=>t.category===key).length])]);
    selectOptions($("policy"), Object.entries(bootstrap.policies).filter(([id]) => id !== "none"));
    $("policy").value = "both";
    $("measurement").querySelector('[value="live"]').disabled = !bootstrap.model_available;
    const mediaCount = bootstrap.catalog.filter(item => item.category === "media").length;
    document.querySelector('[data-dataset="media"]').hidden = !media;
    $("tool-count").textContent = `${bootstrap.catalog.length} 项` + (mediaCount ? ` · 含 ${mediaCount} 项媒体工具` : "");
    const localCount = bootstrap.catalog.length - bootstrap.benchmark_tool_count;
    VIEW_TITLES.tools[1] = `${bootstrap.registered_tool_count} 项 CAR-bench 注册工具 · 1 项燃油查询 · ${localCount} 项本地扩展`;
    $("page-description").textContent = VIEW_TITLES[view][1];
    $("profile").querySelector('[value="car_bench"]').disabled = !bootstrap.native_available;
    $("profile").querySelector('[value="car_bench_media"]').disabled = !media || !bootstrap.native_available;
    const saved = storage("cockpit.scene");
    await create(scenes.some(([key]) => key === saved) ? saved : "meeting", true);
    connection(true);
    loadMap();
  } catch (error) {
    connection(false);
  } finally { connecting = false; }
}

async function checkConnection() {
  if (checking || connecting || document.hidden) return;
  checking = true;
  try {
    const health = await api("/api/health",null,4500);
    if (health.service !== "cockpit-simulator-v2") throw new Error("版本不匹配");
    if (!lastReady || !$("offline").hidden) await connect();
    else if (session && !busy) {
      const savedId = session.id;
      const current = await api("/api/state",{session:savedId});
      if (!busy && session.id === savedId && current.sequence !== session.sequence) {
        session = current; renderAll();
      }
    }
  } catch { connection(false); }
  finally { checking = false; }
}

for (const element of document.querySelectorAll("[data-icon]")) drawIcon(element, element.dataset.icon);
for (const tab of document.querySelectorAll("[data-view]")) tab.addEventListener("click", () => changeView(tab.dataset.view));
window.addEventListener("hashchange", () => changeView(location.hash.slice(1), false));
for (const b of document.querySelectorAll("[data-link]")) b.onclick = () => changeView(b.dataset.link);
$("route-card").onclick = () => { changeView("navigation"); map.home(); };
$("export-log").onclick = () => download("cockpit-trace.json", trace().reverse());
$("map-failure").onclick = loadMap;
$("connection").onclick = () => { if ($("offline").hidden) checkConnection(); else connect(); };
$("retry").onclick = connect;
document.addEventListener("visibilitychange", checkConnection);
setInterval(checkConnection, 15000);
$("scenario").addEventListener("change", (event) => perform(() => create(event.target.value)));
$("reset").addEventListener("click", () => perform(async () => { await create(session.scenario.id); showToast("场景已重置。"); }));
$("run").addEventListener("click", () => perform(async () => {
  if (session.complete || session.failed) await create(session.scenario.id, false);
  session = await api("/api/run", {session: session.id});
  if (session.complete) showToast("场景回放完成。");
  if (session.failed) showToast(session.steps.at(-1).summary, "error");
  renderMap(true);
}));
$("step").addEventListener("click", () => perform(async () => { session = await api("/api/step", {session: session.id}); }));
$("traffic").addEventListener("click", () => perform(async () => {
  session = await api("/api/traffic", {session: session.id, traffic: session.state.traffic === "peak" ? "normal" : "peak"});
  routes = []; selected = null;
}));
for (const item of document.querySelectorAll("[data-map]")) item.addEventListener("click", () => {
  if (item.dataset.map === "home") map.home();
  else if (item.dataset.map === "city") map.showCity();
  else map.changeZoom(item.dataset.map === "in" ? 1.31 : 1 / 1.31);
});
for (const item of document.querySelectorAll("[data-category]")) item.addEventListener("click", () => {
  const enabled = item.getAttribute("aria-pressed") !== "true";
  item.setAttribute("aria-pressed", enabled);
  map.toggleLayer(item.dataset.category, enabled);
});
$("place-search").addEventListener("submit", (event) => {
  event.preventDefault();
  perform(async () => {
    placeResults = (await tool("get_location_id_by_location_name", {location: $("place-query").value})).locations;
    focused = placeResults[0]?.location_id; routes = []; selected = null;
    rememberPlaces();
    if (focused) map.focusPlace(placeResults[0].point);
    feedback("nav-feedback", placeResults.length ? `找到 ${placeResults.length} 个地点。` : "此片区没有匹配的地点。");
  }, "nav-feedback");
});
for (const type of ["nearby", "along"]) $(type).addEventListener("click", () => perform(async () => {
  const category = $("poi-type").value;
  const route = currentLeg();
  if (type === "along" && !route) throw new Error("请先计算路线。");
  const filters = $("open-only").checked ? ["any::currently_open"] : [];
  const kilometer = $("at-km").value === "" ? undefined : $("at-km").valueAsNumber;
  const result = type === "nearby" ? await tool("search_poi_at_location", {location_id: focused || "HERE", category_poi: category, filters})
    : await tool("search_poi_along_the_route", {route_id: route.route_id, category_poi: category, at_kilometer:kilometer, filters});
  placeResults = result.places;
  rememberPlaces();
  feedback("nav-feedback", placeResults.length ? `找到 ${placeResults.length} 个${mapData.categories[category]}。` : "当前范围内没有匹配的设施。");
}, "nav-feedback"));
function currentLeg() {
  return selected || navState().routes[navState().leg_index] ||
    (!focused && !session.manual.length && !session.steps.length ? session.preview.routes[0] : null);
}
$("convert").onclick = () => perform(async ()=>{
  const route = currentLeg();
  if (!route) throw new Error("请先计算路线。");
  const unit = $("convert-unit").value, value = $("convert-value").valueAsNumber;
  const result = await tool("convert_route_distance_and_time", {route_id:route.route_id, [unit]:value});
  feedback("nav-feedback", unit==="distance_km" ? `${value} 公里约需 ${result.time_minutes} 分钟。` : `${value} 分钟约行驶 ${result.distance_km} 公里。`);
}, "nav-feedback");
$("read-nav").onclick = () => perform(async ()=>{
  showJson("当前导航状态", await tool("get_current_navigation_state", {detailed_information:true}));
}, "nav-feedback");
$("compare").addEventListener("click", () => loadComparison());
$("export").addEventListener("click", () => {
  if (!result) return;
  const url = URL.createObjectURL(new Blob([prettify(result)], {type: "application/json"}));
  const link = el("a");
  link.href = url; link.download = `cockpit-prefix-${result.mode}-${result.policy}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$("open-tools").onclick = () => changeView("tools");
$("tool-filter").oninput = $("tool-category").onchange = () => {if(bootstrap) renderCatalog($("tool-filter").value);};
for (const label of ["北京南站","首都机场","颐和园","故宫"]) {
  $("suggestions").append(button(label,()=>{ $("place-query").value = label; $("place-search").requestSubmit(); }));
}
installTesting(api,showJson);
changeView(location.hash.slice(1), false);
connect();
