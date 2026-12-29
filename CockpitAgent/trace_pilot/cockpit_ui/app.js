const byId = (id) => document.getElementById(id);
const fmt = (value) => Number.isFinite(value) ? value.toFixed(1) + " ms" : "—";
const json = (value) => JSON.stringify(value, null, 2);
const demo = {eval: "评估集", dev: "开发集", regression: "历史回归", demo: "实图演示"};
const domains = {climate: "温控", windows: "车窗", energy: "能耗", navigation: "导航", contacts: "联系人", media: "媒体", cross: "跨技能"};
const kinds = {base: "基础任务", disambiguation: "消歧", limit: "能力边界", conditional: "条件联动", cross_skill: "跨技能", historical: "历史回归"};
const outcome = {answer: "答复", ask: "追问", unsupported: "能力缺失", error: "未完成"};
const cachePaths = {full: "全量", dialog_resident: "对话复用", public_restore: "共享前缀"};
const failures = {
  calls: "工具调用或参数不符", outcome: "答复类型不符", state: "车况不符", wrong_guard: "条件谓词不符",
  answer_terms: "答复缺少要求的词语", answer_value: "答复数字或归属不符",
  unresolved_prior_clarification: "前序消歧未正确完成", missing_prior_receipt: "缺少前序工具回执",
  disabled_tool_called: "调用了禁用工具", receipt_mismatch: "工具回执不符",
  batched_ordered_dependency: "依赖前序回执的工具被并行执行",
};
const zonePositions = {DRIVER: "left front", PASSENGER: "right front", REAR_LEFT: "left rear", REAR_RIGHT: "right rear"};
const stateLabels = {driver_c: "主驾温区", passenger_c: "副驾温区", soc: "动力电量", ac_on: "空调",
  windows: "车窗", navigation_destination: "导航目的地", navigation_route: "导航路线",
  media: "媒体", media_id: "媒体曲目", current_location: "当前位置", last_call: "最近拨号"};
const storageKey = "cockpit-ui-session";
const mapColumns = [94, 222, 352, 488, 668, 756, 854, 938];
const mapRows = [84, 173, 253, 341, 426, 515];
const mapLocations = {
  L0: [2, 3], L1: [4, 2], L2: [5, 4], L3: [1, 2], L4: [0, 4], L5: [2, 1],
  S1: [5, 1], S2: [6, 2], S3: [6, 4], S4: [7, 5], K1: [5, 3], K2: [4, 5], G1: [4, 3],
};
const bridgeRows = [1, 4];

let metadata;
let session;
let osmMap;
let tab = "model";
let selectedTurn = -1;
let busy = false;
let noticeTimer;
let mapView;
let mapTransform;
let routeFocus;
let placeFocus;
let fitOpenMap = true;
let viewTransform = {zoom: 1, x: 0, y: 0};

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

// Shared 24px stroke grid. Inline SVG keeps the controls available without a network.
const icons = {
  expand: "M9 3H3v6M3 3l6.5 6.5M15 21h6v-6m0 6-6.5-6.5M21 9V3h-6M9 21H3v-6",
  car: "M4 10 6.1 5.7Q6.5 5 7.4 5h9.2q.9 0 1.3.7L20 10m-16 0h16l1.4 2v5q0 1-1 1H3.6q-1 0-1-1v-5zM4 18v1.5M20 18v1.5M2 9l2 1m16 0 2-1M6 14h2m8 0h2",
  map: "M3 5l6-2 6 2 6-2v16l-6 2-6-2-6 2zM9 3v16m6-14v16",
  cases: "M9 3H5a2 2 0 0 0-2 2v4a1 1 0 0 0 1 1h5a1 1 0 0 0 1-1V4a1 1 0 0 0-1-1ZM15 3h4a2 2 0 0 1 2 2v4a1 1 0 0 1-1 1h-5a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1ZM4 14h5a1 1 0 0 1 1 1v5a1 1 0 0 1-1 1H5a2 2 0 0 1-2-2v-4a1 1 0 0 1 1-1ZM15 14h5a1 1 0 0 1 1 1v4a2 2 0 0 1-2 2h-4a1 1 0 0 1-1-1v-5a1 1 0 0 1 1-1Z",
  export: "M8 10H6a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7a2 2 0 0 0-2-2h-2M12 15V2m-4 4 4-4 4 4",
  compose: "M13 4H6a3 3 0 0 0-3 3v11a3 3 0 0 0 3 3h11a3 3 0 0 0 3-3v-7M10 11l8-8a2 2 0 0 1 3 3l-8 8-4 1z",
  edit: "M4 15.5 16 3.5a2.3 2.3 0 0 1 3.4 0l1 1A2.3 2.3 0 0 1 20.4 8l-12 12L3 21zM14 6l4 4",
  plus: "M5 12h14M12 5v14", x: "M6 6l12 12M18 6 6 18",
  pin: "M20 10c0 5.1-8 12-8 12S4 15.1 4 10a8 8 0 0 1 16 0zM15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z",
  energy: "M4 6h14a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2m18 4.5v3M5 9v6m3-6v6m3-6v6m3-6v6",
  temperature: "M15 13.5V5a3 3 0 0 0-6 0v8.5a4.8 4.8 0 1 0 6 0ZM12 17v-7m0 7a.6.6 0 1 0 .1 0M18 5h2m-2 4h1",
  navigate: "m3 10 18-7-7 18-3-8-8-3Z",
  fan: "M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M11 10C7 7 7 2 13 2c4 0 4 4 0 8M14 11c3-4 8-4 8 2 0 4-4 4-8 0M13 14c4 3 4 8-2 8-4 0-4-4 0-8M10 13c-3 4-8 4-8-2 0-4 4-4 8 0",
  "up-right": "M6 18 18 6M7 6h11v11",
  "arrow-up": "M12 20V4m-7 7 7-7 7 7",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  sliders: "M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M7 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0m6 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0m-6 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
  memory: "M7 5h10q2 0 2 2v10q0 2-2 2H7q-2 0-2-2V7q0-2 2-2M9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  trace: "M3 5.5A2.5 2.5 0 1 0 8 5.5a2.5 2.5 0 1 0-5 0M16 18.5a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0M8 5.5h9a3.25 3.25 0 1 1 0 6.5H7a3.25 3.25 0 1 0 0 6.5h9",
  music: "M9 17V6l12-3v12M9 10l12-3M9 17.5a3.5 2.7 0 1 1-7 0 3.5 2.7 0 1 1 7 0M21 15a3.5 2.7 0 1 1-7 0 3.5 2.7 0 1 1 7 0",
  phone: "M7.5 3H4.8C3.3 3 2.7 4 3 6c1.4 7 8 13.6 15 15 2 .3 3-.3 3-1.8v-2.7c0-1.4-.7-1.6-2-2l-2.6-.8c-1.1-.3-1.5.2-2.6 1.5-2-1.1-4-3.1-5-5 1.2-1.2 1.8-1.6 1.5-2.6L9.5 5c-.4-1.3-.6-2-2-2Z",
  sound: "M2 11v2m4-6v10m4-14v18m4-13v8m4-11v14m4-8v2",
  check: "M5 12l5 5 9-10",
};
function drawIcon(element, name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  path.setAttribute("d", icons[name]);
  svg.append(path);
  element.dataset.icon = name;
  element.setAttribute("aria-hidden", "true");
  element.replaceChildren(svg);
  return element;
}
function icon(name) {
  return drawIcon(node("i"), name);
}
for (const element of document.querySelectorAll("[data-icon]")) drawIcon(element, element.dataset.icon);

function tag(text, tone) {
  return node("span", tone ? "badge " + tone : "badge", text);
}

function expandable(label, contents) {
  const block = node("details");
  block.append(node("summary", null, label), node("pre", null, contents));
  return block;
}

function button(text, className, callback) {
  const element = node("button", className, text);
  element.type = "button";
  element.addEventListener("click", callback);
  return element;
}

function workspaceFromURL() {
  return new URLSearchParams(location.search).get("view") === "navigation" ? "navigation" : "debug";
}

function setWorkspace(mode, updateURL = true) {
  byId("workspace").dataset.mode = mode;
  document.body.dataset.workspaceMode = mode;
  byId("navigation-panel").hidden = mode !== "navigation";
  for (const control of document.querySelectorAll("[data-workspace]")) {
    control.setAttribute("aria-pressed", String(control.dataset.workspace === mode));
  }
  if (updateURL) {
    const url = new URL(location.href);
    if (mode === "navigation") url.searchParams.set("view", mode);
    else url.searchParams.delete("view");
    if (location.href !== url.href) history.replaceState(null, "", url);
  }
  if (mode === "navigation") renderNavigation();
  scrollThread();
}

function onOpenMap() {
  return session?.map === "osm" && Boolean(osmMap);
}

function locationNames() {
  return onOpenMap() ? osmMap.names : metadata.places;
}

function prepareOpenMap(data) {
  const [west, south, east, north] = data.bounds;
  const longitudeScale = Math.cos((north + south) * Math.PI / 360);
  const scale = Math.min(950 / ((east - west) * longitudeScale), 550 / (north - south));
  const x0 = (west + east) / 2;
  const y0 = (south + north) / 2;
  const project = ([lon, lat]) => [500 + (lon - x0) * longitudeScale * scale, 295 - (lat - y0) * scale];
  const names = Object.fromEntries(Object.entries(data.places).map(([id, [name]]) => [id, name]));
  const major = /^(motorway|trunk|primary|secondary)(?:_link)?$/;
  const roads = data.roads.map(([kind, points]) => ({major: major.test(kind), points: points.map(project)}));
  roads.sort((a, b) => Number(a.major) - Number(b.major));
  return {...data, names, project, roads, terrain: data.terrain.map(([kind, points]) => [kind, points.map(project)])};
}

function readNavigation(run, names) {
  let search = null;
  let comparison = null;
  for (const turn of run.trace.turns) {
    for (const {tool, args, receipt} of turn.calls) {
      if (tool === "N2" && Array.isArray(receipt.locations)) {
        search = {tool, places: receipt.locations};
        comparison = null;
      } else if (tool === "N3" && Array.isArray(receipt.places)) {
        search = {tool, places: receipt.places};
        comparison = null;
      } else if (tool === "N4" && Array.isArray(receipt.routes)) {
        comparison = {destination: args.destination_id, routes: receipt.routes};
      }
    }
  }
  const active = run.state.navigation_route;
  const seeded = Object.keys(names).find((id) => names[id] === run.state.navigation_destination);
  const routes = [...(comparison?.routes || [])];
  if (active && !routes.some((route) => route.route_id === active.route_id)) routes.unshift(active);
  return {
    sessionId: run.id, current: run.state.current_location, destination: run.state.navigation_destination,
    active, seeded, routes, search, comparison, places: search?.places || [],
  };
}

function routeDestination(route) {
  return route?.route_id.split(".")[1];
}

function focusRoute(id) {
  routeFocus = id;
  renderNavigation();
  [...byId("route-options").children].find((control) => control.dataset.route === id)?.focus({preventScroll: true});
}

function focusPlace(id) {
  placeFocus = placeFocus === id ? null : id;
  renderNavigation();
  [...byId("place-options").children].find((control) => control.dataset.place === id)?.focus({preventScroll: true});
}

function routeOption(route, preview, active) {
  const option = button("", "route-option", () => focusRoute(route.route_id));
  option.dataset.fastest = String(route.label === "最快路线");
  option.dataset.route = route.route_id;
  option.setAttribute("aria-pressed", String(route.route_id === preview));
  const heading = node("span", "route-header");
  const fare = route.toll === null ? "收费未知" : route.toll ? "收费" : "免费";
  const activeLabel = onOpenMap() ? "模拟导航中" : "导航中";
  heading.append(node("span", "route-name", route.label),
    tag(active ? activeLabel : fare, active ? "pass" : ""));
  const metrics = node("span", "route-metrics");
  metrics.append(node("strong", null, route.minutes), node("span", null, "分钟 · " + route.distance_km + " 公里"));
  option.append(heading, metrics, node("span", "route-id", route.route_id));
  return option;
}

function placeOption(place, index) {
  const option = button("", "place-option", () => focusPlace(place.location_id));
  option.dataset.place = place.location_id;
  option.setAttribute("aria-pressed", String(place.location_id === placeFocus));
  option.append(node("span", "place-order", index + 1), node("span", null, place.name));
  if (Number.isFinite(place.distance_km)) {
    option.append(node("span", "poi-distance", (onOpenMap() ? "直线 " : "") + place.distance_km + " 公里"));
  }
  return option;
}

function renderNavigation() {
  if (byId("navigation-panel").hidden) return;
  if (!session) {
    drawMap();
    return;
  }
  const names = locationNames();
  const real = onOpenMap();
  const next = readNavigation(session, names);
  const activeId = next.active?.route_id;
  const newSession = mapView?.sessionId !== next.sessionId;
  const justStarted = activeId && activeId !== mapView?.active?.route_id;
  if (newSession || justStarted || !next.routes.some((route) => route.route_id === routeFocus)) {
    routeFocus = activeId || next.routes[0]?.route_id;
  }
  if (newSession) fitOpenMap = true;
  if (newSession || !next.places.some((place) => place.location_id === placeFocus)) placeFocus = null;
  mapView = next;
  const preview = next.routes.find((route) => route.route_id === routeFocus);
  const origin = names[next.current] || next.current;
  const destination = next.active?.destination || preview?.destination || next.destination ||
    (next.comparison?.destination && names[next.comparison.destination]) || "";
  const status = byId("navigation-status");
  status.textContent = next.active ? (real ? "模拟导航中" : "导航中") : next.routes.length ? "路线预览" :
    next.places.length ? "地点候选" : next.destination ? "已有目的地" : "待规划";
  status.className = next.active ? "badge pass" : "badge";
  byId("navigation-subtitle").textContent = real ? osmMap.title + " · 离线路网" : "仿真示意图";
  byId("navigation-example").textContent = real ? "载入实图演示" : "载入路线用例";
  byId("navigation-map-source").hidden = !osmMap;
  byId("navigation-map-source").value = real ? "osm" : "sim";
  byId("map-credit").hidden = !real;
  if (real) byId("map-snapshot").textContent = "地图快照 " + osmMap.data_date + " · 耗时为本地估算";
  byId("navigation-origin").textContent = origin;
  byId("navigation-destination").textContent = destination || "待确定";
  byId("navigation-routes").hidden = !next.routes.length;
  byId("route-options").replaceChildren(...next.routes.map((route) => routeOption(route, routeFocus, route.route_id === activeId)));
  byId("navigation-places").hidden = !next.places.length;
  byId("navigation-places-title").textContent = next.search?.tool === "N2" ? "已解析地点" : "候选地点";
  byId("place-options").replaceChildren(...next.places.map(placeOption));
  const hint = byId("navigation-hint");
  const hintText = next.comparison && !next.comparison.routes.length ? "本次算路未返回候选路线。" :
    next.search && !next.places.length ? "本次查询未找到地点。" :
    next.destination && !next.active && preview ? "当前活动目的地为 " + next.destination + "，可在地图上预览本次算路结果。" :
    next.destination && !next.active && !next.search ? "当前会话已设目的地。载入路线用例可体验搜索、算路和启动导航。" :
    !next.search && !next.routes.length ? (real ? "载入实图演示，或说「找一下附近的停车场」。" :
      "载入路线用例，或说「找江滨区的充电站」查看地图变化。") : "";
  hint.textContent = hintText;
  hint.hidden = !hintText;
  const canvas = byId("navigation-canvas");
  canvas.dataset.interactive = String(next.places.length > 0);
  canvas.setAttribute("aria-label", ["模拟导航地图", "当前位置 " + origin, destination && "目的地 " + destination,
    status.textContent].filter(Boolean).join("，"));
  drawMap();
}

function mapPoint(id) {
  if (onOpenMap()) {
    const place = osmMap.places[id];
    return Array.isArray(place) ? zoomedPoint(osmMap.project(place[1])) : undefined;
  }
  const location = mapLocations[id];
  if (Array.isArray(location)) return [mapColumns[location[0]], mapRows[location[1]]];
}

function zoomedPoint([x, y]) {
  return [x * viewTransform.zoom + viewTransform.x, y * viewTransform.zoom + viewTransform.y];
}

function updateMapViewport() {
  viewTransform = {zoom: 1, x: 0, y: 0};
  const button = byId("map-fit");
  button.hidden = !onOpenMap() || !(mapView?.routes.length || mapView?.places.length);
  if (button.hidden) return;
  button.textContent = fitOpenMap ? "查看全图" : "聚焦结果";
  if (!fitOpenMap) return;
  const ids = [mapView.current, ...mapView.places.map((place) => place.location_id),
    ...mapView.routes.map(routeDestination)];
  const points = ids.filter((id) => osmMap.places[id]).map((id) => osmMap.project(osmMap.places[id][1]));
  for (const route of mapView.routes) {
    for (const point of route.geometry || []) points.push(osmMap.project(point));
  }
  if (!points.length) return;
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const left = Math.min(...xs);
  const right = Math.max(...xs);
  const top = Math.min(...ys);
  const bottom = Math.max(...ys);
  const zoom = Math.max(1, Math.min(7, 790 / (right - left), 425 / (bottom - top)));
  if (zoom > 1) viewTransform = {zoom, x: 500 - zoom * (left + right) / 2, y: 295 - zoom * (top + bottom) / 2};
}

// The route receipt supplies the endpoints and variant; the drawn roads only supply display geometry.
function routeShape(route) {
  if (onOpenMap()) return (route.geometry || []).map((point) => zoomedPoint(osmMap.project(point)));
  const [startId, endId] = route.route_id.split(".");
  const start = mapPoint(startId);
  const end = mapPoint(endId);
  if (!start || !end) return [];
  const [sx, sy] = start;
  const [ex, ey] = end;
  const west = sx < 600;
  if (west !== (ex < 600)) {
    const bridge = mapRows[bridgeRows[route.toll ? 0 : 1]];
    return [start, [sx, bridge], [ex, bridge], end];
  }
  if (route.toll) return [start, [ex, sy], end];
  if (sx !== ex && sy !== ey) return [start, [sx, ey], end];
  if (sx === ex) {
    const col = mapLocations[startId][0];
    const adjacent = mapColumns[col + (col === 3 || col === 7 ? -1 : 1)];
    return [start, [adjacent, sy], [adjacent, ey], end];
  }
  const row = mapLocations[startId][1];
  const adjacent = mapRows[row === mapRows.length - 1 ? row - 1 : row + 1];
  return [start, [sx, adjacent], [ex, adjacent], end];
}

function mapLine(context, points, width, color, dash = []) {
  if (points.length < 2) return;
  context.save();
  context.beginPath();
  context.moveTo(...points[0]);
  for (const point of points.slice(1)) context.lineTo(...point);
  context.lineWidth = width;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.strokeStyle = color;
  context.setLineDash(dash);
  context.stroke();
  context.restore();
}

function drawRoads(context) {
  for (let row = 0; row < mapRows.length - 1; row++) {
    for (let col = 0; col < mapColumns.length - 1; col++) {
      if (col === 3) continue;
      const x = mapColumns[col] + 8;
      const y = mapRows[row] + 8;
      const width = mapColumns[col + 1] - x - 8;
      const height = mapRows[row + 1] - y - 8;
      const park = (col + 2 * row) % 5 === 0;
      context.fillStyle = park ? "#1c3736" : "#202f38";
      context.beginPath();
      context.roundRect(x, y, width, height, 5);
      context.fill();
      context.fillStyle = park ? "#24433d" : "#293b45";
      context.fillRect(x + 6, y + 6, width * .39, height - 12);
      context.fillRect(x + width * .55, y + 6, width * .34, height * .4);
      context.fillRect(x + width * .55, y + height * .57, width * .29, height * .31);
    }
  }

  context.beginPath();
  context.moveTo(562, -55);
  context.bezierCurveTo(625, 52, 528, 135, 584, 231);
  context.bezierCurveTo(641, 331, 538, 401, 584, 485);
  context.bezierCurveTo(617, 539, 621, 559, 605, 631);
  for (const [width, color] of [[88, "#223e48"], [76, "#1a394b"], [53, "#1c4053"]]) {
    context.lineWidth = width;
    context.strokeStyle = color;
    context.stroke();
  }

  for (const x of mapColumns) {
    mapLine(context, [[x, 42], [x, 550]], 8, "#33434a");
    mapLine(context, [[x, 42], [x, 550]], 2, "#59676a");
  }
  for (const [index, y] of mapRows.entries()) {
    const bridge = bridgeRows.includes(index);
    const sections = bridge ? [[31, 969]] : [[31, mapColumns[3]], [mapColumns[4], 969]];
    for (const [left, right] of sections) {
      mapLine(context, [[left, y], [right, y]], bridge ? 13 : 8, bridge ? "#37494d" : "#33434a");
      mapLine(context, [[left, y], [right, y]], bridge ? 5 : 2, bridge ? "#647677" : "#59676a");
      if (bridge) mapLine(context, [[left, y], [right, y]], 1, "#a2b2a980", [4, 6]);
    }
  }
  context.font = "600 21px Microsoft YaHei UI, sans-serif";
  context.textAlign = "left";
  context.fillStyle = "#9eb4beaf";
  for (const [name, x, y] of [["市中心", 116, 65], ["江滨区", 676, 65], ["科创区", 677, 482]]) {
    context.fillText(name, x, y);
  }
}

function drawOpenMapRoads(context) {
  context.save();
  context.beginPath();
  context.rect(0, 0, 1000, 590);
  context.clip();
  context.save();
  const {zoom, x, y} = viewTransform;
  context.translate(x, y);
  context.scale(zoom, zoom);
  for (const [kind, points] of osmMap.terrain) {
    const start = points[0];
    const end = points.at(-1);
    if (start[0] !== end[0] || start[1] !== end[1]) {
      if (kind === "water") mapLine(context, points, 3 / zoom, "#28576c");
      continue;
    }
    context.beginPath();
    context.moveTo(...start);
    for (const point of points.slice(1)) context.lineTo(...point);
    context.closePath();
    context.fillStyle = kind === "water" ? "#234c61" : "#203a36";
    context.fill();
  }
  for (const {major, points} of osmMap.roads) {
    mapLine(context, points, (major ? 3.6 : 1.1) / zoom, major ? "#5b7078" : "#354b55");
  }
  context.restore();
  context.font = "500 15px Microsoft YaHei UI, sans-serif";
  context.textAlign = "center";
  context.textBaseline = "top";
  for (const id of osmMap.labels) {
    const point = mapPoint(id);
    if (point && osmMap.names[id] !== osmMap.names[mapView?.current] && id !== mapView?.seeded) {
      context.fillStyle = "#94aeb8";
      context.fillText(osmMap.names[id], point[0], point[1] + 9);
    }
  }
  context.restore();
}

function mapCaption(context, value, point, scale, color, occupied, below = false) {
  const [x, y] = point;
  const height = Math.max(26, 22 / scale);
  context.font = "500 " + Math.max(16, 12 / scale) + "px 'Noto Sans SC', 'Microsoft YaHei UI', sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  const padding = Math.max(8, 7 / scale);
  const width = Math.min(950, context.measureText(value).width + 2 * padding);
  const gap = Math.max(19, 12 / scale);
  const levels = [y + gap, y - gap - height];
  if (!below) levels.reverse();
  // Try both sides of the pin. A hidden label is still available in the route list.
  for (const top of levels) {
    if (top < 0 || top + height > 590) continue;
    for (const offset of [.5, .12, .88]) {
      const left = Math.max(7, Math.min(993 - width, x - width * offset));
      const right = left + width, bottom = top + height;
      if (occupied.some(box => left < box.right && right > box.left &&
          top < box.bottom && bottom > box.top)) continue;
      context.beginPath();
      context.roundRect(left, top, width, height, padding);
      context.fillStyle = "#0b1e3bef";
      context.fill();
      context.fillStyle = color;
      context.fillText(value, left + width / 2, top + height / 2, width - padding * 2);
      occupied.push({left, top: top - 4, right, bottom: bottom + 4});
      return;
    }
  }
}

function mapMarker(context, point, radius, color, value = "", diamond = false) {
  const [x, y] = point;
  context.beginPath();
  if (diamond) {
    context.moveTo(x, y - radius);
    context.lineTo(x + radius, y);
    context.lineTo(x, y + radius);
    context.lineTo(x - radius, y);
    context.closePath();
  } else {
    context.arc(x, y, radius, 0, 2 * Math.PI);
  }
  context.fillStyle = color;
  context.fill();
  context.lineWidth = 3;
  context.strokeStyle = "#14212a";
  context.stroke();
  if (value) {
    context.fillStyle = "#172436";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.font = "700 " + radius * 1.25 + "px Consolas, monospace";
    context.fillText(value, x, y + 1);
  }
}

function drawMap() {
  const canvas = byId("navigation-canvas");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const context = canvas.getContext("2d");
  if (!context) return;
  const density = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * density);
  canvas.height = Math.round(height * density);
  context.setTransform(density, 0, 0, density, 0, 0);
  const scale = Math.min(width / 1000, height / 590);
  const x = (width - 1000 * scale) / 2;
  const y = (height - 590 * scale) / 2;
  mapTransform = {x, y, scale};
  const background = context.createLinearGradient(0, 0, width, height);
  background.addColorStop(0, "#193157");
  background.addColorStop(1, "#122444");
  context.fillStyle = background;
  context.fillRect(0, 0, width, height);
  context.translate(x, y);
  context.scale(scale, scale);
  updateMapViewport();
  if (onOpenMap()) drawOpenMapRoads(context);
  else drawRoads(context);
  if (!mapView) return;

  const active = mapView.active?.route_id;
  const strength = (route) => route.route_id === active ? 2 : Number(route.route_id === routeFocus);
  for (const route of [...mapView.routes].sort((a, b) => strength(a) - strength(b))) {
    const path = routeShape(route);
    const bold = strength(route);
    const width = Math.max((bold ? 7 : 4.5), (bold ? 3 : 2) / scale);
    const color = route.route_id === active ? "#81f2cb" : route.label === "最快路线" ? "#a6bfff" : "#55c4b2";
    context.save();
    context.globalAlpha = bold ? 1 : .72;
    mapLine(context, path, width + 5, "#0e1c25");
    mapLine(context, path, width, color, bold ? [] : [10, 7]);
    context.restore();
  }

  const preview = mapView.routes.find((route) => route.route_id === routeFocus);
  const goals = new Set([routeDestination(preview), routeDestination(mapView.active) || mapView.seeded]);
  const labels = [];
  const occupied = [];
  const marker = (point, radius, color, value, diamond) => {
    mapMarker(context, point, radius, color, value, diamond);
    const [cx, cy] = point;
    occupied.push({left: cx - radius, right: cx + radius, top: cy - radius, bottom: cy + radius});
  };
  for (const [index, place] of mapView.places.entries()) {
    const point = mapPoint(place.location_id);
    if (!point || goals.has(place.location_id)) continue;
    const focused = place.location_id === placeFocus;
    marker(point, Math.max(focused ? 16 : 13, 8 / scale), focused ? "#d0deff" : "#a6bfff", index + 1);
    if (focused) labels.push([place.name, point, "#d6e2ff", true]);
  }
  for (const id of goals) {
    const point = mapPoint(id);
    if (!point) continue;
    marker(point, Math.max(14, 7 / scale), "#ffcc85", "", true);
    labels.push([locationNames()[id], point, "#ffddac", false]);
  }
  const current = mapPoint(mapView.current);
  if (current) {
    marker(current, Math.max(13, 7 / scale), "#81f2cb");
    labels.push(["当前位置", current, "#a1ffdb", true]);
  }
  for (const [text, point, color, below] of labels) {
    mapCaption(context, text, point, scale, color, occupied, below);
  }
}

function pickMapPlace(event) {
  if (!mapTransform || !mapView?.places.length) return;
  const bounds = event.currentTarget.getBoundingClientRect();
  const {x, y, scale} = mapTransform;
  const cursorX = event.clientX - bounds.left - x;
  const cursorY = event.clientY - bounds.top - y;
  const matches = mapView.places.map((place) => {
    const point = mapPoint(place.location_id);
    const distance = point ? Math.hypot(cursorX - point[0] * scale, cursorY - point[1] * scale) : Infinity;
    return {id: place.location_id, distance};
  });
  const closest = matches.reduce((a, b) => a.distance < b.distance ? a : b);
  if (closest.distance <= 16) focusPlace(closest.id);
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error || "本地服务返回异常。");
    error.status = response.status;
    throw error;
  }
  return data;
}

function announce(message, tone = "info") {
  if (tone === "error" && byId("settings-dialog").open) {
    byId("settings-error").textContent = message;
    byId("settings-error").hidden = false;
    return;
  }
  if (tone === "error" && byId("state-dialog").open) {
    byId("state-error").textContent = message;
    byId("state-error").hidden = false;
    return;
  }
  const notice = byId("notice");
  clearTimeout(noticeTimer);
  notice.textContent = message;
  notice.dataset.tone = tone;
  notice.hidden = false;
  noticeTimer = setTimeout(() => { notice.hidden = true; }, tone === "error" ? 9000 : 1900);
}

function setStatus(state, label) {
  byId("connection").dataset.state = state;
  byId("connection-label").textContent = label;
  byId("retry").hidden = state !== "error";
}

function toolLabel(tool) {
  return metadata.tools[tool]?.label || tool;
}

function nextScript() {
  if (!session?.fixture) return undefined;
  const matched = session.matched_turns ?? session.grade?.turns.length ?? 0;
  return matched === session.revision ? session.fixture.turns[matched] : undefined;
}

function scrollThread() {
  const thread = byId("thread");
  thread.scrollTop = byId("welcome").hidden ? thread.scrollHeight : 0;
}

function controls() {
  const unavailable = !session || busy;
  for (const id of ["reset", "insert", "open-settings", "inference-info", "edit-state", "choose-case", "navigation-example", "navigation-map-source", "utterance", "profile", "layout", "policy", "apply-settings"]) {
    byId(id).disabled = unavailable;
  }
  for (const element of document.querySelectorAll(".example")) element.disabled = unavailable;
  byId("export").disabled = !session?.revision;
  const input = byId("utterance");
  input.style.height = "auto";
  input.style.height = Math.min(112, input.scrollHeight) + "px";
  byId("send").disabled = unavailable || !byId("utterance").value.trim();
  for (const id of ["fill-next", "run-next", "run-case"]) byId(id).disabled = unavailable || !nextScript();
}

async function perform(callback, message = "") {
  if (busy) return false;
  busy = true;
  byId("working-text").textContent = message;
  document.body.classList.toggle("thinking", Boolean(message));
  byId("working").hidden = !message;
  controls();
  if (message) scrollThread();
  try {
    await callback();
    return true;
  } catch (error) {
    announce(error.message || "未能完成此操作。", "error");
    return false;
  } finally {
    busy = false;
    document.body.classList.remove("thinking");
    byId("working").hidden = true;
    controls();
  }
}

function renderVehicle() {
  if (!session) return;
  const state = session.state;
  const labels = Object.entries(metadata.windows).map(([zone, name]) => {
    const label = node("div", "window-label " + zonePositions[zone]);
    const position = state.windows[zone];
    label.dataset.open = String(position > 0);
    label.append(node("span", null, name + "窗"), node("strong", null, position + "%"));
    return label;
  });
  byId("window-labels").replaceChildren(...labels);
  byId("soc-value").textContent = state.soc;
  byId("soc-meter").value = state.soc;
  byId("soc-meter").parentElement.classList.toggle("low", state.soc <= 20);
  byId("soc-location").textContent = locationNames()[state.current_location] || state.current_location;
  for (const [id, temp] of [["driver-temp", state.driver_c], ["passenger-temp", state.passenger_c]]) {
    byId(id).replaceChildren(String(temp), node("small", null, "°C"));
  }
  const entries = [
    ["空调", state.ac_on ? "开启" : "关闭", state.ac_on],
    ["媒体", state.media === "playing" ? "播放中" : "暂停", state.media === "playing"],
    ["导航", state.navigation_destination || "未启动", state.navigation_destination],
    ["最近拨号", state.last_call?.phone_number || "无记录", state.last_call],
  ];
  byId("equipment").replaceChildren(...entries.map(([name, value, active], index) => {
    const row = node("div");
    const term = node("dt", null, name);
    term.prepend(icon(["fan", "music", "navigate", "phone"][index]));
    row.append(term, node("dd", active ? "active" : "", value));
    return row;
  }));
}

function renderScenario() {
  const fixture = session?.fixture;
  byId("scenario").hidden = !fixture;
  if (!fixture) {
    const disabled = session?.disabled_tools.length || 0;
    byId("session-label").textContent = "自由对话 · 全程模型规划" + (disabled ? " · 禁用 " + disabled + " 个工具" : "");
    return;
  }
  const matched = session.matched_turns ?? session.grade?.turns.length ?? 0;
  const complete = matched === fixture.turns.length;
  const scored = fixture.split !== "demo";
  const next = nextScript();
  const status = byId("scenario-status");
  status.className = "badge" + (complete && scored ? (session.grade?.task_pass ? " pass" : " fail") : "");
  const done = scored ? (session.grade?.task_pass ? "用例通过" : "用例未通过") : "演示完成";
  status.textContent = complete ? done : matched + "/" + fixture.turns.length + " 轮已运行";
  byId("session-label").textContent = (scored ? "测试用例" : "实图演示") + " · 全程模型规划";
  byId("scenario-heading").replaceChildren(node("strong", null, fixture.id),
    node("span", null, [demo[fixture.split], domains[fixture.domain], kinds[fixture.kind]].join(" · ")));
  byId("scenario-next").textContent = next ?
    "下一句  " + next.text + (next.disabled_tools?.length ? " · 禁用 " + next.disabled_tools.join("、") : "") :
    complete ? "已完成 " + matched + " 轮，可查看模型输出和工具回执。" : "后续按自由对话进行，可查看已执行轮次的轨迹。";
  byId("scenario-actions").hidden = !next;
  byId("run-case").hidden = Boolean(next && fixture.turns.length - matched < 2);
}

function chatMessage(role, text, result, index) {
  const message = node("article", "message " + role);
  const header = node("header", null, role === "user" ? "你" : "座舱 Agent");
  if (result) {
    header.append(tag(outcome[result.outcome] || result.outcome, result.outcome === "ask" ? "ask" : result.outcome === "error" ? "fail" : ""));
  }
  message.append(header, node("p", null, text));
  if (result) {
    message.append(button("查看本轮轨迹", "trace-link", () => {
      if (byId("workspace").dataset.mode === "navigation") setWorkspace("debug");
      selectTurn(index);
      if (mobile.matches) openSheet("debug");
    }));
  }
  return message;
}

function renderMessages() {
  const turns = session?.trace.turns || [];
  byId("welcome").hidden = turns.length > 0 || Boolean(session?.fixture);
  document.querySelector(".conversation").dataset.active = String(byId("welcome").hidden);
  const elements = turns.flatMap((turn, index) => [
    chatMessage("user", turn.text), chatMessage("agent", turn.answer, turn, index),
  ]);
  byId("messages").replaceChildren(...elements);
}

function traceCard(title, side) {
  const card = node("article", "trace-card");
  const head = node("div", "trace-head");
  head.append(node("strong", null, title));
  if (side) head.append(node("span", null, side));
  card.append(head);
  return card;
}

function addMetrics(container, queries) {
  const totals = queries.reduce((acc, q) => [acc[0] + q.cache_n, acc[1] + q.prompt_n], [0, 0]);
  const metrics = node("div", "metrics");
  for (const [label, value] of [["命中 token", totals[0]], ["新算 token", totals[1]], ["生成 token", queries.reduce((n, q) => n + q.predicted_n, 0)]]) {
    const card = node("div", "metric", label);
    card.append(node("strong", null, value));
    metrics.append(card);
  }
  container.append(metrics);
}

function renderModel(container, turn) {
  const queries = turn.queries.map((index) => session.trace.queries[index]);
  if (queries.length) addMetrics(container, queries);
  if (turn.skills.length) {
    const selected = node("div", "skill-list");
    selected.append(...turn.skills.map((skill) => tag(metadata.labels[skill] || skill, "pass")));
    container.append(selected);
  }
  if (!queries.length) container.append(node("p", "trace-empty", "本轮没有收到模型输出。"));
  queries.forEach((query, index) => {
    const card = traceCard("请求 " + (index + 1) + " · " + (query.phase === "route" ? "技能选择" : "动作规划"),
      cachePaths[query.cache_path] || query.cache_path);
    const bar = node("div", "token-meter");
    bar.title = "命中 " + query.cache_n + " · 新计算 " + query.prompt_n + " · 生成 " + query.predicted_n + " / " + metadata.context + " tokens";
    bar.setAttribute("role", "img");
    bar.setAttribute("aria-label", bar.title);
    for (const count of [query.cache_n, query.prompt_n, query.predicted_n]) {
      const segment = node("span");
      segment.style.width = (100 * count / metadata.context) + "%";
      bar.append(segment);
    }
    card.append(node("pre", "raw-output", query.text || "（空输出）"), bar,
      node("p", "trace-meta", [query.input_n + " 输入", query.cache_n + " 命中", fmt(query.effective_ttft_ms) + " TTFT"].join(" · ")));
    if (query.omitted_history || query.dropped_old_messages) {
      card.append(tag("超出上下文预算，已省略部分历史", "ask"));
    }
    const messages = query.messages.map((message) => "[" + message.role + "]\n" + message.content);
    card.append(expandable("查看 Prompt 与输出语法",
      ["[system]\n" + query.public_system, ...messages, "[grammar]\n" + query.grammar, "SHA256 " + query.prompt_hash].join("\n\n")));
    card.append(expandable("逐请求计时与生成 token", json({
      timings: query.timings, effective_ttft_ms: query.effective_ttft_ms, build_ms: query.build_ms,
      setup_ms: query.setup_ms, stop_type: query.stop_type, tokens: query.tokens,
    })));
    container.append(card);
  });
  if (turn.rejected.length) {
    const rejected = traceCard("拒绝或规划异常", turn.rejected.length + " 条");
    rejected.append(expandable("查看原因", json(turn.rejected)));
    container.append(rejected);
  }
}

function renderTools(container, turn) {
  const input = session.inputs[selectedTurn];
  if (input.disabled_tools.length) container.append(tag("禁用 " + input.disabled_tools.join("、"), "ask"));
  for (const batch of turn.batches.filter((batch) => batch.tools.length > 1)) {
    container.append(node("p", "trace-meta", batch.tools.join(" + ") + " 并行 · " + fmt(batch.elapsed_ms)));
  }
  if (!turn.calls.length) container.append(node("p", "trace-empty", "本轮没有执行工具。"));
  for (const call of turn.calls) {
    const blocked = Object.hasOwn(call.receipt, "error");
    const card = traceCard(call.tool + " · " + toolLabel(call.tool), metadata.tools[call.tool]?.write ? "写入" : "读取");
    if (blocked) card.append(tag("工具报错", "fail"));
    card.append(node("h3", null, "参数"), node("pre", null, json(call.args)),
      node("h3", null, "回执"), node("pre", null, json(call.receipt)));
    container.append(card);
  }
  const changes = Object.keys(turn.after).filter((key) => JSON.stringify(turn.before[key]) !== JSON.stringify(turn.after[key]));
  const changesCard = traceCard("车况变化", changes.length ? changes.length + " 项" : "无");
  for (const key of changes) {
    changesCard.append(node("pre", null,
      (stateLabels[key] || key) + "\n" + JSON.stringify(turn.before[key]) + " → " + JSON.stringify(turn.after[key])));
  }
  changesCard.append(expandable("完整车况快照", json({before: turn.before, after: turn.after, pending: turn.pending})));
  container.append(changesCard);
  if (turn.guards.length) {
    const guard = traceCard("条件判断");
    guard.append(node("pre", null, json(turn.guards)));
    container.append(guard);
  }
}

function renderGrade(container, turn) {
  const scored = session.grade?.turns[selectedTurn];
  if (!scored) {
    const message = session.fixture?.split === "demo" ? "实图演示的结果可在模型和工具页核对。" :
      "载入测试用例并运行预设话语后，可查看该轮自动判分。";
    container.append(node("p", "trace-empty", message));
    return;
  }
  const expected = session.fixture.turns[selectedTurn].expect;
  const score = traceCard("本轮判定", scored.task_pass ? "通过" : "未通过");
  score.append(tag(scored.tools_match ? "工具匹配" : "工具不匹配", scored.tools_match ? "pass" : "fail"));
  if (scored.failures.length) {
    const list = node("ul", "failure-list");
    for (const code of scored.failures) {
      const label = failures[code.split(":")[0]];
      list.append(node("li", null, label ? label + " · " + code : code));
    }
    score.append(list);
  }
  const reference = (calls) => calls.map((call) => call.tool + " " + JSON.stringify(call.args)).join("\n") || "无";
  score.append(node("h3", null, "实际调用"), node("pre", null, reference(turn.calls)), node("h3", null, "预期调用"),
    node("pre", null, [expected.calls, ...(expected.also_accept_calls || [])].map(reference).join("\n或\n")),
    expandable("完整判分依据", json({expected, actual_outcome: turn.outcome, score: scored})));
  container.append(score);
}

function renderPerformance(turn) {
  const queries = (turn?.queries || []).map((id) => session.trace.queries[id]);
  const input = queries.reduce((n, q) => n + q.input_n, 0);
  const hit = queries.reduce((n, q) => n + q.cache_n, 0);
  const ratio = input ? 100 * hit / input : null;
  byId("reuse-value").textContent = input ? Math.round(ratio) + "%" : "—";
  byId("reuse-arc").setAttribute("stroke-dasharray", (ratio || 0) + " 100");
  byId("reuse-arc").setAttribute("stroke-linecap", hit ? "round" : "butt");
  byId("ring").title = input ? "本轮命中 " + hit + " / " + input + " 输入 token" : "选择一轮对话查看缓存复用率";
  const ms = value => Number.isFinite(value) ? value.toLocaleString("zh-CN", {maximumFractionDigits: 1}) : "—";
  byId("ttft").textContent = ms(queries[0]?.effective_ttft_ms);
  byId("latency").textContent = ms(turn?.elapsed_ms);
  if (session) {
    const policy = byId("policy").querySelector('[value="' + session.settings.policy + '"]');
    byId("cache-policy").textContent = policy.textContent;
  }
}

function renderInspector() {
  const turns = session?.trace.turns || [];
  const turn = turns[selectedTurn];
  renderPerformance(turn);
  const select = byId("trace-turn");
  select.disabled = !turns.length;
  select.hidden = !turns.length;
  byId("expand-trace").hidden = !turns.length;
  byId("trace-summary").hidden = !turn;
  if (select.options.length !== turns.length || select.options[0]?.value !== "0") {
    const options = turns.map((_, index) => {
      const option = node("option", null, "第 " + (index + 1) + " 轮");
      option.value = String(index);
      return option;
    });
    select.replaceChildren(...(options.length ? options : [node("option", null, "轮次")]));
  }
  if (turn) select.value = String(selectedTurn);
  byId("trace-summary").textContent = turn ?
    turn.queries.length + " 次模型请求 · " + turn.calls.length + " 次工具调用 · " + fmt(turn.elapsed_ms) :
    "等待首轮推理";
  const content = byId("trace-content");
  content.replaceChildren();
  content.scrollTop = 0;
  if (!turn) {
    const labels = {
      model: ["等待首轮推理", "发送指令后查看模型输出与 Prompt", "sound"],
      tools: ["等待工具调用", "调用参数、回执和车况变化将在这里显示", "layers"],
      grade: ["尚无判分结果", "运行测试用例后查看预期与实际结果", "check"],
    };
    const [title, hint, symbol] = labels[tab];
    const empty = node("div", "trace-idle");
    empty.append(icon(symbol), node("strong", null, title), node("p", null, hint));
    if (tab === "grade") empty.append(button("选择用例", "button compact", () => byId("choose-case").click()));
    content.append(empty);
    return;
  }
  ({model: renderModel, tools: renderTools, grade: renderGrade})[tab](content, turn);
}

function selectTurn(index) {
  selectedTurn = index;
  renderInspector();
}

function receive(value, newSession = false) {
  session = value;
  sessionStorage.setItem(storageKey, session.id);
  selectedTurn = session.revision - 1;
  if (newSession) {
    byId("utterance").value = "";
    for (const key of Object.keys(session.settings)) byId(key).value = session.settings[key];
    const example = byId("example-navigation");
    example.dataset.prompt = onOpenMap() ? "找一下附近的停车场。" : "找江滨区的充电站，先别导航。";
    example.querySelector("span").textContent = onOpenMap() ? "查找附近停车场" : "查找充电站";
  }
  renderVehicle();
  renderScenario();
  renderMessages();
  renderInspector();
  renderNavigation();
  controls();
  scrollThread();
}

async function create(options, message = "") {
  const settings = session?.settings || metadata.settings;
  const map = session?.map || metadata.default_map || "sim";
  receive(await api("/api/session", {...settings, map, ...options}), true);
  if (message) announce(message);
}

async function sendTurn(text) {
  try {
    receive(await api("/api/turn", {id: session.id, revision: session.revision, text}));
  } catch (error) {
    if (error.status === 409) {
      const latest = await api("/api/session/" + session.id);
      if (latest.revision !== session.revision) receive(latest);
    }
    throw error;
  }
}

async function sendScript(turn) {
  const input = byId("utterance");
  await sendTurn(turn.text);
  if (input.value.trim() === turn.text) input.value = "";
}

async function chooseFixture(caseId) {
  byId("case-dialog").close();
  if (await perform(() => create({case_id: caseId}))) {
    setWorkspace(session.fixture.domain === "navigation" ? "navigation" : "debug");
  }
}

let caseDomain = "";
function renderCaseList() {
  const search = byId("case-search").value.trim().toLowerCase();
  const split = byId("case-split").value;
  const filtered = metadata.cases.filter((item) =>
    (!split || item.split === split) && (!caseDomain || item.domain === caseDomain) &&
    [item.id, item.text, kinds[item.kind], domains[item.domain]].join(" ").toLowerCase().includes(search));
  byId("case-count").textContent = filtered.length + " 项";
  for (const filter of byId("case-domains").children) {
    filter.setAttribute("aria-pressed", String(filter.dataset.domain === caseDomain));
  }
  const items = filtered.map((item) => {
    const select = button("", "", () => chooseFixture(item.id));
    const title = node("div");
    title.append(node("strong", null, item.id),
      node("span", null, [demo[item.split], domains[item.domain], kinds[item.kind], item.length + " 轮"].join(" · ")));
    select.append(title, node("p", null, item.text));
    return select;
  });
  byId("case-list").replaceChildren(...(items.length ? items : [node("p", "trace-empty", "找不到匹配的测试用例。")]));
}

function editableState(state) {
  const keys = ["soc", "driver_c", "passenger_c", "ac_on", "media", "current_location", "navigation_destination", "windows"];
  return Object.fromEntries(keys.map((key) => [key, state[key]]));
}

function initFormOptions() {
  const filters = Object.entries({"": "全部", ...domains}).map(([key, title]) => {
    const filter = button(title, "button compact", () => {
      caseDomain = key;
      renderCaseList();
    });
    filter.dataset.domain = key;
    return filter;
  });
  byId("case-domains").replaceChildren(...filters);
  byId("window-fields").replaceChildren(...Object.entries(metadata.windows).map(([id, name]) => {
    const label = node("label", null, name + "窗开度 %");
    const input = node("input");
    Object.assign(input, {type: "number", name: id, min: "0", max: "100", step: "1", required: true});
    label.append(input);
    return label;
  }));
  byId("tool-options").replaceChildren(...Object.entries(metadata.tools).map(([id, tool]) => {
    const label = node("label");
    const input = node("input");
    Object.assign(input, {type: "checkbox", name: "disabled_tool", value: id});
    label.append(input, document.createTextNode(id + " " + tool.label));
    return label;
  }));
}

function editState() {
  const form = byId("state-form");
  const areas = Object.entries(locationNames()).map(([id, name]) => new Option(name, id));
  form.elements.current_location.replaceChildren(...areas);
  byId("state-error").hidden = true;
  const state = editableState(session.state);
  for (const [key, value] of Object.entries({...state, ...state.windows})) {
    if (key !== "windows") form.elements[key].value = value ?? "";
  }
  for (const input of form.querySelectorAll('input[name="disabled_tool"]')) {
    input.checked = session.disabled_tools.includes(input.value);
  }
  byId("state-dialog").showModal();
  form.querySelector(".state-scroll").scrollTop = 0;
}

function readState(form) {
  const fields = new FormData(form);
  const windows = Object.fromEntries(Object.keys(metadata.windows).map((zone) => [zone, Number(fields.get(zone))]));
  return {
    state: {
      soc: Number(fields.get("soc")), driver_c: Number(fields.get("driver_c")), passenger_c: Number(fields.get("passenger_c")),
      ac_on: fields.get("ac_on") === "true", media: fields.get("media"),
      current_location: fields.get("current_location"), navigation_destination: fields.get("navigation_destination").trim() || null,
      windows,
    },
    disabled_tools: fields.getAll("disabled_tool"),
  };
}

async function connect() {
  setStatus("waiting", "正在连接");
  const ok = await perform(async () => {
    metadata = await api("/api/bootstrap");
    osmMap = metadata.open_map ? prepareOpenMap(await api("/api/open-map")) : undefined;
    initFormOptions();
    byId("context-limit").textContent = metadata.context.toLocaleString("zh-CN") + " tokens";
    byId("model-context").textContent = metadata.weights.replace(/\.gguf$/, "") + " · " + metadata.context.toLocaleString("zh-CN") + " token";
    const id = sessionStorage.getItem(storageKey);
    if (id) {
      try {
        receive(await api("/api/session/" + id), true);
        return;
      } catch (error) {
        if (error.status !== 404) throw error;
      }
    }
    await create({});
  });
  const weights = metadata?.weights?.replace(/\.gguf$/i, "") || "本地模型";
  setStatus(ok ? "ready" : "error", ok ? weights.replace(/-Q\d.*$/i, "") : "连接失败");
  byId("connection").title = ok ? "本地模型已连接 · " + weights : "本地模型连接失败";
}

byId("retry").addEventListener("click", connect);
byId("utterance").addEventListener("input", controls);
byId("utterance").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!byId("send").disabled) byId("composer").requestSubmit();
  }
});
byId("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = byId("utterance").value.trim();
  if (!text || !session) return;
  if (await perform(() => sendTurn(text), "Qwen3 正在规划")) {
    byId("utterance").value = "";
    controls();
    byId("utterance").focus();
  }
});
byId("reset").addEventListener("click", () => perform(() => create({}, "已新建自由会话")));
for (const example of document.querySelectorAll("[data-prompt]")) {
  example.addEventListener("click", () => {
    byId("utterance").value = example.dataset.prompt;
    byId("utterance").focus();
    controls();
  });
}
const mobile = window.matchMedia("(max-width: 960px)");
const sheet = byId("mobile-sheet");
const sheetBody = byId("sheet-body");
function openSheet(which) {
  const panel = byId(which + "-panel");
  if (sheet.open || !panel) return;
  sheetBody.append(panel);
  sheet.showModal();
  sheetBody.scrollTop = 0;
}
sheet.addEventListener("close", () => {
  const panel = sheetBody.firstElementChild;
  if (panel) byId("workspace").insertBefore(panel, panel.id === "vehicle-panel" ?
    byId("navigation-panel") : document.querySelector(".mobile-bar"));
});
mobile.addEventListener("change", () => { if (sheet.open) sheet.close(); });
for (const item of document.querySelectorAll("[data-sheet]")) {
  item.addEventListener("click", () => openSheet(item.dataset.sheet));
}
function setChatMenu(open) {
  byId("chat-actions").hidden = !open;
  byId("insert").setAttribute("aria-expanded", String(open));
}
byId("insert").addEventListener("click", () => setChatMenu(byId("chat-actions").hidden));
for (const item of document.querySelectorAll("[data-click]")) {
  item.addEventListener("click", () => {
    setChatMenu(false);
    byId("insert").focus();
    byId(item.dataset.click).click();
  });
}
document.addEventListener("click", event => {
  if (!event.target.closest("#insert, #chat-actions")) setChatMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !byId("chat-actions").hidden) {
    setChatMenu(false);
    byId("insert").focus();
  }
});
document.addEventListener("focusin", event => {
  if (!event.target.closest("#insert, #chat-actions")) setChatMenu(false);
});
for (const modal of document.querySelectorAll("dialog")) {
  modal.addEventListener("click", event => {
    if (event.target !== modal) return;
    const rect = modal.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) modal.close();
  });
}
function openSettings() {
  byId("settings-error").hidden = true;
  for (const [key, value] of Object.entries(session.settings)) byId(key).value = value;
  byId("settings-dialog").showModal();
}
byId("open-settings").addEventListener("click", openSettings);
byId("inference-info").addEventListener("click", openSettings);
byId("expand-trace").addEventListener("click", () => {
  const dialog = byId("trace-dialog");
  dialog.append(byId("inspector"));
  dialog.showModal();
});
byId("trace-dialog").addEventListener("close", () => {
  byId("debug-panel").append(byId("inspector"));
  byId("expand-trace").focus({preventScroll: true});
});
byId("navigation-example").addEventListener("click", () => chooseFixture(onOpenMap() ? metadata.open_map.demo_id : "eval-14"));
byId("navigation-map-source").addEventListener("change", async (event) => {
  const map = event.currentTarget.value;
  const ok = await perform(() => create({map}, "已切换地图并新建会话"));
  if (!ok) renderNavigation();
});
for (const view of document.querySelectorAll("[data-workspace]")) {
  view.addEventListener("click", () => setWorkspace(view.dataset.workspace));
}
const navigationCanvas = byId("navigation-canvas");
navigationCanvas.addEventListener("click", pickMapPlace);
byId("map-fit").addEventListener("click", () => {
  fitOpenMap = !fitOpenMap;
  drawMap();
});
new ResizeObserver(drawMap).observe(navigationCanvas.parentElement);
window.addEventListener("popstate", () => setWorkspace(workspaceFromURL(), false));
byId("choose-case").addEventListener("click", () => {
  if (sheet.open) sheet.close();
  renderCaseList();
  byId("case-dialog").showModal();
  byId("case-search").focus();
});
byId("case-search").addEventListener("input", renderCaseList);
byId("case-split").addEventListener("change", renderCaseList);
for (const closer of document.querySelectorAll("[data-close]")) {
  closer.addEventListener("click", () => byId(closer.dataset.close).close());
}
byId("fill-next").addEventListener("click", () => {
  byId("utterance").value = nextScript().text;
  byId("utterance").focus();
  controls();
});
byId("run-next").addEventListener("click", () => perform(() => sendScript(nextScript()), "Qwen3 正在运行用例"));
byId("run-case").addEventListener("click", () => perform(async () => {
  for (let next = nextScript(); next; next = nextScript()) {
    await sendScript(next);
  }
}, "Qwen3 正在运行用例"));
byId("trace-turn").addEventListener("change", (event) => selectTurn(Number(event.target.value)));
for (const item of document.querySelectorAll("[data-view]")) {
  item.addEventListener("click", () => {
    tab = item.dataset.view;
    for (const view of document.querySelectorAll("[data-view]")) view.setAttribute("aria-pressed", String(view === item));
    renderInspector();
  });
}
byId("edit-state").addEventListener("click", editState);
byId("state-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const options = readState(event.currentTarget);
  if (await perform(() => create(options, "已应用模拟初态"))) {
    byId("state-dialog").close();
    if (sheet.open) sheet.close();
  }
});
byId("settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const settings = Object.fromEntries(new FormData(event.currentTarget));
  const scenario = session.fixture ? {case_id: session.fixture.id} : {
    state: editableState(session.initial), disabled_tools: session.disabled_tools,
  };
  if (await perform(() => create({...settings, ...scenario}, "已用所选配置重开场景"))) {
    byId("settings-dialog").close();
    if (sheet.open) sheet.close();
  }
});
byId("export").addEventListener("click", () => {
  const blob = new Blob([json({model: metadata.model, context_tokens: metadata.context, ...session}) + "\n"], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = node("a");
  link.href = url;
  link.download = (session.fixture?.id || "cockpit") + "-" + session.id.slice(0, 8) + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
const carImage = document.querySelector(".vehicle-image");
function vehicleImageStatus() {
  const loaded = carImage.naturalWidth > 0;
  carImage.hidden = !loaded;
  byId("car-fallback").hidden = loaded;
}
carImage.addEventListener("load", vehicleImageStatus);
carImage.addEventListener("error", vehicleImageStatus);
if (carImage.complete) vehicleImageStatus();
setWorkspace(workspaceFromURL(), false);
renderInspector();
connect();
