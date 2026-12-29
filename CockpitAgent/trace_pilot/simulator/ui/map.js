const major = new Set(["motorway", "trunk", "primary", "secondary"]);
const categoryColor = {charging_stations: "#07976e", parking: "#4269d8", coffee: "#a25d36",
  restaurants: "#dc844e", hospital: "#c6474e", hotel: "#7958af", metro: "#32849d"};
const categoryGlyph = {charging_stations: "bolt", parking: "P", coffee: "C", restaurants: "R", hospital: "+", metro: "M"};

function join(context, points, project) {
  if (!points.length) return;
  context.moveTo(...project(points[0]));
  for (const point of points.slice(1)) context.lineTo(...project(point));
}

export class BeijingMap {
  constructor(canvas, choosePlace) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.choosePlace = choosePlace;
    this.center = [116.38, 39.997];
    this.zoom = 1;
    this.zoomBase = 0;
    this.layers = new Set(["charging_stations"]);
    this.targets = [];
    this.drag = null;
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(canvas);
    canvas.addEventListener("pointerdown", (event) => this.pointerDown(event));
    canvas.addEventListener("pointermove", (event) => this.pointerMove(event));
    canvas.addEventListener("pointerup", (event) => this.pointerUp(event));
    canvas.addEventListener("pointercancel", () => { this.drag = null; canvas.classList.remove("dragging"); });
    canvas.addEventListener("wheel", (event) => {
      if (!event.ctrlKey && !event.metaKey && document.activeElement !== canvas) return;
      event.preventDefault();
      this.changeZoom(event.deltaY < 0 ? 1.24 : 1/1.24);
    }, {passive: false});
    canvas.addEventListener("keydown", (event) => this.key(event));
  }

  load(data) {
    this.data = data;
    this.tiles = new Map();
    this.pending = new Set();
    this.failed = new Set();
    this.routes ??= [];
    this.center = data.places[data.origin].point.slice();
    for (const [location_id,name,category,point] of data.markers) {
      data.places[location_id] ??= {location_id,name,category,point};
    }
    this.draw();
  }

  async loadTile(key) {
    if (this.pending.has(key) || this.failed.has(key)) return;
    this.pending.add(key);
    try {
      const response = await fetch("/api/map/"+key,{signal:AbortSignal.timeout(12000)});
      if (!response.ok) throw new Error();
      this.tiles.set(key,await response.json());
      if (this.tiles.size > 80) this.tiles.delete(this.tiles.keys().next().value);
      this.failed.delete(key);
      this.draw();
    } catch {
      this.failed.add(key);
      document.getElementById("map-failure").hidden=false;
      setTimeout(()=>{this.failed.delete(key); this.draw();},4000);
    } finally {this.pending.delete(key);}
  }

  visibleTiles(width,height) {
    const dx = width / this.factor / 1.532, dy = height / this.factor / 2;
    const level = Math.max(dx,dy) > .32 ? 2 : Math.max(dx,dy) > .079 ? 1 : 0;
    const size = this.data.tile_sizes[level], [lon,lat] = this.center;
    const [w,s,e,n] = this.data.bounds;
    const tiles = [];
    for(let i=Math.floor(Math.max(w,lon-dx)/size);i<=Math.floor(Math.min(e,lon+dx)/size);i++) {
      for(let j=Math.floor(Math.max(s,lat-dy)/size);j<=Math.floor(Math.min(n,lat+dy)/size);j++) {
        const key = [level,i,j].join("/");
        if (this.tiles.has(key)) tiles.push(this.tiles.get(key));
        else this.loadTile(key);
      }
    }
    if (!this.failed.size && tiles.length) document.getElementById("map-failure").hidden=true;
    if (this.visibleKey === tiles.map(t=>t.roads.length).join() && this.visible?.every((t,i)=>tiles[i]===t)) return;
    this.visibleKey = tiles.map(t=>t.roads.length).join();
    this.visible = tiles;
    this.roadGroups={back:[],middle:[],major:[]};
    this.data.terrain=[];
    this.tileLabels=[];
    for(const tile of tiles){
      for(const [type,points] of tile.roads){
        const key=major.has(type)?"major": type.includes("link")||type==="tertiary"?"middle":"back";
        this.roadGroups[key].push(points);
      }
      this.data.terrain.push(...tile.terrain);
      this.tileLabels.push(...tile.labels);
    }
  }

  focusPlace(point) {
    this.center=point.slice();
    this.zoomBase=.024; this.zoom=1; this.draw();
  }

  showCity() {
    if(!this.data) return;
    const [w,s,e,n]=this.data.bounds;
    this.center=[(w+e)/2,(s+n)/2];
    this.zoomBase=Math.max((n-s)*1.1,(e-w)*.85*this.canvas.clientHeight/this.canvas.clientWidth);
    this.zoom=1; this.draw();
  }

  setScene({routes = [], waypointIds = [], position, traffic, focused, places = []}, fit = false) {
    Object.assign(this, {routes, waypointIds, position, traffic, focused, resultPlaces: places});
    if (fit) this.home();
    else this.draw();
  }

  home() {
    if (!this.data || !this.canvas.clientHeight) return;
    const points = [this.position, ...this.routes.flatMap((route) => route.geometry || [])].filter(Boolean);
    if (!points.length) points.push(this.data.places[this.data.origin].point);
    const lons = points.map(([lon]) => lon), lats = points.map(([, lat]) => lat);
    const spanX = Math.max(...lons) - Math.min(...lons), spanY = Math.max(...lats) - Math.min(...lats);
    const aspect = this.canvas.clientWidth/Math.max(1,this.canvas.clientHeight);
    this.zoomBase = Math.max(.014, spanY*1.97, spanX*.766*(aspect<1.15?1.75:1.62)/Math.max(.65,aspect));
    this.center = [(Math.max(...lons)+Math.min(...lons))/2 - this.zoomBase*(aspect>1.2?.075:.015),
      (Math.max(...lats)+Math.min(...lats))/2-this.zoomBase*(aspect>1.2?.055:.095)];
    this.zoom = 1;
    this.draw();
  }

  changeZoom(amount) {
    this.zoom = Math.min(this.zoomBase/.003, Math.max(this.zoomBase/.75, this.zoom * amount));
    this.draw();
  }

  toggleLayer(category, on) {
    if (on) this.layers.add(category);
    else this.layers.delete(category);
    this.draw();
  }

  shift(dx, dy) {
    if (!this.factor || !this.data) return;
    const [west, south, east, north] = this.data.bounds;
    this.center[0] = Math.min(east, Math.max(west, this.center[0] - dx / (this.factor * 0.766)));
    this.center[1] = Math.min(north, Math.max(south, this.center[1] + dy / this.factor));
    this.draw();
  }

  pointerDown(event) {
    if (event.button !== 0) return;
    this.canvas.focus({preventScroll: true});
    this.canvas.setPointerCapture(event.pointerId);
    this.drag = {x: event.clientX, y: event.clientY, distance: 0};
  }

  pointerMove(event) {
    if (!this.drag) return;
    const dx = event.clientX - this.drag.x, dy = event.clientY - this.drag.y;
    this.drag.distance += Math.hypot(dx, dy);
    this.drag.x = event.clientX;
    this.drag.y = event.clientY;
    if (this.drag.distance > 4) {
      this.canvas.classList.add("dragging");
      this.shift(dx, dy);
    }
  }

  pointerUp(event) {
    const viewport = this.canvas.getBoundingClientRect();
    if (this.drag?.distance <= 4) {
      const x = event.clientX - viewport.left, y = event.clientY - viewport.top;
      const target = this.targets.findLast((marker) => Math.hypot(marker.x - x, marker.y - y) < 20);
      if (target) this.choosePlace(target.id);
    }
    this.drag = null;
    this.canvas.classList.remove("dragging");
  }

  key(event) {
    const shifts = {ArrowLeft: [55, 0], ArrowRight: [-55, 0], ArrowUp: [0, 55], ArrowDown: [0, -55]};
    if (event.key in shifts) this.shift(...shifts[event.key]);
    else if (event.key === "+" || event.key === "=") this.changeZoom(1.28);
    else if (event.key === "-") this.changeZoom(0.78);
    else if (event.key === "Home") this.home();
    else return;
    event.preventDefault();
  }

  draw() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => this.paint());
  }

  paint() {
    const {canvas, ctx, data} = this;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const density = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * density) || canvas.height !== Math.round(height * density)) {
      canvas.width = Math.round(width * density);
      canvas.height = Math.round(height * density);
    }
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.fillStyle = "#e9edf2";
    ctx.fillRect(0, 0, width, height);
    if (!data) return;
    this.targets = [];
    this.labels = [];
    this.factor = Math.min(height, width / 0.9) * this.zoom / (this.zoomBase || 0.021);
    const project = this.project = ([lon, lat]) => [width / 2 + (lon - this.center[0]) * this.factor * 0.766,
      height / 2 - (lat - this.center[1]) * this.factor];
    this.visibleTiles(width,height);
    this.terrain(project);
    this.roads(project);
    if (this.traffic === "peak") this.lines(data.traffic_lines, 2, "#efa75c9e", project, [5, 4]);
    this.routePaths(project);
    this.landmarks(project, width, height);
    this.markers(project, width, height);
    this.scale(width, height);
  }

  lines(paths, weight, color, project, dash = []) {
    const ctx = this.ctx;
    ctx.lineWidth = weight;
    ctx.strokeStyle = color;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (const points of paths) join(ctx, points, project);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  terrain(project) {
    const {ctx, data} = this;
    for (const [kind, points] of data.terrain) {
      ctx.beginPath();
      join(ctx, points, project);
      const closed = points.length > 3 && points[0].every((value, index) => value === points.at(-1)[index]);
      if (kind === "park" || closed) {
        ctx.closePath();
        ctx.fillStyle = kind === "park" ? "#cbe7d6" : "#afd5f4";
        ctx.fill();
        if (kind === "park") {
          ctx.strokeStyle = "#b4ddc4";
          ctx.lineWidth = 0.7;
          ctx.stroke();
        }
      } else {
        ctx.strokeStyle = "#a9d2f4";
        ctx.lineWidth = 2.9;
        ctx.stroke();
      }
    }
  }

  roads(project) {
    const {back, middle, major: main} = this.roadGroups;
    const zoom = Math.max(.28, Math.min(1.6, this.factor / 27000));
    this.lines(back, 2.8 * zoom, "#fafbfc", project);
    this.lines(middle, 5.8 * zoom, "#d5dce3", project);
    this.lines(middle, 4.3 * zoom, "#ffffff", project);
    this.lines(main, 9.3 * zoom, "#d1d8e1", project);
    this.lines(main, 7.6 * zoom, "#ffffff", project);
  }

  routePaths(project) {
    const paths=(this.routes||[]).map(route=>route.geometry).filter(Boolean);
    if(!paths.length) return;
    const {ctx}=this;
    ctx.save();
    ctx.shadowBlur = 5;
    ctx.shadowColor = "#1a45ab55";
    this.lines(paths, 10, "#ffffff", project);
    ctx.restore();
    this.lines(paths, 7.8, "#1e50df", project);
    this.lines(paths, 4.6, "#4182ff", project);
    for(const points of paths){
      let between=52;
      for(let i=1;i<points.length;i++){
        const [x,y]=project(points[i-1]),[u,v]=project(points[i]);
        const length=Math.hypot(u-x,v-y);
        if (!length) continue;
        for(;between<length;between+=92){
          ctx.save();ctx.translate(x+(u-x)*between/length,y+(v-y)*between/length);
          ctx.rotate(Math.atan2(v-y,u-x));ctx.strokeStyle="white";ctx.lineWidth=1.55;
          ctx.beginPath();ctx.moveTo(-2,-2);ctx.lineTo(.5,0);ctx.lineTo(-2,2);ctx.stroke();ctx.restore();
        }
        between-=length;
      }
    }
  }

  text(text, x, y, color, size = 12, strong = false, reserve = true) {
    const ctx = this.ctx;
    ctx.font = `${strong ? 600 : 500} ${size}px -apple-system, Segoe UI, Microsoft YaHei, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const width = ctx.measureText(text).width + 14;
    if (reserve) {
      if (this.labels.some(([lx, ly, lw]) => Math.abs(lx - x) < (width + lw) / 2 && Math.abs(ly - y) < 17)) return;
      this.labels.push([x, y, width]);
    }
    ctx.lineWidth = 3.2;
    ctx.strokeStyle = "#ffffffed";
    ctx.strokeText(text, x, y);
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }

  landmarks(project, width, height) {
    const inside = ([x, y]) => x > 55 && x < width - 50 && y > 52 && y < height - 35;
    const markers = this.waypointIds || [];
    for (const id of markers) {
      const p = this.data.places[id];
      if (p) {const [x,y]=project(p.point); this.labels.push([x,y,80],[x,y-35,140],[x,y-16,48]);}
    }
    if (this.factor < 5800) {
      for (const [name,lon,lat] of [["海淀区",116.288,39.966],["朝阳区",116.485,39.944],["东城区",116.421,39.916],
         ["丰台区",116.287,39.85],["通州区",116.65,39.9],["大兴区",116.34,39.738],["昌平区",116.227,40.148],
         ["顺义区",116.639,40.124],["西城区",116.349,39.909],["石景山区",116.192,39.913]]) {
        const pt=project([lon,lat]); if (inside(pt)) this.text(name,...pt,"#526178",14,true);
      }
    }
    if (this.factor < 3000) return;
    for (const id of this.data.labels) {
      if (markers.includes(id)) continue;
      const place = this.data.places[id];
      if (!place) continue;
      const point = project(place.point);
      if (inside(point)) this.text(place.name.replace("国家体育场 · ", ""), ...point, "#566478", 12, true);
    }
    for (const [name,x,y,kind] of this.tileLabels){
      const point = project([x,y]);
      if (name.length>13 || !inside(point) || (kind==="education"&&this.factor<17000)) continue;
      if (this.labels.some(([a,b])=> Math.abs(point[0]-a)<93 && Math.abs(point[1]-b)<45)) continue;
      this.text(name,...point,kind==="park"?"#438769":"#65758b",11.5);
    }
  }

  markers(project, width, height) {
    const active = new Set(this.waypointIds || []);
    const visible = ([x, y]) => x > 10 && x < width - 10 && y > 10 && y < height - 10;
    const extra = new Set(this.resultPlaces || []);
    for (const place of Object.values(this.data.places)) {
      const id = place.location_id;
      if (active.has(id) || id === this.focused) continue;
      const category = place.category;
      if (!extra.has(id) && (!this.layers.has(category) || this.factor < 4000)) continue;
      const point = project(place.point);
      const nearStop=[...active,this.focused].some(key=>{
        const p=this.data.places[key];
        if (!p) return false;
        const [x,y]=project(p.point);
        return Math.hypot(x-point[0], y-point[1])<24;
      });
      if (visible(point) && !nearStop && !this.targets.some(t=>Math.hypot(t.x-point[0],t.y-point[1])<25)) this.marker(place, point, false);
    }
    for (const id of new Set([...(this.waypointIds || []).slice(1), this.focused])) {
      const place = this.data.places[id];
      if (place && visible(project(place.point))) this.marker(place, project(place.point), true);
    }
    if (this.position && visible(project(this.position))) {
      const [x, y] = project(this.position);
      const ctx = this.ctx;
      ctx.beginPath(); ctx.arc(x, y, 24, 0, Math.PI * 2); ctx.fillStyle = "#459aff3b"; ctx.fill();
      ctx.beginPath(); ctx.arc(x, y, 14, 0, Math.PI * 2); ctx.fillStyle = "#257cfc"; ctx.fill();
      ctx.strokeStyle = "#e2efff"; ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, y - 6); ctx.lineTo(x + 4.2, y + 5); ctx.lineTo(x, y + 3.3); ctx.lineTo(x - 4.2, y + 5);
      ctx.closePath(); ctx.fillStyle = "#fff"; ctx.fill();
    }
  }

  marker(place, [x, y], important) {
    const ctx=this.ctx;
    const end=important && place.location_id===(this.waypointIds||[]).at(-1);
    const color=end?"#ed554d":categoryColor[place.category] || "#285ef9";
    ctx.save();
    ctx.shadowColor="#1b3a6338";ctx.shadowBlur=7;ctx.shadowOffsetY=2;
    const radius=important?13:10;
    if(end){
      y-=15;
      ctx.beginPath();ctx.moveTo(x,y+17);ctx.bezierCurveTo(x-23,y-3,x-12,y-15,x,y-15);
      ctx.bezierCurveTo(x+12,y-15,x+23,y-3,x,y+17);
    }else{ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);}
    ctx.fillStyle=color;ctx.fill();ctx.strokeStyle="white";ctx.lineWidth=2;ctx.stroke();ctx.restore();
    ctx.fillStyle="#fff";
    const glyph=categoryGlyph[place.category] || "•";
    if (end) {
      ctx.beginPath();ctx.arc(x,y-2,4.5,0,Math.PI*2);ctx.fill();
    } else if (glyph==="bolt"){
      ctx.beginPath();ctx.moveTo(x+2,y-7);ctx.lineTo(x-5,y+1);ctx.lineTo(x,y+1);ctx.lineTo(x-2,y+7);
      ctx.lineTo(x+5,y-1);ctx.lineTo(x,y-1);ctx.closePath();ctx.fill();
    } else {
      ctx.font="bold 11px Segoe UI";ctx.textAlign="center";ctx.textBaseline="middle";ctx.fillText(glyph,x,y+.5);
    }
    if(important){
      const label=place.name.length>15?place.name.slice(0,14)+"…":place.name;
      const w=Math.max(76,label.length*12+22), tx=Math.min(this.canvas.clientWidth-w/2-8,Math.max(w/2+8,x));
      const ty=y<96?y+34:y-34;
      ctx.save();ctx.shadowColor="#0b2b501e";ctx.shadowBlur=10;ctx.shadowOffsetY=2;
      ctx.fillStyle="#fff";ctx.beginPath();ctx.roundRect(tx-w/2,ty-13,w,26,7);ctx.fill();ctx.restore();
      this.text(label,tx,ty,"#22324b",12,true,false);
    }
    this.targets.push({x, y, id: place.location_id});
  }

  scale(width, height) {
    if (width < 470) return;
    const ctx = this.ctx, meters = [25,50,100,200,500,1000,2000,5000,10000].find(n=>n*this.factor/111320>38)||10000;
    const length = this.factor * meters / 111320;
    const x = width - 24, y = height - 32;
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#708199";
    ctx.beginPath(); ctx.moveTo(x - length, y - 4); ctx.lineTo(x - length, y);
    ctx.lineTo(x, y); ctx.lineTo(x, y - 4); ctx.stroke();
    this.text(`${meters} m`, x - length / 2, y - 10, "#536884", 10, false, false);
  }
}
