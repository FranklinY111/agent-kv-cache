# 用本地 OSM 摘录建立可行车的有向路网，为模拟导航提供地点查询和算路。
"""Local navigation simulation backed by a bounded OpenStreetMap extract."""

# 用默认字典为每个有出边的路网节点维护邻接边列表。
from collections import defaultdict
# 把缓存的路线复制后交给会话，避免状态反向修改路网结果。
from copy import deepcopy
# 缓存地点到路网的吸附结果和起终点路线。
from functools import lru_cache
# 读取本地 gzip 压缩的地图快照。
import gzip
# 使用最小堆实现 Dijkstra 搜索的优先队列。
from heapq import heappop, heappush
# 将离线地图快照解析成字典。
import json
# 用三角函数和距离公式估算局部坐标距离。
import math
# 用本文件的位置确定地图数据目录。
from pathlib import Path
# 从 OSM 道路标签解析限速文本。
import re
# 将地图名称与查询文本做一致的字符规范化。
import unicodedata

# 导航工具和其他模拟工具共用车况基类和地点类别。
from trace_pilot.world import CATEGORIES, CockpitWorld


# 自带的 gzip 数据包含北京奥林匹克公园周边路网和地点。
SNAPSHOT = Path(__file__).with_name("data") / "beijing-olympic.osm.json.gz"
# 用固定 ID 让页面可加载实图导航演示。
DEMO_ID = "osm-olympic"
# 周边设施查询使用 2,000 米的直线半径。
SEARCH_RADIUS_M = 2000
# 道路按 OSM 类型指定默认估算速度，单位 km/h。
ROAD_SPEEDS = {
    # 高速、主干路及其连接线的缺省速度。
    "motorway": 80, "motorway_link": 45, "trunk": 65, "trunk_link": 40,
    # 一级和二级城市道路及连接线的缺省速度。
    "primary": 50, "primary_link": 35, "secondary": 40, "secondary_link": 30,
    # 低等级道路及住宅区道路使用较低缺省值。
    "tertiary": 35, "tertiary_link": 30, "unclassified": 25, "residential": 25,
    # 生活街区和服务道路使用 15 km/h。
    "living_street": 15, "service": 15,
}


# 根据两点经纬度估算短距离，结果以米计。
def distance_m(a, b):
    # 用两点平均纬度将经度差换算为与纬度差可比的量。
    latitude = math.radians((a[1] + b[1]) / 2)
    # 对局部坐标差计算欧氏长度，每度近似为 111,320 米。
    return 111320 * math.hypot((a[0] - b[0]) * math.cos(latitude), a[1] - b[1])


# 把查询词和地图名称转换到同一种可比较格式。
def search_key(text):
    # 统一兼容字符、英文大小写，并忽略首尾空白。
    return unicodedata.normalize("NFKC", text).casefold().strip()


# 地图服务对象保存共享的只读数据，并构建查询与路由索引。
class OpenMap:
    # 将数据快照拆成地点、路网和前端绘制用视图。
    def __init__(self, data):
        # 保留原始快照数据，供演示和视图读取。
        self.data = data
        # 保存自由会话的默认出发位置。
        self.origin = data["origin"]
        # 按 OSM 衍生的地点 ID 建索引。
        self.places = {place["id"]: place for place in data["places"]}
        # 生成位置选择和路线回执需要的 ID 到名称映射。
        self.names = {id_: place["name"] for id_, place in self.places.items()}
        # 以路网节点 ID 保存经纬度。
        self.coordinates = {}
        # 从起点节点向可达节点登记带权边。
        self.edges = defaultdict(list)
        # 另外收集允许驶入的节点，供目的地吸附。
        self.arrivals = set()
        # 准备输出给页面的道路几何列表。
        roads = []
        # 遍历离线快照的所有道路记录。
        for road in data["roads"]:
            # 地图渲染会按道路类型设置不同样式。
            kind = road["kind"]
            # 节点第一个值是图中 ID，视图只需要其经纬度。
            points = [node[1:] for node in road["nodes"]]
            # 将类型与几何连线打包成前端记录。
            roads.append([kind, points])
            # 再按车辆通行规则把这条路加入导航图。
            self.add_road(road)
        # 两种初始位置都应在地点表，且路网必须包含可出发的边。
        if not {self.origin, data["demo_origin"]} <= self.places.keys() or not self.edges:
            # 数据缺少关键位置或可行车路网时拒绝启动实图模式。
            raise ValueError("OpenStreetMap snapshot is missing its origin or drivable network")
        # 将服务端索引压成前端可以直接绘图的结构。
        self.view = {
            # 提供地图标题、可视边界和默认位置。
            "title": data["title"], "bounds": data["bounds"], "origin": self.origin,
            # 每个地点提供名称和坐标。
            "places": {id_: [place["name"], place["point"]] for id_, place in self.places.items()},
            # 将道路、地貌与地图文字标注提供给前端。
            "roads": roads, "terrain": data["terrain"], "labels": data["labels"],
            # 随视图传递来源地址和提取日期。
            "source_url": data["source_url"], "data_date": data["data_date"],
            # 保留 OpenStreetMap 的署名和链接。
            "copyright": "© OpenStreetMap contributors", "copyright_url": "https://www.openstreetmap.org/copyright",
        }

    # 离线快照加载作为类方法调用。
    @classmethod
    # 打开项目随附的本地数据。
    def load(cls):
        # 以 UTF-8 文本方式流式解压 gzip 数据。
        with gzip.open(SNAPSHOT, "rt", encoding="utf-8") as source:
            # 解析 JSON 并构造可用路网对象。
            return cls(json.load(source))

    # 把道路拆成路网中的可行驶有向边。
    def add_road(self, road):
        # 道路标签控制车辆访问、方向、速度及收费。
        tags = road["tags"]
        # 按机动车专用到通用权限的顺序取第一个明确标签。
        access = next((tags[key] for key in ("motorcar", "motor_vehicle", "vehicle", "access") if key in tags), "")
        # 排除禁止、私有、专用道路及私人车道。
        if access in ("no", "private", "agricultural", "forestry") or tags.get("service") == "driveway":
            # 此类道路可以留在绘图数据中，算路图不接入其边。
            return
        # 取得 OSM 道路的类别编号。
        kind = road["kind"]
        # 先按分类选择默认速度。
        speed = ROAD_SPEEDS[kind]
        # 优先采用明确的数字限速。
        speed_limit = re.fullmatch(r"(\d{1,3})(?:\s*km/h)?", tags.get("maxspeed", ""))
        # 若有匹配，则尝试取首个捕获组并验证允许的限速区间。
        if speed_limit and 5 <= int(speed_limit[1]) <= 130:
            # 校验通过后才将估算速度替换成标签值。
            speed = int(speed_limit[1])
        # 获取这一段路是否注明单向。
        oneway = tags.get("oneway")
        # 当前离线模型不处理随情况改变的行驶方向。
        if oneway in ("reversible", "alternating"):
            # 跳过可逆或交替通行道路。
            return
        # 显式单向标签可以把边限制为正向。
        forward_only = (oneway in ("yes", "true", "1") or oneway is None
                        # 未声明方向时，高速或环岛按正向单行处理。
                        and (kind == "motorway" or tags.get("junction") in ("roundabout", "circular")))
        # 只有显式 toll=yes 的边才记为收费。
        toll = tags.get("toll") == "yes"
        # 逐对访问连续节点，一个节点对构成一段路。
        for left, right in zip(road["nodes"], road["nodes"][1:]):
            # 取这段路的两个节点 ID。
            start, finish = left[0], right[0]
            # 分别登记两个节点的经纬度。
            self.coordinates[start], self.coordinates[finish] = left[1:], right[1:]
            # 由经纬度算出该段的米数。
            meters = distance_m(left[1:], right[1:])
            # 重合节点的路段长度为零。
            if not meters:
                # 跳过没有距离的边。
                continue
            # 将 km/h 转成 m/s 后，用长度除速度得到秒数。
            seconds = meters * 3.6 / speed
            # 反向单行标签只允许逆着输入节点次序通行。
            if oneway not in ("-1", "reverse"):
                # 正向允许时保存目标节点、距离、用时和收费标志。
                self.edges[start].append((finish, meters, seconds, toll))
                # 把正向终点登记为可驶入的节点。
                self.arrivals.add(finish)
            # 允许逆行于节点次序时同时登记反方向的边。
            if not forward_only:
                # 反向边与正向边共用距离、用时和收费估计。
                self.edges[finish].append((start, meters, seconds, toll))
                # 起点也因这条反向边成为允许驶入的节点。
                self.arrivals.add(start)

    # 为当前会话创建使用此离线地图的模拟车况。
    def world(self, initial):
        # 共享路网，车况仍由单独的世界对象管理。
        return OpenMapWorld(initial, self)

    # 构造随 --open-map 模式可用的导航演示脚本。
    def demo(self):
        # 返回前端可直接载入的用例对象。
        return {
            # 使用实图地图并标记为导航演示。
            "id": DEMO_ID, "split": "demo", "domain": "navigation", "kind": "base", "map": "osm",
            # 从数据指定的演示起点开始。
            "initial": {"current_location": self.data["demo_origin"]}, "turns": [
                # 第一轮查询附近停车场，保留没有活动导航的状态。
                {"text": "找一下附近的停车场，先别导航。"},
                # 第二轮选出一个地点来查看真实路网路线。
                {"text": "第一家，只看看去那里的路线。"},
                # 第三轮从路线回执选择最快线路并启动模拟导航。
                {"text": "最快的那条，现在开始导航。"},
            ],
        }

    # 按名称和当前位置查询少量相近地点。
    def resolve(self, query, current):
        # 统一名称查询的大小写与兼容字符。
        key = search_key(query)
        # 完全匹配和部分匹配分别收集。
        exact, partial = [], []
        # 检查快照中的所有地点。
        for place in self.places.values():
            # 地图正式名和其别名采用同一比较规则。
            labels = [search_key(name) for name in (place["name"], *place["aliases"])]
            # 原话与任一名称完全一致时纳入精确匹配。
            if key in labels:
                # 将该地点加入优先显示的精确结果。
                exact.append(place)
            # 两个字符以上才尝试包含匹配，减少单字误匹配。
            elif len(key) >= 2 and any(key in label for label in labels):
                # 保存部分匹配作为补充结果。
                partial.append(place)
        # 由当前 ID 取得用于排序的坐标。
        current_point = self.places[current]["point"]
        # 优先取存在的完全匹配，否则取部分匹配，两者都按距离排序。
        choices = sorted(exact or partial, key=lambda place: distance_m(current_point, place["point"]))
        # 在同名候选中保留划定场馆范围的 OSM way，供入口去重。
        venues = {p["name"]: p for p in reversed(choices) if p["category"] == "landmark" and p["id"].startswith("osm-w")}
        # A venue outline and its nearby mapped entrances can share the same label.
        # 排除与已匹配主体场馆同名且位于附近的 OSM node。
        choices = [p for p in choices if not (p["id"].startswith("osm-n") and p["name"] in venues
                   # 只有距离不超过 450 米时才当成同一实体的入口。
                   and distance_m(p["point"], venues[p["name"]]["point"]) <= 450)]
        # 对外返回最多三个结果，只提供地点 ID 和名称。
        return [{"location_id": p["id"], "name": p["name"]} for p in choices[:3]]

    # 在一个地点周围按设施类别做离线环形范围查询。
    def nearby(self, center, category):
        # 取得当前搜索中心的坐标。
        origin = self.places[center]["point"]
        # 保留距离及地点，便于先排序后裁剪。
        results = []
        # 检查离线索引里的每个地点。
        for place in self.places.values():
            # 同类别地点才纳入候选，搜索中心本身不重复展示。
            if place["category"] == category and place["id"] != center:
                # 根据点之间直线距离确定是否位于搜索半径内。
                meters = distance_m(origin, place["point"])
                # 允许落在半径边界上的地点。
                if meters <= SEARCH_RADIUS_M:
                    # 保存中心距离和候选地点。
                    results.append((meters, place))
        # 优先按距离排序，距离相同按 ID 稳定排序。
        results.sort(key=lambda item: (item[0], item[1]["id"]))
        # 为每个查询结果返回 ID、名称与类别。
        return [{"location_id": place["id"], "name": place["name"], "category": category,
                 # 最多给三个地点，直线距离四舍五入到两位小数公里。
                 "distance_km": round(meters / 1000, 2)} for meters, place in results[:3]]

    # 最多记住 256 个地点与出入口方向的吸附结果。
    @lru_cache(maxsize=256)
    # 将建筑或停车场的坐标对应到可连通的路网节点。
    def snap_nodes(self, place_id, departure):
        # 取地点的经纬度作为吸附依据。
        point = self.places[place_id]["point"]
        # 出发必须能离开路网节点，抵达必须能沿某条边进入节点。
        nodes = self.edges if departure else self.arrivals
        # 在当前方向可用的节点中取离地点最近者。
        return min(nodes, key=lambda node: distance_m(point, self.coordinates[node]))

    # 以用时或距离为边权执行 Dijkstra 路径搜索。
    def shortest_path(self, start, end, weight):
        # 起点的累计代价为零，入优先队列。
        queue = [(0, start)]
        # 保存每个节点当前已发现的最小代价。
        best = {start: 0}
        # 保存到达该节点时应沿用的上一条边。
        previous = {}
        # 队列中仍有候选节点时继续搜索。
        while queue:
            # 优先扩展累计代价最小的节点。
            cost, node = heappop(queue)
            # 首次弹出终点时最小代价已确定。
            if node == end:
                # 可以结束路网扩展。
                break
            # 遇到已被更低代价替代的队列项时跳过。
            if cost > best[node]:
                # 留给堆中更优的状态处理。
                continue
            # 只遍历从当前节点允许驶出的边。
            for edge in self.edges.get(node, ()):
                # 边的首元素是可进入的下一节点 ID。
                target = edge[0]
                # 带有模拟交通的调用可按路段计算权重。
                candidate = cost + (weight(node, edge) if callable(weight) else edge[weight])
                # 找到比已记录值更短或更快的路径时更新。
                if candidate < best.get(target, math.inf):
                    # 保存新的最优代价。
                    best[target] = candidate
                    # 记录该路线片段的父节点和边。
                    previous[target] = (node, edge)
                    # 让新的候选节点按更新后的代价进入堆。
                    heappush(queue, (candidate, target))
        # 准备按反向收集路径边。
        path = []
        # 从目的节点一直回溯到起点。
        while end != start:
            # 缺少前驱表示没有从该起点抵达终点的路径。
            if end not in previous:
                # 用空路径表示没有可用行驶路段。
                return []
            # 同时拿到前驱节点与连接边，继续向前回溯。
            end, edge = previous[end]
            # 把这条边加入反向路径。
            path.append(edge)
        # 反转为车辆实际行驶顺序。
        return path[::-1]

    # 每个起终点的路线可复用，保留最近 128 项。
    @lru_cache(maxsize=128)
    # 为同一起终点计算最快与较短路线候选。
    def routes(self, start, destination):
        # 起终点必须已知并且互不相同。
        if start == destination or start not in self.places or destination not in self.places:
            # 无效起终点直接返回空路线。
            return []
        # 将起点吸附到可驶出的路网节点。
        a = self.snap_nodes(start, True)
        # 将终点吸附到可驶入的节点。
        b = self.snap_nodes(destination, False)
        # 边元组下标 2 是用时，以它作为最快路径的权重。
        fastest = self.shortest_path(a, b, 2)
        # 找不到最快路线时也没有可返回的路径。
        if not fastest:
            # 返回空列表供 Agent 继续处理。
            return []
        # 边元组下标 1 是距离，用于比较更短的路线。
        shortest = self.shortest_path(a, b, 1)
        # 始终给出可找到的最快路线。
        paths = [("F", "最快路线", fastest)]
        # 较短距离的路线必须存在且与最快路线不同。
        if shortest and shortest != fastest:
            # 用 D 后缀记录额外的较短路线。
            paths.append(("D", "较短路线", shortest))
        # 准备用于工具回执和地图绘制的路线列表。
        result = []
        # 将每条路径转换成稳定的数据对象。
        for suffix, label, edges in paths:
            # 将各边秒数累加后取整。
            seconds = round(sum(edge[2] for edge in edges))
            # 组装当前路线的标识、几何和统计。
            result.append({
                # 拼出起终点与路线类型组成的 ID，同时提供真实地点名称。
                "route_id": f"{start}.{destination}.{suffix}", "label": label, "destination": self.names[destination],
                # 距离用边的米数求和后换算为公里。
                "distance_km": round(sum(edge[1] for edge in edges) / 1000, 2),
                # 页面分钟数至少为一，同时保留以秒为单位的时长。
                "minutes": max(1, round(seconds / 60)), "duration_s": seconds,
                # 有任何路段明示收费即为真，否则状态未知。
                "toll": True if any(edge[3] for edge in edges) else None,
                # 将起点和每条边的终点转换成地图折线。
                "geometry": [self.coordinates[node] for node in (a, *(edge[0] for edge in edges))],
                # 标记路线的离线数据来源。
                "source": "openstreetmap_offline",
            })
        # 返回全部可用路线。
        return result


# 复用普通车况和工具，只针对地图相关动作使用真实离线路网。
class OpenMapWorld(CockpitWorld):
    # 为单个会话绑定自己的车况与共享地图。
    def __init__(self, initial, open_map):
        # 按基类复制本会话初态。
        super().__init__(initial)
        # 保存这一份导航路网引用。
        self.open_map = open_map

    # 对 N2 至 N5 应用实图查询和路线执行逻辑。
    def apply(self, tool, args):
        # 取得会话绑定的地图对象。
        map_ = self.open_map
        # 取出本会话的当前位置。
        current = self.state["current_location"]

        # 地名解析要求一个非空字符串地点。
        if tool == "N2" and args.keys() == {"location"} and isinstance(args["location"], str) and args["location"].strip():
            # 传入当前位置用于距离排序，并给回执标注数据来源。
            return {"locations": map_.resolve(args["location"], current), "source": "openstreetmap_offline"}
        # 周边查询需要中心地点和兴趣点类别。
        if tool == "N3" and args.keys() == {"location_id", "category_poi"}:
            # HERE 统一解释成会话当前定位。
            center = current if args["location_id"] == "HERE" else args["location_id"]
            # 取用于限定周边搜索的类别。
            category = args["category_poi"]
            # 中心和类别都要是已登记的有效字符串。
            if isinstance(center, str) and center in map_.places and isinstance(category, str) and category in CATEGORIES:
                # 返回按指定类别筛选的地点和实际搜索半径。
                return {"places": map_.nearby(center, category), "radius_m": SEARCH_RADIUS_M,
                        # 提醒调用方这些地点距离是直线估计。
                        "distance_kind": "straight_line", "source": "openstreetmap_offline"}
        # 算路调用需要起点与终点的 ID。
        if tool == "N4" and args.keys() == {"start_id", "destination_id"}:
            # 允许以 HERE 表示当前地点。
            start = current if args["start_id"] == "HERE" else args["start_id"]
            # 取得先前搜索或解析得到的终点。
            destination = args["destination_id"]
            # 确认两个标识都是可查询的字符串。
            if isinstance(start, str) and isinstance(destination, str):
                # 复制缓存结果，以便后续会话使用时不影响其他请求。
                return {"routes": deepcopy(map_.routes(start, destination)), "source": "openstreetmap_offline"}
        # 启动导航需要结构正确的字符串路线 ID。
        if tool == "N5" and args.keys() == {"route_id"} and isinstance(args["route_id"], str):
            # 模拟世界已经在导航时维持当前路线。
            if self.state["navigation_destination"]:
                # 返回导航活动中的错误。
                return {"error": "navigation_already_active"}
            # 将路线 ID 拆为起点、目的地和候选后缀。
            parts = args["route_id"].split(".")
            # 格式应为三段，起点还必须与当前实际定位一致。
            if len(parts) == 3 and parts[0] == current:
                # 按原起终点查得真实路线，核对完整路线 ID。
                selected = next((route for route in map_.routes(*parts[:2]) if route["route_id"] == args["route_id"]), None)
                # 唯有能核对的路线才进入状态写入。
                if selected:
                    # 复制路线数据，防止修改算路缓存的共享记录。
                    route = deepcopy(selected)
                    # 同时更新会话导航路线和实际会话目的地。
                    self.state.update(navigation_route=route, navigation_destination=route["destination"])
                    # 回执明确标注是模拟启动，同时传出路线及绘图数据。
                    return {"started": True, "simulated_navigation": True, **route}
        # 实图导航工具如未匹配到有效参数就返回错误。
        if tool in ("N2", "N3", "N4", "N5"):
            # 统一标识离线地图工具参数无效。
            return {"error": "invalid_map_tool_args"}
        # 其他工具继续使用基类的模拟实现。
        return super().apply(tool, args)
