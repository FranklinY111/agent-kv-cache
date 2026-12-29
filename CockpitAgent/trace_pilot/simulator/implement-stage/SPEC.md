# 座舱规划仿真平台

输入是北京城市离线路网、CAR-bench 工具契约、中文跨域场景及 JSON/JSONL 测试集。输出是本地 HTTP 仿真服务和工作台。工具 API 返回执行回执和会话快照。测试集支持按用例隔离和逐轮检查。缓存实验返回基线与候选策略的逐请求数据，可导出 JSON。

启动 `python -X utf8 -B -m trace_pilot.simulator`，验收 `python -X utf8 -B -m unittest discover -s trace_pilot/simulator/tests`。

基线版本是本次开始时的 `CockpitAgent` 工作目录快照，无 Git 仓库。所有业务动作在本地模拟。
