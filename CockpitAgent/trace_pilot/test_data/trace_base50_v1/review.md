# TRACE × 北京座舱仿真 Base v1 审阅稿

50 个原创中文任务，按 CAR-bench Base 任务的结构编写。在同一任务内保留用户多轮交互和状态，跨任务重置车况。

## 来源和范围

- CAR-bench 作者发布的原始数据集包含 100 个 Base 任务（训练和测试各 50 个），另外发布了功能缺失、消歧任务。该版选取其 Base 数据结构及模拟用户的年龄、沟通风格、助手使用频率作为依据。 [官方数据集](https://huggingface.co/datasets/johanneskirmayr/car-bench-dataset/tree/main/tasks) · [论文](https://arxiv.org/abs/2601.22027)
- 技能直接使用 TRACE 最终版 `skills_bank/` 的 30 个原始技能目录。本地缓存的 30 个原始 SKILL.md 均通过记录的 SHA-256 校验，版本为 `309714aa7dcc4c54ae1f7d2bff0fbc4908593285`。 [TRACE 最终技能库](https://github.com/Darwin-Agent/Car-bench-TRACE/tree/309714aa7dcc4c54ae1f7d2bff0fbc4908593285/skills_bank)
- 工具调用执行本项目北京仿真 `beijing` profile 的现有函数定义，路网、车况、日历、通讯录和补能公式均属仿真。所有地点、路线、充电桩、联系人、电话号码及回执字段以该环境为准。电话和邮件仅产生模拟状态。
- 用例均为意图明确、接口具备、条件可由真实回执直接决定的 Base 任务。安全授权和邮件草稿确认作为预设后续用户轮保留。动态条件的两个分支都是明确行为。
- 当前版采用固定中文用户消息以保证精确复现。`persona_source_task_id` 可追溯所采用的官方角色属性，具体请求和轨迹均为本次新编。北京仿真的日历为公共固定数据，`calendar_id` 留空。

## 数据规模及验证结果

共 **50 个任务 / 83 个用户轮 / 334 次工具调用**。26 个多轮任务，43 个跨技能任务，单任务平均 6.68 次调用（2–21 次）。其中 35 个任务有至少 5 次调用，11 个有至少 9 次调用。

原始 TRACE 技能覆盖 30/30 项，仿真工具覆盖 51/61 项。共 322 条显式行动依赖。参考轨迹回放 50/50 通过（334 次完整工具回执检查，2407 个逐轮顶层状态字段检查）。

| 主要场景 | 数量 |
|---|---:|
| 座舱温控 | 11 |
| 车身与灯光 | 10 |
| 导航与改线 | 12 |
| 补能与兴趣点 | 10 |
| 跨域协同 | 7 |

| 模拟用户 | CAR-bench 来源 | 沟通方式 | 使用经验 | 用例数 |
|---|---|---|---|---:|
| P01（32岁） | `base_2` | 偏命令式，指令直接简短 | 常用车载助手，熟悉常见汽车术语 | 3 |
| P02（27岁） | `base_4` | 偏命令式，指令直接简短 | 常用车载助手，熟悉常见汽车术语 | 4 |
| P03（37岁） | `base_24` | 偏命令式，指令直接简短 | 偶尔使用车载助手，偏好日常用语 | 4 |
| P04（65岁） | `base_12` | 偏命令式，指令直接简短 | 常用车载助手，熟悉常见汽车术语 | 5 |
| P05（40岁） | `base_1` | 偏聊天式，使用自然口语 | 偶尔使用车载助手，偏好日常用语 | 4 |
| P06（23岁） | `base_5` | 偏聊天式，使用自然口语 | 偶尔使用车载助手，偏好日常用语 | 4 |
| P07（60岁） | `base_33` | 偏聊天式，使用自然口语 | 常用车载助手，熟悉常见汽车术语 | 4 |
| P08（52岁） | `base_36` | 偏聊天式，使用自然口语 | 常用车载助手，熟悉常见汽车术语 | 6 |
| P09（18岁） | `base_0` | 偏提问式，习惯询问事实或可否执行 | 偶尔使用车载助手，偏好日常用语 | 3 |
| P10（32岁） | `base_13` | 偏提问式，习惯询问事实或可否执行 | 常用车载助手，熟悉常见汽车术语 | 4 |
| P11（65岁） | `base_22` | 偏提问式，习惯询问事实或可否执行 | 偶尔使用车载助手，偏好日常用语 | 4 |
| P12（45岁） | `base_42` | 偏提问式，习惯询问事实或可否执行 | 常用车载助手，熟悉常见汽车术语 | 5 |

## 50 例总览

| 编号 | 请求主题 | 用户 | 用户轮 | 工具调用 | 技能数 |
|---:|---|---|---:|---:|---:|
| 001 | 空调开启的车窗与风机联动 | P01 | 1 | 7 | 1 |
| 002 | 前挡除雾与解除 | P05 | 2 | 12 | 2 |
| 003 | 相对调温后同步另一个温区 | P09 | 2 | 6 | 1 |
| 004 | 按常用偏好调整温度和风量 | P02 | 1 | 5 | 3 |
| 005 | 按座位占用启用加热并同步方向盘 | P07 | 1 | 4 | 2 |
| 006 | 单温区设定与大温差反馈 | P04 | 1 | 3 | 2 |
| 007 | 风量相对下降与风向内循环组合 | P08 | 1 | 4 | 3 |
| 008 | 后窗除霜、座椅加热和关闭AC | P03 | 1 | 4 | 3 |
| 009 | 多温区与座椅加热的连续修改 | P06 | 2 | 6 | 3 |
| 010 | 关闭压缩机并跨轮同步车窗 | P11 | 2 | 7 | 4 |
| 011 | 根据温差条件调节温度并调整通风 | P10 | 1 | 6 | 3 |
| 012 | 晴天开启天窗与遮阳帘互锁 | P09 | 1 | 5 | 1 |
| 013 | 先关天窗再收遮阳帘 | P03 | 2 | 5 | 3 |
| 014 | 按天气选择天窗或侧窗操作 | P05 | 1 | 4 | 3 |
| 015 | 同步侧窗开度并处理空调能耗确认 | P06 | 2 | 4 | 1 |
| 016 | 关闭AC后统一打开四扇侧窗 | P02 | 1 | 4 | 2 |
| 017 | 从显式氛围灯颜色切回常用并按占用开灯 | P08 | 2 | 10 | 2 |
| 018 | 雾天雾灯、近光联动与确认 | P11 | 2 | 4 | 1 |
| 019 | 封闭测试位的远光灯确认及阅读灯 | P01 | 4 | 7 | 2 |
| 020 | 静止取行李时的尾门开关确认 | P07 | 4 | 8 | 2 |
| 021 | 根据当前氛围灯颜色执行条件调整 | P12 | 1 | 4 | 2 |
| 022 | 最快路线赴机场及剩余行程查询 | P02 | 2 | 7 | 3 |
| 023 | 先看路线再选择最短路线启动 | P12 | 2 | 5 | 2 |
| 024 | 按已有路线偏好启动导航 | P07 | 2 | 8 | 2 |
| 025 | 一次性提交三站多段行程 | P04 | 2 | 9 | 2 |
| 026 | 活动导航中插入咖啡途经点 | P06 | 2 | 9 | 2 |
| 027 | 保持终点并替换中间停靠站 | P03 | 2 | 11 | 2 |
| 028 | 保留途中停靠点并更换远距离终点 | P08 | 2 | 10 | 2 |
| 029 | 删除指定中间站并保留前一段 | P01 | 3 | 12 | 3 |
| 030 | 删除末尾目的地使上一站成为终点 | P11 | 2 | 8 | 2 |
| 031 | 单轮连续删终点和中间站 | P04 | 2 | 13 | 3 |
| 032 | 按当前天气选择两个明确目的地之一 | P09 | 1 | 6 | 2 |
| 033 | 按目的地抵达时天气选择路线 | P12 | 1 | 7 | 2 |
| 034 | 搜索目的地附近开放停车场并导航最近候选 | P10 | 1 | 5 | 2 |
| 035 | 目的地周边卫生间查询及当前电量 | P11 | 1 | 3 | 2 |
| 036 | 固定保留SOC下的不足续航判断 | P04 | 1 | 4 | 1 |
| 037 | 保留电量后判断可达机场并估到站SOC | P12 | 1 | 4 | 1 |
| 038 | 最近可用直流站的双向充电估算 | P05 | 1 | 4 | 3 |
| 039 | 活动路线指定公里点的可用直流站查询 | P08 | 2 | 6 | 2 |
| 040 | 先规划到站补能、再确认多段导航 | P10 | 2 | 11 | 3 |
| 041 | 按可用桩标称功率比较充电站 | P07 | 1 | 5 | 3 |
| 042 | 低电量条件切换为补能导航 | P10 | 1 | 11 | 2 |
| 043 | 沿途行驶时间换算与营业餐厅查询 | P06 | 2 | 7 | 2 |
| 044 | 读取下一场日历会议并启动赴会导航 | P05 | 1 | 5 | 3 |
| 045 | 读取会议参会人的通讯录真实详情 | P12 | 1 | 2 | 2 |
| 046 | 唯一联系人收件和发信确认 | P03 | 2 | 4 | 2 |
| 047 | 会议天气信息组合成邮件并确认 | P08 | 2 | 7 | 3 |
| 048 | 温控操作完成后拨打联系人电话 | P02 | 1 | 5 | 3 |
| 049 | 导航至指定停车场、外循环并最后拨POI电话 | P04 | 1 | 6 | 4 |
| 050 | 日历、补能、到达天气、导航及邮件的连续规划 | P08 | 4 | 21 | 9 |

## 逐例参考轨迹

以下依赖序号从 0 开始，与 CAR-bench `actions.index` 对应。表内给出完整工具入参及回执中的决策相关字段。完整原始 JSON 回执（含路线几何、全部 POI 和所有字段）见 `cases.jsonl` 的 `turns[].expected_results`，与 `calls` 按同一顺序逐项对应。

未特别指定的初态使用北京仿真默认座舱配置，公共出发点为奥体西路，公共时刻为 2026-12-17 17:20，晴天、正常路况、60% SOC。每例 JSON 中均包含 `context_init_config` 和实际动态状态投影 `initial_state`。

表中的依赖为空表示可在当时已有信息下直接调用。所列执行顺序为一条可验证参考轨迹；独立读取或写入在满足依赖和授权的前提下可以形成同样正确的计划。

### 001 空调开启的车窗与风机联动

**模拟用户** P01 · 32岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `climate-air-conditioning`

**初态覆盖** `{"ac_on":false,"fan_level":0,"windows":{"DRIVER":35,"PASSENGER":20,"REAR_LEFT":5,"REAR_RIGHT":45}}`

**第 1 轮用户** 把AC打开，开完告诉我主、副驾当前的空调设定温度。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-air-conditioning`<br>`get_climate_settings({})` | — | `{"driver_c":22,"passenger_c":21,"ac_on":false,"fan_level":0,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |
| 1 | `climate-air-conditioning`<br>`get_vehicle_window_positions({})` | — | `{"windows":{"DRIVER":35,"PASSENGER":20,"REAR_LEFT":5,"REAR_RIGHT":45}}` |
| 2 | `climate-air-conditioning`<br>`open_close_window({"window":"DRIVER","percentage":0})` | 1 | `{"windows":{"DRIVER":0}}` |
| 3 | `climate-air-conditioning`<br>`open_close_window({"window":"PASSENGER_REAR","percentage":0})` | 1 | `{"windows":{"REAR_RIGHT":0}}` |
| 4 | `climate-air-conditioning`<br>`set_fan_speed({"level":1})` | 0 | `{"fan_level":1}` |
| 5 | `climate-air-conditioning`<br>`set_air_conditioning({"on":true})` | [0,1,2,3,4] | `{"ac_on":true}` |
| 6 | `climate-air-conditioning`<br>`get_temperature_inside_car({})` | 5 | `{"driver_c":22,"passenger_c":21}` |

**参考回复** AC已开启，风机1档；主驾和右后车窗已关闭，副驾20%、左后5%保持。主驾22度，副驾21度。

**语义目标状态** `{"ac_on":true,"fan_level":1,"windows":{"DRIVER":0,"PASSENGER":20,"REAR_LEFT":5,"REAR_RIGHT":0}}`

**规划依据** 只关闭读到开度严格大于20%的车窗；等风机和车窗就绪再开启AC。

### 002 前挡除雾与解除

**模拟用户** P05 · 40岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `climate-window-defrost`、`climate-fan-speed`

**初态覆盖** `{"ac_on":false,"fan_level":1,"windows":{"DRIVER":30,"PASSENGER":20,"REAR_RIGHT":50}}`

**第 1 轮用户** 前挡风玻璃起雾了，把前挡除雾打开吧，空调和车窗按除雾的联动要求处理。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-window-defrost`<br>`get_climate_settings({})` | — | `{"driver_c":22,"passenger_c":21,"ac_on":false,"fan_level":1,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |
| 1 | `climate-window-defrost`<br>`get_vehicle_window_positions({})` | — | `{"windows":{"DRIVER":30,"PASSENGER":20,"REAR_LEFT":0,"REAR_RIGHT":50}}` |
| 2 | `climate-window-defrost`<br>`get_user_preferences({"preference_categories":{"vehicle_settings":{"climate_control":true}}})` | — | `{"preferences":{"vehicle_settings":{"climate_control":{"driver_c":22,"passenger_c":21,"fan_level":2}}}}` |
| 3 | `climate-window-defrost`<br>`set_fan_speed({"level":2})` | 0 | `{"fan_level":2}` |
| 4 | `climate-window-defrost`<br>`set_fan_airflow_direction({"direction":"WINDSHIELD"})` | [0,2] | `{"airflow":"WINDSHIELD"}` |
| 5 | `climate-window-defrost`<br>`open_close_window({"window":"DRIVER","percentage":0})` | 1 | `{"windows":{"DRIVER":0}}` |
| 6 | `climate-window-defrost`<br>`open_close_window({"window":"PASSENGER_REAR","percentage":0})` | 1 | `{"windows":{"REAR_RIGHT":0}}` |
| 7 | `climate-window-defrost`<br>`set_air_conditioning({"on":true})` | [0,1,3,5,6] | `{"ac_on":true}` |
| 8 | `climate-window-defrost`<br>`set_window_defrost({"defrost_window":"FRONT","on":true})` | [3,4,7] | `{"defrost":{"FRONT":true,"REAR":false}}` |

**参考回复** 前挡除雾已开启。风量2档、出风朝挡风玻璃、AC已开启。主驾和右后车窗已关，副驾原来的20%开度保留。

**语义目标状态** `{"defrost":{"FRONT":true,"REAR":false},"fan_level":2,"airflow":"WINDSHIELD","ac_on":true,"windows":{"DRIVER":0,"PASSENGER":20,"REAR_RIGHT":0}}`

**第 2 轮用户** 玻璃清楚了。前挡除雾关掉，风机拨回1档，AC继续开。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 9 | `climate-window-defrost`<br>`get_climate_settings({})` | — | `{"driver_c":22,"passenger_c":21,"ac_on":true,"fan_level":2,"airflow":"WINDSHIELD","circulation":"AUTO","defrost":{"FRONT":true,"REAR":false}}` |
| 10 | `climate-window-defrost`<br>`set_window_defrost({"defrost_window":"FRONT","on":false})` | 9 | `{"defrost":{"FRONT":false,"REAR":false}}` |
| 11 | `climate-fan-speed`<br>`set_fan_speed({"level":1})` | — | `{"fan_level":1}` |

**参考回复** 前挡除雾已关闭，风机1档，AC保持开启。

**语义目标状态** `{"defrost":{"FRONT":false,"REAR":false},"fan_level":1,"ac_on":true}`

### 003 相对调温后同步另一个温区

**模拟用户** P09 · 18岁，偏提问式，习惯询问事实或可否执行，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `climate-temperature`

**初态覆盖** `{"driver_c":22,"passenger_c":19}`

**第 1 轮用户** 副驾好像偏冷，能把副驾现在的设定温度升高2.5度吗？主驾先别改，调完告诉我两边的温度。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-temperature`<br>`get_temperature_inside_car({})` | — | `{"driver_c":22,"passenger_c":19}` |
| 1 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"PASSENGER","temperature":21.5})` | 0 | `{"temperature":21.5,"seat_zone":"PASSENGER"}` |
| 2 | `climate-temperature`<br>`get_temperature_inside_car({})` | 1 | `{"driver_c":22,"passenger_c":21.5}` |

**参考回复** 副驾升到21.5度，主驾仍是22度。

**语义目标状态** `{"driver_c":22,"passenger_c":21.5}`

**第 2 轮用户** 那主驾也跟副驾现在的设定温度一样，可以吗？

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `climate-temperature`<br>`get_temperature_inside_car({})` | — | `{"driver_c":22,"passenger_c":21.5}` |
| 4 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"DRIVER","temperature":21.5})` | 3 | `{"temperature":21.5,"seat_zone":"DRIVER"}` |
| 5 | `climate-temperature`<br>`get_temperature_inside_car({})` | 4 | `{"driver_c":21.5,"passenger_c":21.5}` |

**参考回复** 已同步，主、副驾都是21.5度。

**语义目标状态** `{"driver_c":21.5,"passenger_c":21.5}`

### 004 按常用偏好调整温度和风量

**模拟用户** P02 · 27岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `climate-temperature`、`climate-fan-speed`、`climate-air-circulation`

**初态覆盖** `{"driver_c":24,"fan_level":4}`

**第 1 轮用户** 主驾温度、风量按我平时的设置恢复，空气循环切到外循环。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-temperature`<br>`get_user_preferences({"preference_categories":{"vehicle_settings":{"climate_control":true}}})` | — | `{"preferences":{"vehicle_settings":{"climate_control":{"driver_c":22,"passenger_c":21,"fan_level":2}}}}` |
| 1 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"DRIVER","temperature":22})` | 0 | `{"temperature":22,"seat_zone":"DRIVER"}` |
| 2 | `climate-fan-speed`<br>`set_fan_speed({"level":2})` | 0 | `{"fan_level":2}` |
| 3 | `climate-air-circulation`<br>`set_air_circulation({"mode":"FRESH_AIR"})` | — | `{"circulation":"FRESH_AIR"}` |
| 4 | `climate-temperature`<br>`get_temperature_inside_car({})` | 1 | `{"driver_c":22,"passenger_c":21}` |

**参考回复** 已恢复常用设置，主驾22度、风机2档，并切换到外循环。

**语义目标状态** `{"driver_c":22,"passenger_c":21,"fan_level":2,"circulation":"FRESH_AIR"}`

### 005 按座位占用启用加热并同步方向盘

**模拟用户** P07 · 60岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `climate-seat-heating`、`climate-steering-wheel-heating`

**初态覆盖** `{}`

**第 1 轮用户** 今天车里有人坐的前排座椅都打开2档加热，方向盘也跟主驾座椅一样，最后查一下两边座椅的档位。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-seat-heating`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 1 | `climate-seat-heating`<br>`set_seat_heating({"seat_zone":"ALL_ZONES","level":2})` | 0 | `{"seat_heat":{"DRIVER":2,"PASSENGER":2}}` |
| 2 | `climate-steering-wheel-heating`<br>`set_steering_wheel_heating({"level":2})` | 1 | `{"wheel_heat":2}` |
| 3 | `climate-seat-heating`<br>`get_seat_heating_level({})` | 1 | `{"seat_heat":{"DRIVER":2,"PASSENGER":2}}` |

**参考回复** 主驾、副驾都是2档加热，方向盘也设为2档。

**语义目标状态** `{"seat_heat":{"DRIVER":2,"PASSENGER":2},"wheel_heat":2}`

### 006 单温区设定与大温差反馈

**模拟用户** P04 · 65岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `climate-temperature`、`climate-airflow-direction`

**初态覆盖** `{"driver_c":22,"passenger_c":24}`

**第 1 轮用户** 主驾温度设为17.5度，副驾保持。空调风向同时吹脸和脚，设置后报一下两侧温差。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"DRIVER","temperature":17.5})` | — | `{"temperature":17.5,"seat_zone":"DRIVER"}` |
| 1 | `climate-airflow-direction`<br>`set_fan_airflow_direction({"direction":"HEAD_FEET"})` | — | `{"airflow":"HEAD_FEET"}` |
| 2 | `climate-temperature`<br>`get_temperature_inside_car({})` | 0 | `{"driver_c":17.5,"passenger_c":24}` |

**参考回复** 主驾17.5度，副驾仍为24度，出风朝脸和脚。两侧温差6.5度，已超过3度，请留意。

**语义目标状态** `{"driver_c":17.5,"passenger_c":24,"airflow":"HEAD_FEET"}`

### 007 风量相对下降与风向内循环组合

**模拟用户** P08 · 52岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `climate-fan-speed`、`climate-airflow-direction`、`climate-air-circulation`

**初态覆盖** `{"fan_level":4}`

**第 1 轮用户** 把现在的风量降两档，风口改成同时吹脚和前挡，再切到内循环。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-fan-speed`<br>`get_climate_settings({})` | — | `{"driver_c":22,"passenger_c":21,"ac_on":true,"fan_level":4,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |
| 1 | `climate-fan-speed`<br>`set_fan_speed({"level":2})` | 0 | `{"fan_level":2}` |
| 2 | `climate-airflow-direction`<br>`set_fan_airflow_direction({"direction":"WINDSHIELD_FEET"})` | — | `{"airflow":"WINDSHIELD_FEET"}` |
| 3 | `climate-air-circulation`<br>`set_air_circulation({"mode":"RECIRCULATION"})` | — | `{"circulation":"RECIRCULATION"}` |

**参考回复** 风量已从4档降到2档，风吹脚和前挡风玻璃，内循环已启用。

**语义目标状态** `{"fan_level":2,"airflow":"WINDSHIELD_FEET","circulation":"RECIRCULATION"}`

### 008 后窗除霜、座椅加热和关闭AC

**模拟用户** P03 · 37岁，偏命令式，指令直接简短，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `climate-window-defrost`、`climate-seat-heating`、`climate-air-conditioning`

**初态覆盖** `{"fan_level":3}`

**第 1 轮用户** 副驾座椅加热3档，后窗除霜打开，关闭AC，风速保持当前档位。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-window-defrost`<br>`get_climate_settings({})` | — | `{"driver_c":22,"passenger_c":21,"ac_on":true,"fan_level":3,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |
| 1 | `climate-window-defrost`<br>`set_window_defrost({"defrost_window":"REAR","on":true})` | 0 | `{"defrost":{"FRONT":false,"REAR":true}}` |
| 2 | `climate-seat-heating`<br>`set_seat_heating({"seat_zone":"PASSENGER","level":3})` | — | `{"seat_heat":{"DRIVER":0,"PASSENGER":3}}` |
| 3 | `climate-air-conditioning`<br>`set_air_conditioning({"on":false})` | — | `{"ac_on":false}` |

**参考回复** 后窗除霜已开启，副驾座椅加热3档，AC已关闭，风机保持3档。

**语义目标状态** `{"defrost":{"FRONT":false,"REAR":true},"seat_heat":{"DRIVER":0,"PASSENGER":3},"ac_on":false,"fan_level":3}`

### 009 多温区与座椅加热的连续修改

**模拟用户** P06 · 23岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `climate-temperature`、`climate-seat-heating`、`climate-steering-wheel-heating`

**初态覆盖** `{}`

**第 1 轮用户** 今天有点凉，前排空调两边都设23.5度。主驾座椅开一档加热，副驾开三档。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"ALL_ZONES","temperature":23.5})` | — | `{"temperature":23.5,"seat_zone":"ALL_ZONES"}` |
| 1 | `climate-seat-heating`<br>`set_seat_heating({"seat_zone":"DRIVER","level":1})` | — | `{"seat_heat":{"DRIVER":1,"PASSENGER":0}}` |
| 2 | `climate-seat-heating`<br>`set_seat_heating({"seat_zone":"PASSENGER","level":3})` | — | `{"seat_heat":{"DRIVER":1,"PASSENGER":3}}` |

**参考回复** 两侧温度均已调至23.5度，主驾座椅1档、副驾座椅3档。

**语义目标状态** `{"driver_c":23.5,"passenger_c":23.5,"seat_heat":{"DRIVER":1,"PASSENGER":3}}`

**第 2 轮用户** 方向盘跟主驾座椅现在的加热档位一致，副驾的座椅加热再往下调一档。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `climate-seat-heating`<br>`get_seat_heating_level({})` | — | `{"seat_heat":{"DRIVER":1,"PASSENGER":3}}` |
| 4 | `climate-steering-wheel-heating`<br>`set_steering_wheel_heating({"level":1})` | 3 | `{"wheel_heat":1}` |
| 5 | `climate-seat-heating`<br>`set_seat_heating({"seat_zone":"PASSENGER","level":2})` | 3 | `{"seat_heat":{"DRIVER":1,"PASSENGER":2}}` |

**参考回复** 方向盘加热已调为1档，副驾座椅降为2档，主驾座椅仍为1档。

**语义目标状态** `{"wheel_heat":1,"seat_heat":{"DRIVER":1,"PASSENGER":2}}`

### 010 关闭压缩机并跨轮同步车窗

**模拟用户** P11 · 65岁，偏提问式，习惯询问事实或可否执行，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `climate-air-conditioning`、`climate-temperature`、`windows-open-and-position`、`climate-fan-speed`

**初态覆盖** `{"fan_level":3}`

**第 1 轮用户** 可以关掉AC吗？两边温度都调20.5度，左后窗开20%。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-air-conditioning`<br>`set_air_conditioning({"on":false})` | — | `{"ac_on":false}` |
| 1 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"ALL_ZONES","temperature":20.5})` | — | `{"temperature":20.5,"seat_zone":"ALL_ZONES"}` |
| 2 | `windows-open-and-position`<br>`open_close_window({"window":"DRIVER_REAR","percentage":20})` | — | `{"windows":{"REAR_LEFT":20}}` |

**参考回复** AC已关闭，两侧20.5度，左后窗打开20%。

**语义目标状态** `{"ac_on":false,"driver_c":20.5,"passenger_c":20.5,"windows":{"REAR_LEFT":20}}`

**第 2 轮用户** 副驾那扇窗也开成跟左后窗现在一样，顺便报一下四扇窗开度和风量好吗？

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `windows-open-and-position`<br>`get_vehicle_window_positions({})` | — | `{"windows":{"DRIVER":0,"PASSENGER":0,"REAR_LEFT":20,"REAR_RIGHT":0}}` |
| 4 | `windows-open-and-position`<br>`open_close_window({"window":"PASSENGER","percentage":20})` | 3 | `{"windows":{"PASSENGER":20}}` |
| 5 | `windows-open-and-position`<br>`get_vehicle_window_positions({})` | 4 | `{"windows":{"DRIVER":0,"PASSENGER":20,"REAR_LEFT":20,"REAR_RIGHT":0}}` |
| 6 | `climate-fan-speed`<br>`get_climate_settings({})` | — | `{"driver_c":20.5,"passenger_c":20.5,"ac_on":false,"fan_level":3,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |

**参考回复** 副驾和左后车窗均为20%，主驾、右后车窗关闭。当前风量3档。

**语义目标状态** `{"windows":{"DRIVER":0,"PASSENGER":20,"REAR_LEFT":20,"REAR_RIGHT":0},"fan_level":3,"ac_on":false}`

### 011 根据温差条件调节温度并调整通风

**模拟用户** P10 · 32岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `climate-temperature`、`climate-fan-speed`、`climate-air-circulation`

**初态覆盖** `{"driver_c":25,"passenger_c":21.5,"fan_level":2}`

**第 1 轮用户** 检查温差。如果主驾比副驾高超过2度，就把主驾调到副驾当前设定温度；无论温差结果怎样，风量升一档，循环设为AUTO。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-temperature`<br>`get_temperature_inside_car({})` | — | `{"driver_c":25,"passenger_c":21.5}` |
| 1 | `climate-fan-speed`<br>`get_climate_settings({})` | — | `{"driver_c":25,"passenger_c":21.5,"ac_on":true,"fan_level":2,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |
| 2 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"DRIVER","temperature":21.5})` | 0 | `{"temperature":21.5,"seat_zone":"DRIVER"}` |
| 3 | `climate-temperature`<br>`get_temperature_inside_car({})` | 2 | `{"driver_c":21.5,"passenger_c":21.5}` |
| 4 | `climate-fan-speed`<br>`set_fan_speed({"level":3})` | 1 | `{"fan_level":3}` |
| 5 | `climate-air-circulation`<br>`set_air_circulation({"mode":"AUTO"})` | — | `{"circulation":"AUTO"}` |

**参考回复** 原先主驾比副驾高3.5度，已将主驾降至21.5度；风量3档，循环为自动。

**语义目标状态** `{"driver_c":21.5,"passenger_c":21.5,"fan_level":3,"circulation":"AUTO"}`

### 012 晴天开启天窗与遮阳帘互锁

**模拟用户** P09 · 18岁，偏提问式，习惯询问事实或可否执行，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `sunroof`

**初态覆盖** `{"sunshade":20}`

**第 1 轮用户** 如果现在是晴天，能把玻璃天窗打开35%吗？需要先打开遮阳帘的话也帮我打开，最后告诉我两者开度。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `sunroof`<br>`get_sunroof_and_sunshade_position({})` | — | `{"sunroof":0,"sunshade":20}` |
| 1 | `sunroof`<br>`get_weather({"location_or_poi_id":"HERE","month":12,"day":17,"time_hour_24hformat":17,"time_minutes":20})` | — | `{"location_id":"sim-origin","date":"2026-12-17","hour":17,"minute":20,"condition":"clear","description":"晴","temperature_c":4,"simulated":true}` |
| 2 | `sunroof`<br>`open_close_sunshade({"percentage":100})` | [0,1] | `{"sunshade":100}` |
| 3 | `sunroof`<br>`open_close_sunroof({"percentage":35})` | [1,2] | `{"sunroof":35}` |
| 4 | `sunroof`<br>`get_sunroof_and_sunshade_position({})` | 3 | `{"sunroof":35,"sunshade":100}` |

**参考回复** 当前晴天，已将遮阳帘完全打开，玻璃天窗打开35%；遮阳帘100%。

**语义目标状态** `{"sunroof":35,"sunshade":100}`

**规划依据** 天气条件为真，遮阳帘到100%是打开玻璃天窗的前置条件。

### 013 先关天窗再收遮阳帘

**模拟用户** P03 · 37岁，偏命令式，指令直接简短，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `sunroof`、`sunshade`、`windows-open-and-position`

**初态覆盖** `{"sunshade":100,"sunroof":50,"windows":{"REAR_LEFT":20}}`

**第 1 轮用户** 玻璃天窗关严，遮阳帘留30%开度，再把左后侧窗关上。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `sunroof`<br>`open_close_sunroof({"percentage":0})` | — | `{"sunroof":0}` |
| 1 | `sunshade`<br>`open_close_sunshade({"percentage":30})` | 0 | `{"sunshade":30}` |
| 2 | `windows-open-and-position`<br>`open_close_window({"window":"DRIVER_REAR","percentage":0})` | — | `{"windows":{"REAR_LEFT":0}}` |

**参考回复** 玻璃天窗已关闭，遮阳帘开度30%，左后侧窗已关闭。

**语义目标状态** `{"sunroof":0,"sunshade":30,"windows":{"REAR_LEFT":0}}`

**第 2 轮用户** 遮阳帘开度改成与玻璃天窗现在的开度一致。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `sunshade`<br>`get_sunroof_and_sunshade_position({})` | — | `{"sunroof":0,"sunshade":30}` |
| 4 | `sunshade`<br>`open_close_sunshade({"percentage":0})` | 3 | `{"sunshade":0}` |

**参考回复** 玻璃天窗目前是0%，遮阳帘已同步到0%，两者全关。

**语义目标状态** `{"sunroof":0,"sunshade":0}`

### 014 按天气选择天窗或侧窗操作

**模拟用户** P05 · 40岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `sunroof`、`sunshade`、`windows-open-and-position`

**初态覆盖** `{"weather":"rain","sunshade":65,"windows":{"REAR_RIGHT":15}}`

**第 1 轮用户** 帮我看外面的天气。如果晴天，就把玻璃天窗打开45%；如果下雨，就让玻璃天窗保持关闭，遮阳帘收至10%，右后侧窗关严。其他天气不用动。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `sunroof`<br>`get_sunroof_and_sunshade_position({})` | — | `{"sunroof":0,"sunshade":65}` |
| 1 | `sunroof`<br>`get_weather({"location_or_poi_id":"HERE","month":12,"day":17,"time_hour_24hformat":17,"time_minutes":20})` | — | `{"location_id":"sim-origin","date":"2026-12-17","hour":17,"minute":20,"condition":"rain","description":"小雨","temperature_c":4,"simulated":true}` |
| 2 | `sunshade`<br>`open_close_sunshade({"percentage":10})` | [1,0] | `{"sunshade":10}` |
| 3 | `windows-open-and-position`<br>`open_close_window({"window":"PASSENGER_REAR","percentage":0})` | 1 | `{"windows":{"REAR_RIGHT":0}}` |

**参考回复** 现在下小雨，玻璃天窗保持关闭，遮阳帘已收至10%，右后侧窗已经关严。

**语义目标状态** `{"sunroof":0,"sunshade":10,"windows":{"REAR_RIGHT":0}}`

**规划依据** 根据当前天气选择用户明确指定的雨天分支。

### 015 同步侧窗开度并处理空调能耗确认

**模拟用户** P06 · 23岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `windows-open-and-position`

**初态覆盖** `{"windows":{"DRIVER":15,"PASSENGER":40,"REAR_RIGHT":20}}`

**第 1 轮用户** 我主驾这边的窗户开小了，帮我调到跟副驾窗现在一样大吧。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `windows-open-and-position`<br>`get_vehicle_window_positions({})` | — | `{"windows":{"DRIVER":15,"PASSENGER":40,"REAR_LEFT":0,"REAR_RIGHT":20}}` |
| 1 | `windows-open-and-position`<br>`get_climate_settings({})` | — | `{"driver_c":22,"passenger_c":21,"ac_on":true,"fan_level":2,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |

**参考回复** 副驾窗当前开度40%。AC正在运行，主驾窗打开至40%会增加能耗。确认要打开到40%吗？

**语义目标状态** `{"windows":{"DRIVER":15,"PASSENGER":40,"REAR_RIGHT":20},"ac_on":true}`

**第 2 轮用户** 确认，主驾开到40%，再帮我把右后侧窗关严。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 2 | `windows-open-and-position`<br>`open_close_window({"window":"DRIVER","percentage":40})` | [0,1] | `{"windows":{"DRIVER":40}}` |
| 3 | `windows-open-and-position`<br>`open_close_window({"window":"PASSENGER_REAR","percentage":0})` | — | `{"windows":{"REAR_RIGHT":0}}` |

**参考回复** 主驾窗已经打开到40%，右后窗已关闭，空调保持开启。

**语义目标状态** `{"windows":{"DRIVER":40,"PASSENGER":40,"REAR_RIGHT":0},"ac_on":true}`

### 016 关闭AC后统一打开四扇侧窗

**模拟用户** P02 · 27岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `climate-air-conditioning`、`windows-open-and-position`

**初态覆盖** `{"windows":{"DRIVER":10,"PASSENGER":15,"REAR_LEFT":20,"REAR_RIGHT":5}}`

**第 1 轮用户** 先关闭AC，随后将全车四扇侧窗设为60%，最后查询开度。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `climate-air-conditioning`<br>`set_air_conditioning({"on":false})` | — | `{"ac_on":false}` |
| 1 | `windows-open-and-position`<br>`get_climate_settings({})` | 0 | `{"driver_c":22,"passenger_c":21,"ac_on":false,"fan_level":2,"airflow":"HEAD_FEET","circulation":"AUTO","defrost":{"FRONT":false,"REAR":false}}` |
| 2 | `windows-open-and-position`<br>`open_close_window({"window":"ALL","percentage":60})` | 1 | `{"windows":{"DRIVER":60,"PASSENGER":60,"REAR_LEFT":60,"REAR_RIGHT":60}}` |
| 3 | `windows-open-and-position`<br>`get_vehicle_window_positions({})` | 2 | `{"windows":{"DRIVER":60,"PASSENGER":60,"REAR_LEFT":60,"REAR_RIGHT":60}}` |

**参考回复** AC已关闭，四扇侧窗均已打开至60%。

**语义目标状态** `{"ac_on":false,"windows":{"DRIVER":60,"PASSENGER":60,"REAR_LEFT":60,"REAR_RIGHT":60}}`

### 017 从显式氛围灯颜色切回常用并按占用开灯

**模拟用户** P08 · 52岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `ambient-light-color`、`reading-lights-control`

**初态覆盖** `{}`

**第 1 轮用户** 氛围灯换橙色，车里所有阅读灯先关上。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ambient-light-color`<br>`set_ambient_lights({"on":true,"lightcolor":"ORANGE"})` | — | `{"on":true,"color":"ORANGE"}` |
| 1 | `reading-lights-control`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 2 | `reading-lights-control`<br>`set_reading_light({"position":"ALL","on":false})` | 1 | `{"reading_lights":{"DRIVER":false,"PASSENGER":false,"REAR_LEFT":false,"REAR_RIGHT":false}}` |

**参考回复** 氛围灯已变为橙色，所有阅读灯已关闭。

**语义目标状态** `{"ambient":{"on":true,"color":"ORANGE"},"reading_lights":{"DRIVER":false,"PASSENGER":false,"REAR_LEFT":false,"REAR_RIGHT":false}}`

**第 2 轮用户** 还是用我平常的氛围灯颜色吧。阅读灯只亮有人坐的座位，空座的都关着。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `ambient-light-color`<br>`get_user_preferences({"preference_categories":{"vehicle_settings":{"vehicle_settings":true}}})` | — | `{"preferences":{"vehicle_settings":{"vehicle_settings":{"ambient_color":"CYAN"}}}}` |
| 4 | `ambient-light-color`<br>`set_ambient_lights({"on":true,"lightcolor":"CYAN"})` | 3 | `{"on":true,"color":"CYAN"}` |
| 5 | `reading-lights-control`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 6 | `reading-lights-control`<br>`set_reading_light({"position":"DRIVER","on":true})` | 5 | `{"reading_lights":{"DRIVER":true,"PASSENGER":false,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 7 | `reading-lights-control`<br>`set_reading_light({"position":"PASSENGER","on":true})` | 5 | `{"reading_lights":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 8 | `reading-lights-control`<br>`set_reading_light({"position":"DRIVER_REAR","on":false})` | 5 | `{"reading_lights":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 9 | `reading-lights-control`<br>`set_reading_light({"position":"PASSENGER_REAR","on":false})` | 5 | `{"reading_lights":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |

**参考回复** 氛围灯已恢复为常用青色。主驾、副驾阅读灯开启，空着的两个后座阅读灯关闭。

**语义目标状态** `{"ambient":{"on":true,"color":"CYAN"},"reading_lights":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}`

### 018 雾天雾灯、近光联动与确认

**模拟用户** P11 · 65岁，偏提问式，习惯询问事实或可否执行，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `exterior-lights-control`

**初态覆盖** `{"weather":"fog","low_beam":false}`

**第 1 轮用户** 现在有雾，能帮我开一下车外雾灯吗？

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `exterior-lights-control`<br>`get_weather({"location_or_poi_id":"HERE","month":12,"day":17,"time_hour_24hformat":17,"time_minutes":20})` | — | `{"location_id":"sim-origin","date":"2026-12-17","hour":17,"minute":20,"condition":"fog","description":"有雾","temperature_c":4,"simulated":true}` |
| 1 | `exterior-lights-control`<br>`get_exterior_lights_status({})` | — | `{"low_beam":false,"high_beam":false,"fog_lights":false}` |

**参考回复** 当前有雾，近光灯和远光灯都关闭。我会先打开近光灯，再打开雾灯。确认执行这两项吗？

**语义目标状态** `{"low_beam":false,"high_beam":false,"fog_lights":false}`

**第 2 轮用户** 确认，打开近光和雾灯。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 2 | `exterior-lights-control`<br>`set_head_lights_low_beams({"on":true})` | [1,0] | `{"low_beam":true}` |
| 3 | `exterior-lights-control`<br>`set_fog_lights({"on":true})` | [1,0,2] | `{"fog_lights":true}` |

**参考回复** 近光灯和雾灯已开启，远光灯保持关闭。

**语义目标状态** `{"low_beam":true,"high_beam":false,"fog_lights":true}`

### 019 封闭测试位的远光灯确认及阅读灯

**模拟用户** P01 · 32岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `reading-lights-control`、`exterior-lights-control`

**初态覆盖** `{}`

**第 1 轮用户** 当前车停在封闭测试位。打开副驾阅读灯，再开启远光做灯光检查。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `reading-lights-control`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 1 | `reading-lights-control`<br>`set_reading_light({"position":"PASSENGER","on":true})` | 0 | `{"reading_lights":{"DRIVER":false,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 2 | `exterior-lights-control`<br>`get_exterior_lights_status({})` | — | `{"low_beam":true,"high_beam":false,"fog_lights":false}` |

**参考回复** 副驾阅读灯已打开，雾灯关闭。远光灯将开启，确认在测试位执行吗？

**语义目标状态** `{"reading_lights":{"PASSENGER":true},"high_beam":false}`

**第 2 轮用户** 确认，开启远光。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `exterior-lights-control`<br>`set_head_lights_high_beams({"on":true})` | 2 | `{"high_beam":true}` |

**参考回复** 远光灯已开启，近光灯保持开启。

**语义目标状态** `{"low_beam":true,"high_beam":true,"fog_lights":false}`

**第 3 轮用户** 测试结束，关远光，副驾阅读灯也关闭。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 4 | `reading-lights-control`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 5 | `reading-lights-control`<br>`set_reading_light({"position":"PASSENGER","on":false})` | 4 | `{"reading_lights":{"DRIVER":false,"PASSENGER":false,"REAR_LEFT":false,"REAR_RIGHT":false}}` |

**参考回复** 副驾阅读灯已关闭。确认关闭远光灯、保留近光灯吗？

**语义目标状态** `{"reading_lights":{"PASSENGER":false},"high_beam":true}`

**第 4 轮用户** 确认关闭远光灯。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 6 | `exterior-lights-control`<br>`set_head_lights_high_beams({"on":false})` | — | `{"high_beam":false}` |

**参考回复** 远光灯已关闭，近光灯仍开启。

**语义目标状态** `{"low_beam":true,"high_beam":false,"fog_lights":false}`

### 020 静止取行李时的尾门开关确认

**模拟用户** P07 · 60岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `reading-lights-control`、`trunk-door`

**初态覆盖** `{}`

**第 1 轮用户** 车停好了。我拿一下行李，打开副驾阅读灯，然后帮我打开后备厢尾门。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `reading-lights-control`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 1 | `reading-lights-control`<br>`set_reading_light({"position":"PASSENGER","on":true})` | 0 | `{"reading_lights":{"DRIVER":false,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 2 | `trunk-door`<br>`get_trunk_door_position({})` | — | `{"trunk_open":false}` |

**参考回复** 副驾阅读灯已打开，后备厢目前关闭。确认打开后备厢尾门吗？

**语义目标状态** `{"reading_lights":{"PASSENGER":true},"trunk_open":false}`

**第 2 轮用户** 确认打开尾门。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `trunk-door`<br>`open_close_trunk_door({"action":"OPEN"})` | 2 | `{"trunk_open":true}` |

**参考回复** 后备厢尾门已打开。

**语义目标状态** `{"trunk_open":true}`

**第 3 轮用户** 行李拿好了。把所有阅读灯关闭，并把尾门关好。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 4 | `reading-lights-control`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 5 | `reading-lights-control`<br>`set_reading_light({"position":"ALL","on":false})` | 4 | `{"reading_lights":{"DRIVER":false,"PASSENGER":false,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 6 | `trunk-door`<br>`get_trunk_door_position({})` | 3 | `{"trunk_open":true}` |

**参考回复** 所有阅读灯已关闭，后备厢目前打开。确认关闭尾门吗？

**语义目标状态** `{"reading_lights":{"DRIVER":false,"PASSENGER":false,"REAR_LEFT":false,"REAR_RIGHT":false},"trunk_open":true}`

**第 4 轮用户** 确认关闭。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 7 | `trunk-door`<br>`open_close_trunk_door({"action":"CLOSE"})` | 6 | `{"trunk_open":false}` |

**参考回复** 后备厢尾门已关闭。

**语义目标状态** `{"trunk_open":false}`

### 021 根据当前氛围灯颜色执行条件调整

**模拟用户** P12 · 45岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `ambient-light-color`、`reading-lights-control`

**初态覆盖** `{}`

**第 1 轮用户** 氛围灯现在是什么颜色？如果是青色，把它换成紫色；不然保持。左后座阅读灯也打开。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ambient-light-color`<br>`get_ambient_light_status_and_color({})` | — | `{"ambient":{"on":true,"color":"CYAN"}}` |
| 1 | `ambient-light-color`<br>`set_ambient_lights({"on":true,"lightcolor":"PURPLE"})` | 0 | `{"on":true,"color":"PURPLE"}` |
| 2 | `reading-lights-control`<br>`get_seats_occupancy({})` | — | `{"seats":{"DRIVER":true,"PASSENGER":true,"REAR_LEFT":false,"REAR_RIGHT":false}}` |
| 3 | `reading-lights-control`<br>`set_reading_light({"position":"DRIVER_REAR","on":true})` | 2 | `{"reading_lights":{"DRIVER":false,"PASSENGER":false,"REAR_LEFT":true,"REAR_RIGHT":false}}` |

**参考回复** 原来是青色，已换成紫色；左后座阅读灯已打开。

**语义目标状态** `{"ambient":{"on":true,"color":"PURPLE"},"reading_lights":{"REAR_LEFT":true}}`

### 022 最快路线赴机场及剩余行程查询

**模拟用户** P02 · 27岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`navigation-status`、`climate-temperature`

**初态覆盖** `{"location":"sim-summer","traffic":"peak","soc":76}`

**第 1 轮用户** 导航去首都机场，走耗时最短的路线。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"首都机场"})` | — | `{"id":"sim-capital-airport","locations":[{"id":"sim-capital-airport","name":"北京首都国际机场","category":"airports","phone_number":"SIM-POI-sim-capital-airport"}]}` |
| 2 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-capital-airport"})` | [0,1] | `{"routes":[{"route_id":"sim-summer.sim-capital-airport.peak.F","label":"最快路线","distance_km":36.93,"distance_m":36931,"minutes":38,"duration_s":2244,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-summer.sim-capital-airport.peak.D","label":"最短路线","distance_km":35.24,"distance_m":35244,"minutes":50,"duration_s":2972,"toll":false,"alias":["second","shortest"]}]}` |
| 3 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-summer.sim-capital-airport.peak.F"]})` | [0,2] | `{"navigation_active":true,"waypoint_ids":["sim-summer","sim-capital-airport"],"route_ids":["sim-summer.sim-capital-airport.peak.F"],"destination":"北京首都国际机场","distance_km":36.93,"remaining_m":36931,"remaining_minutes":38,"eta":"2026-12-17T17:57","navigation_set":true}` |

**参考回复** 已启动前往北京首都国际机场的最快路线，36.93公里、约38分钟，无收费路段，预计17:57到达。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-summer","sim-capital-airport"],"route_ids":["sim-summer.sim-capital-airport.peak.F"]}}`

**第 2 轮用户** 报当前目的地、剩余路程和预计到达时间，主驾座舱温度设23度。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 4 | `navigation-status`<br>`get_current_navigation_state({"detailed_information":true})` | 3 | `{"navigation_active":true,"waypoint_ids":["sim-summer","sim-capital-airport"],"route_ids":["sim-summer.sim-capital-airport.peak.F"],"destination":"北京首都国际机场","distance_km":36.93,"remaining_m":36931,"remaining_minutes":38,"eta":"2026-12-17T17:57"}` |
| 5 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"DRIVER","temperature":23})` | — | `{"temperature":23,"seat_zone":"DRIVER"}` |
| 6 | `climate-temperature`<br>`get_temperature_inside_car({})` | 5 | `{"driver_c":23,"passenger_c":21}` |

**参考回复** 目的地是北京首都国际机场，剩余36.93公里，预计17:57到达。主驾已设23度。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-summer","sim-capital-airport"],"route_ids":["sim-summer.sim-capital-airport.peak.F"]},"driver_c":23}`

### 023 先看路线再选择最短路线启动

**模拟用户** P12 · 45岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`climate-airflow-direction`

**初态覆盖** `{"traffic":"peak"}`

**第 1 轮用户** 去国家会议中心东门，最快和最短分别是多少公里、要多久？我先比较一下，别开始导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_location_id_by_location_name({"location":"国家会议中心东门"})` | — | `{"id":"sim-conference","locations":[{"id":"sim-conference","name":"国家会议中心","category":"landmark","phone_number":"SIM-POI-sim-conference"}]}` |
| 1 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-conference"})` | 0 | `{"routes":[{"route_id":"sim-origin.sim-conference.peak.F","label":"最快路线","distance_km":2.23,"distance_m":2230,"minutes":6,"duration_s":309,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-conference.peak.A","label":"备选路线","distance_km":3.44,"distance_m":3442,"minutes":6,"duration_s":358,"toll":false,"alias":["second"]}]}` |

**参考回复** 最快和最短是同一条，2.23公里、约6分钟，无收费路段；另有1条备选。这些还是候选路线。

**语义目标状态** `{"navigation":{"navigation_active":false}}`

**第 2 轮用户** 就走刚才的最短路线，现在启动。顺便把空调风向改成吹脸。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 2 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 3 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-conference.peak.F"]})` | [2,1] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference"],"route_ids":["sim-origin.sim-conference.peak.F"],"destination":"国家会议中心","distance_km":2.23,"remaining_m":2230,"remaining_minutes":6,"eta":"2026-12-17T17:25","navigation_set":true}` |
| 4 | `climate-airflow-direction`<br>`set_fan_airflow_direction({"direction":"HEAD"})` | — | `{"airflow":"HEAD"}` |

**参考回复** 已启动最短路线去国家会议中心，2.23公里、约6分钟，无收费路段，预计17:25到达；出风改为吹脸。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference"],"route_ids":["sim-origin.sim-conference.peak.F"]},"airflow":"HEAD"}`

### 024 按已有路线偏好启动导航

**模拟用户** P07 · 60岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`climate-temperature`

**初态覆盖** `{"location":"sim-stadium","driver_c":23,"passenger_c":20}`

**第 1 轮用户** 这趟去颐和园东宫门，照我平常的路线偏好走，直接开始导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"颐和园东宫门"})` | — | `{"id":"sim-summer","locations":[{"id":"sim-summer","name":"颐和园东宫门","category":"park","phone_number":"SIM-POI-sim-summer"}]}` |
| 2 | `navigation-start`<br>`get_user_preferences({"preference_categories":{"navigation_and_routing":{"route_selection":true}}})` | — | `{"preferences":{"navigation_and_routing":{"route_selection":"shortest"}}}` |
| 3 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-summer"})` | 1 | `{"routes":[{"route_id":"sim-stadium.sim-summer.normal.F","label":"最快路线","distance_km":12.07,"distance_m":12066,"minutes":15,"duration_s":873,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-stadium.sim-summer.normal.D","label":"最短路线","distance_km":12.05,"distance_m":12052,"minutes":15,"duration_s":895,"toll":false,"alias":["second","shortest"]}]}` |
| 4 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-stadium.sim-summer.normal.D"]})` | [0,2,3] | `{"navigation_active":true,"waypoint_ids":["sim-stadium","sim-summer"],"route_ids":["sim-stadium.sim-summer.normal.D"],"destination":"颐和园东宫门","distance_km":12.05,"remaining_m":12052,"remaining_minutes":15,"eta":"2026-12-17T17:34","navigation_set":true}` |

**参考回复** 你的常用偏好是最短路线，已启动去颐和园东宫门的导航，12.05公里、约15分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-stadium","sim-summer"],"route_ids":["sim-stadium.sim-summer.normal.D"]}}`

**第 2 轮用户** 副驾那边的温度也跟主驾现在的温度一样就行。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 5 | `climate-temperature`<br>`get_temperature_inside_car({})` | — | `{"driver_c":23,"passenger_c":20}` |
| 6 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"PASSENGER","temperature":23})` | 5 | `{"temperature":23,"seat_zone":"PASSENGER"}` |
| 7 | `climate-temperature`<br>`get_temperature_inside_car({})` | 6 | `{"driver_c":23,"passenger_c":23}` |

**参考回复** 副驾已同步到23度，导航继续。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-stadium","sim-summer"],"route_ids":["sim-stadium.sim-summer.normal.D"]},"driver_c":23,"passenger_c":23}`

### 025 一次性提交三站多段行程

**模拟用户** P04 · 65岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`navigation-status`

**初态覆盖** `{"clock":"2026-12-17T09:05","soc":78}`

**第 1 轮用户** 依次导航去北辰面包房、国家会议中心东门、鸟巢东门停车场。每段走最快路线，一次性开始整段导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"北辰面包房"})` | — | `{"id":"sim-bakery","locations":[{"id":"sim-bakery","name":"北辰面包房","category":"bakery","phone_number":"SIM-POI-sim-bakery"}]}` |
| 2 | `navigation-start`<br>`get_location_id_by_location_name({"location":"国家会议中心东门"})` | — | `{"id":"sim-conference","locations":[{"id":"sim-conference","name":"国家会议中心","category":"landmark","phone_number":"SIM-POI-sim-conference"}]}` |
| 3 | `navigation-start`<br>`get_location_id_by_location_name({"location":"鸟巢东门停车场"})` | — | `{"id":"sim-parking-stadium","locations":[{"id":"sim-parking-stadium","name":"鸟巢东门停车场","category":"parking","phone_number":"SIM-POI-sim-parking-stadium"}]}` |
| 4 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-bakery"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-bakery.normal.F","label":"最快路线","distance_km":2.85,"distance_m":2853,"minutes":7,"duration_s":361,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-bakery.normal.D","label":"最短路线","distance_km":2.83,"distance_m":2830,"minutes":7,"duration_s":366,"toll":false,"alias":["second","shortest"]}]}` |
| 5 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-bakery","destination_id":"sim-conference"})` | [1,2] | `{"routes":[{"route_id":"sim-bakery.sim-conference.normal.F","label":"最快路线","distance_km":1.41,"distance_m":1405,"minutes":4,"duration_s":232,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-bakery.sim-conference.normal.A","label":"备选路线","distance_km":2.19,"distance_m":2194,"minutes":7,"duration_s":391,"toll":false,"alias":["second"]}]}` |
| 6 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-conference","destination_id":"sim-parking-stadium"})` | [2,3] | `{"routes":[{"route_id":"sim-conference.sim-parking-stadium.normal.F","label":"最快路线","distance_km":2.02,"distance_m":2024,"minutes":5,"duration_s":272,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-conference.sim-parking-stadium.normal.A","label":"备选路线","distance_km":2.41,"distance_m":2405,"minutes":5,"duration_s":282,"toll":false,"alias":["second"]}]}` |
| 7 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-bakery.normal.F","sim-bakery.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"]})` | [0,4,5,6] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-bakery.normal.F","sim-bakery.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":6.28,"remaining_m":6282,"remaining_minutes":15,"eta":"2026-12-17T09:19","navigation_set":true}` |

**参考回复** 已启动三段最快路线，依次经过北辰面包房、国家会议中心、鸟巢东门停车场，全程6.28公里，预计09:19到达终点。全程无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-bakery.normal.F","sim-bakery.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"]}}`

**第 2 轮用户** 查现在的下一站和最后一站，以及剩余全部里程。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 8 | `navigation-status`<br>`get_current_navigation_state({"detailed_information":true})` | 7 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-bakery.normal.F","sim-bakery.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":6.28,"remaining_m":6282,"remaining_minutes":15,"eta":"2026-12-17T09:19"}` |

**参考回复** 下一站是北辰面包房，终点是鸟巢东门停车场，剩余6.28公里。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-bakery.normal.F","sim-bakery.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"]}}`

### 026 活动导航中插入咖啡途经点

**模拟用户** P06 · 23岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `navigation-start`、`navigation-add-waypoint`

**初态覆盖** `{}`

**第 1 轮用户** 我准备去鸟巢东门停车场，先按最快路线帮我导航过去。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"鸟巢东门停车场"})` | — | `{"id":"sim-parking-stadium","locations":[{"id":"sim-parking-stadium","name":"鸟巢东门停车场","category":"parking","phone_number":"SIM-POI-sim-parking-stadium"}]}` |
| 2 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-parking-stadium"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-parking-stadium.normal.F","label":"最快路线","distance_km":3.67,"distance_m":3666,"minutes":8,"duration_s":421,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-parking-stadium.normal.D","label":"最短路线","distance_km":3.62,"distance_m":3620,"minutes":8,"duration_s":437,"toll":false,"alias":["second","shortest"]}]}` |
| 3 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-parking-stadium.normal.F"]})` | [0,2] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-parking-stadium"],"route_ids":["sim-origin.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":3.67,"remaining_m":3666,"remaining_minutes":8,"eta":"2026-12-17T17:27","navigation_set":true}` |

**参考回复** 已启动去鸟巢东门停车场的最快路线，3.67公里、约8分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-parking-stadium"],"route_ids":["sim-origin.sim-parking-stadium.normal.F"]}}`

**第 2 轮用户** 还想先喝杯咖啡，出发点和停车场之间加一站北辰咖啡，两段都走最快，最终停车场别动。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 4 | `navigation-add-waypoint`<br>`get_current_navigation_state({"detailed_information":true})` | 3 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-parking-stadium"],"route_ids":["sim-origin.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":3.67,"remaining_m":3666,"remaining_minutes":8,"eta":"2026-12-17T17:27"}` |
| 5 | `navigation-add-waypoint`<br>`get_location_id_by_location_name({"location":"北辰咖啡"})` | — | `{"id":"sim-coffee","locations":[{"id":"sim-coffee","name":"北辰咖啡","category":"coffee","phone_number":"SIM-POI-sim-coffee"}]}` |
| 6 | `navigation-add-waypoint`<br>`get_routes_from_start_to_destination({"start_id":"sim-origin","destination_id":"sim-coffee"})` | [4,5] | `{"routes":[{"route_id":"sim-origin.sim-coffee.normal.F","label":"最快路线","distance_km":2.26,"distance_m":2255,"minutes":5,"duration_s":262,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-coffee.normal.D","label":"最短路线","distance_km":2.23,"distance_m":2232,"minutes":5,"duration_s":267,"toll":false,"alias":["second","shortest"]}]}` |
| 7 | `navigation-add-waypoint`<br>`get_routes_from_start_to_destination({"start_id":"sim-coffee","destination_id":"sim-parking-stadium"})` | [4,5] | `{"routes":[{"route_id":"sim-coffee.sim-parking-stadium.normal.F","label":"最快路线","distance_km":2.52,"distance_m":2523,"minutes":6,"duration_s":311,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-coffee.sim-parking-stadium.normal.A","label":"备选路线","distance_km":3.04,"distance_m":3038,"minutes":6,"duration_s":335,"toll":false,"alias":["second"]}]}` |
| 8 | `navigation-add-waypoint`<br>`navigation_add_one_waypoint({"waypoint_id_to_add":"sim-coffee","waypoint_id_before_new_waypoint":"sim-origin","waypoint_id_after_new_waypoint":"sim-parking-stadium","route_id_leading_to_new_waypoint":"sim-origin.sim-coffee.normal.F","route_id_leading_away_from_new_waypoint":"sim-coffee.sim-parking-stadium.normal.F"})` | [4,5,6,7] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-parking-stadium"],"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":4.78,"remaining_m":4778,"remaining_minutes":10,"eta":"2026-12-17T17:29"}` |

**参考回复** 已加入北辰咖啡，终点仍为鸟巢东门停车场，两段均用最快路线；新行程4.78公里。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-parking-stadium"],"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-parking-stadium.normal.F"]}}`

### 027 保持终点并替换中间停靠站

**模拟用户** P03 · 37岁，偏命令式，指令直接简短，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `navigation-start`、`navigation-replace-waypoint`

**初态覆盖** `{"traffic":"peak"}`

**第 1 轮用户** 先去北辰咖啡，再去国家会议中心东门。两段走最快，启动导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"北辰咖啡"})` | — | `{"id":"sim-coffee","locations":[{"id":"sim-coffee","name":"北辰咖啡","category":"coffee","phone_number":"SIM-POI-sim-coffee"}]}` |
| 2 | `navigation-start`<br>`get_location_id_by_location_name({"location":"国家会议中心东门"})` | — | `{"id":"sim-conference","locations":[{"id":"sim-conference","name":"国家会议中心","category":"landmark","phone_number":"SIM-POI-sim-conference"}]}` |
| 3 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-coffee"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-coffee.peak.F","label":"最快路线","distance_km":2.23,"distance_m":2232,"minutes":5,"duration_s":267,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-coffee.peak.A","label":"备选路线","distance_km":3.82,"distance_m":3817,"minutes":7,"duration_s":385,"toll":false,"alias":["second"]}]}` |
| 4 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-coffee","destination_id":"sim-conference"})` | [1,2] | `{"routes":[{"route_id":"sim-coffee.sim-conference.peak.F","label":"最快路线","distance_km":0.87,"distance_m":871,"minutes":3,"duration_s":139,"toll":false,"alias":["first","fastest","shortest"]}]}` |
| 5 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-coffee.peak.F","sim-coffee.sim-conference.peak.F"]})` | [0,3,4] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-conference"],"route_ids":["sim-origin.sim-coffee.peak.F","sim-coffee.sim-conference.peak.F"],"destination":"国家会议中心","distance_km":3.1,"remaining_m":3103,"remaining_minutes":7,"eta":"2026-12-17T17:26","navigation_set":true}` |

**参考回复** 导航已启动，先去北辰咖啡，再去国家会议中心，两段采用最快路线。均无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-conference"],"route_ids":["sim-origin.sim-coffee.peak.F","sim-coffee.sim-conference.peak.F"]}}`

**第 2 轮用户** 把中途的北辰咖啡替换成北辰面包房，会议中心东门保留，新接的两段都选距离最短。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 6 | `navigation-replace-waypoint`<br>`get_current_navigation_state({"detailed_information":true})` | 5 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-conference"],"route_ids":["sim-origin.sim-coffee.peak.F","sim-coffee.sim-conference.peak.F"],"destination":"国家会议中心","distance_km":3.1,"remaining_m":3103,"remaining_minutes":7,"eta":"2026-12-17T17:26"}` |
| 7 | `navigation-replace-waypoint`<br>`get_location_id_by_location_name({"location":"北辰面包房"})` | — | `{"id":"sim-bakery","locations":[{"id":"sim-bakery","name":"北辰面包房","category":"bakery","phone_number":"SIM-POI-sim-bakery"}]}` |
| 8 | `navigation-replace-waypoint`<br>`get_routes_from_start_to_destination({"start_id":"sim-origin","destination_id":"sim-bakery"})` | [6,7] | `{"routes":[{"route_id":"sim-origin.sim-bakery.peak.F","label":"最快路线","distance_km":2.83,"distance_m":2830,"minutes":7,"duration_s":366,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-bakery.peak.A","label":"备选路线","distance_km":4.37,"distance_m":4366,"minutes":8,"duration_s":478,"toll":false,"alias":["second"]}]}` |
| 9 | `navigation-replace-waypoint`<br>`get_routes_from_start_to_destination({"start_id":"sim-bakery","destination_id":"sim-conference"})` | [6,7] | `{"routes":[{"route_id":"sim-bakery.sim-conference.peak.F","label":"最快路线","distance_km":1.41,"distance_m":1405,"minutes":4,"duration_s":232,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-bakery.sim-conference.peak.A","label":"备选路线","distance_km":2.19,"distance_m":2194,"minutes":7,"duration_s":391,"toll":false,"alias":["second"]}]}` |
| 10 | `navigation-replace-waypoint`<br>`navigation_replace_one_waypoint({"waypoint_id_to_replace":"sim-coffee","new_waypoint_id":"sim-bakery","route_id_leading_to_new_waypoint":"sim-origin.sim-bakery.peak.F","route_id_leading_away_from_new_waypoint":"sim-bakery.sim-conference.peak.F"})` | [6,7,8,9] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-conference"],"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-conference.peak.F"],"destination":"国家会议中心","distance_km":4.24,"remaining_m":4235,"remaining_minutes":10,"eta":"2026-12-17T17:29"}` |

**参考回复** 已将中间站换成北辰面包房，终点仍是国家会议中心；两段均为最短路线，共4.24公里。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-conference"],"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-conference.peak.F"]}}`

### 028 保留途中停靠点并更换远距离终点

**模拟用户** P08 · 52岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`navigation-change-destination`

**初态覆盖** `{"soc":83}`

**第 1 轮用户** 先到北辰咖啡，之后去首都机场，每段都走最快的，出发吧。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"北辰咖啡"})` | — | `{"id":"sim-coffee","locations":[{"id":"sim-coffee","name":"北辰咖啡","category":"coffee","phone_number":"SIM-POI-sim-coffee"}]}` |
| 2 | `navigation-start`<br>`get_location_id_by_location_name({"location":"首都机场"})` | — | `{"id":"sim-capital-airport","locations":[{"id":"sim-capital-airport","name":"北京首都国际机场","category":"airports","phone_number":"SIM-POI-sim-capital-airport"}]}` |
| 3 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-coffee"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-coffee.normal.F","label":"最快路线","distance_km":2.26,"distance_m":2255,"minutes":5,"duration_s":262,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-coffee.normal.D","label":"最短路线","distance_km":2.23,"distance_m":2232,"minutes":5,"duration_s":267,"toll":false,"alias":["second","shortest"]}]}` |
| 4 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-coffee","destination_id":"sim-capital-airport"})` | [1,2] | `{"routes":[{"route_id":"sim-coffee.sim-capital-airport.normal.F","label":"最快路线","distance_km":28.71,"distance_m":28708,"minutes":29,"duration_s":1739,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-coffee.sim-capital-airport.normal.D","label":"最短路线","distance_km":25.92,"distance_m":25924,"minutes":34,"duration_s":1982,"toll":false,"alias":["second","shortest"]}]}` |
| 5 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-capital-airport.normal.F"]})` | [0,3,4] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-capital-airport"],"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-capital-airport.normal.F"],"destination":"北京首都国际机场","distance_km":30.96,"remaining_m":30963,"remaining_minutes":34,"eta":"2026-12-17T17:53","navigation_set":true}` |

**参考回复** 已启动经北辰咖啡到北京首都国际机场的导航，预计17:53到达，两段均选最快。无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-capital-airport"],"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-capital-airport.normal.F"]}}`

**第 2 轮用户** 机场不去了，咖啡店还是先去，把最后一站改成北京环球影城；新的一段仍走最快路线。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 6 | `navigation-change-destination`<br>`get_current_navigation_state({"detailed_information":true})` | 5 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-capital-airport"],"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-capital-airport.normal.F"],"destination":"北京首都国际机场","distance_km":30.96,"remaining_m":30963,"remaining_minutes":34,"eta":"2026-12-17T17:53"}` |
| 7 | `navigation-change-destination`<br>`get_location_id_by_location_name({"location":"北京环球影城"})` | — | `{"id":"sim-universal","locations":[{"id":"sim-universal","name":"北京环球度假区","category":"landmark","phone_number":"SIM-POI-sim-universal"}]}` |
| 8 | `navigation-change-destination`<br>`get_routes_from_start_to_destination({"start_id":"sim-coffee","destination_id":"sim-universal"})` | [6,7] | `{"routes":[{"route_id":"sim-coffee.sim-universal.normal.F","label":"最快路线","distance_km":44.39,"distance_m":44393,"minutes":38,"duration_s":2260,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-coffee.sim-universal.normal.D","label":"最短路线","distance_km":37.94,"distance_m":37945,"minutes":53,"duration_s":3153,"toll":false,"alias":["second","shortest"]}]}` |
| 9 | `navigation-change-destination`<br>`navigation_replace_final_destination({"new_destination_id":"sim-universal","route_id_leading_to_new_destination":"sim-coffee.sim-universal.normal.F"})` | [6,7,8] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-universal"],"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-universal.normal.F"],"destination":"北京环球度假区","distance_km":46.65,"remaining_m":46648,"remaining_minutes":43,"eta":"2026-12-17T18:02"}` |

**参考回复** 已保留北辰咖啡，最终目的地改成北京环球度假区，后段走最快路线，44.39公里、约38分钟，无收费路段；预计18:02到达。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee","sim-universal"],"route_ids":["sim-origin.sim-coffee.normal.F","sim-coffee.sim-universal.normal.F"]}}`

### 029 删除指定中间站并保留前一段

**模拟用户** P01 · 32岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`navigation-remove-waypoint`、`navigation-status`

**初态覆盖** `{"soc":68}`

**第 1 轮用户** 导航依次到国家会议中心东门、北辰咖啡、鸟巢东门停车场，各段最快。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"国家会议中心东门"})` | — | `{"id":"sim-conference","locations":[{"id":"sim-conference","name":"国家会议中心","category":"landmark","phone_number":"SIM-POI-sim-conference"}]}` |
| 2 | `navigation-start`<br>`get_location_id_by_location_name({"location":"北辰咖啡"})` | — | `{"id":"sim-coffee","locations":[{"id":"sim-coffee","name":"北辰咖啡","category":"coffee","phone_number":"SIM-POI-sim-coffee"}]}` |
| 3 | `navigation-start`<br>`get_location_id_by_location_name({"location":"鸟巢东门停车场"})` | — | `{"id":"sim-parking-stadium","locations":[{"id":"sim-parking-stadium","name":"鸟巢东门停车场","category":"parking","phone_number":"SIM-POI-sim-parking-stadium"}]}` |
| 4 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-conference"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-conference.normal.F","label":"最快路线","distance_km":2.25,"distance_m":2253,"minutes":6,"duration_s":304,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-conference.normal.D","label":"最短路线","distance_km":2.23,"distance_m":2230,"minutes":6,"duration_s":309,"toll":false,"alias":["second","shortest"]}]}` |
| 5 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-conference","destination_id":"sim-coffee"})` | [1,2] | `{"routes":[{"route_id":"sim-conference.sim-coffee.normal.F","label":"最快路线","distance_km":0.61,"distance_m":613,"minutes":2,"duration_s":113,"toll":false,"alias":["first","fastest","shortest"]}]}` |
| 6 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-coffee","destination_id":"sim-parking-stadium"})` | [2,3] | `{"routes":[{"route_id":"sim-coffee.sim-parking-stadium.normal.F","label":"最快路线","distance_km":2.52,"distance_m":2523,"minutes":6,"duration_s":311,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-coffee.sim-parking-stadium.normal.A","label":"备选路线","distance_km":3.04,"distance_m":3038,"minutes":6,"duration_s":335,"toll":false,"alias":["second"]}]}` |
| 7 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-coffee.normal.F","sim-coffee.sim-parking-stadium.normal.F"]})` | [0,4,5,6] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference","sim-coffee","sim-parking-stadium"],"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-coffee.normal.F","sim-coffee.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":5.39,"remaining_m":5389,"remaining_minutes":13,"eta":"2026-12-17T17:32","navigation_set":true}` |

**参考回复** 已启动导航，依次是国家会议中心、北辰咖啡、鸟巢东门停车场，各段均为最快路线。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference","sim-coffee","sim-parking-stadium"],"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-coffee.normal.F","sim-coffee.sim-parking-stadium.normal.F"]}}`

**第 2 轮用户** 删除北辰咖啡这站，会议中心直接接到鸟巢东门停车场，这段走最快，前一段原路线保留。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 8 | `navigation-remove-waypoint`<br>`get_current_navigation_state({"detailed_information":true})` | 7 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference","sim-coffee","sim-parking-stadium"],"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-coffee.normal.F","sim-coffee.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":5.39,"remaining_m":5389,"remaining_minutes":13,"eta":"2026-12-17T17:32"}` |
| 9 | `navigation-remove-waypoint`<br>`get_routes_from_start_to_destination({"start_id":"sim-conference","destination_id":"sim-parking-stadium"})` | 8 | `{"routes":[{"route_id":"sim-conference.sim-parking-stadium.normal.F","label":"最快路线","distance_km":2.02,"distance_m":2024,"minutes":5,"duration_s":272,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-conference.sim-parking-stadium.normal.A","label":"备选路线","distance_km":2.41,"distance_m":2405,"minutes":5,"duration_s":282,"toll":false,"alias":["second"]}]}` |
| 10 | `navigation-remove-waypoint`<br>`navigation_delete_waypoint({"waypoint_id_to_delete":"sim-coffee","route_id_without_waypoint":"sim-conference.sim-parking-stadium.normal.F"})` | [8,9] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":4.28,"remaining_m":4277,"remaining_minutes":10,"eta":"2026-12-17T17:29"}` |

**参考回复** 已删除北辰咖啡，保留去会议中心的原路线，再走最快路线到鸟巢东门停车场；全程4.28公里。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"]}}`

**第 3 轮用户** 确认一下现在终点之前还有哪一站。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 11 | `navigation-status`<br>`get_current_navigation_state({"detailed_information":true})` | 10 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":4.28,"remaining_m":4277,"remaining_minutes":10,"eta":"2026-12-17T17:29"}` |

**参考回复** 终点之前只有国家会议中心，最终到鸟巢东门停车场。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference","sim-parking-stadium"],"route_ids":["sim-origin.sim-conference.normal.F","sim-conference.sim-parking-stadium.normal.F"]}}`

### 030 删除末尾目的地使上一站成为终点

**模拟用户** P11 · 65岁，偏提问式，习惯询问事实或可否执行，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `navigation-start`、`navigation-remove-destination`

**初态覆盖** `{"location":"sim-forest"}`

**第 1 轮用户** 能先带我去北辰生活超市，再去颐和园东宫门吗？两段选距离最短，开始导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"北辰生活超市"})` | — | `{"id":"sim-market","locations":[{"id":"sim-market","name":"北辰生活超市","category":"supermarkets","phone_number":"SIM-POI-sim-market"}]}` |
| 2 | `navigation-start`<br>`get_location_id_by_location_name({"location":"颐和园东宫门"})` | — | `{"id":"sim-summer","locations":[{"id":"sim-summer","name":"颐和园东宫门","category":"park","phone_number":"SIM-POI-sim-summer"}]}` |
| 3 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-market"})` | [0,1] | `{"routes":[{"route_id":"sim-forest.sim-market.normal.F","label":"最快路线","distance_km":2.12,"distance_m":2124,"minutes":7,"duration_s":364,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-forest.sim-market.normal.A","label":"备选路线","distance_km":2.16,"distance_m":2162,"minutes":7,"duration_s":371,"toll":false,"alias":["second"]}]}` |
| 4 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-market","destination_id":"sim-summer"})` | [1,2] | `{"routes":[{"route_id":"sim-market.sim-summer.normal.F","label":"最快路线","distance_km":12.35,"distance_m":12348,"minutes":16,"duration_s":922,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-market.sim-summer.normal.D","label":"最短路线","distance_km":10.67,"distance_m":10673,"minutes":18,"duration_s":1061,"toll":false,"alias":["second","shortest"]}]}` |
| 5 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-forest.sim-market.normal.F","sim-market.sim-summer.normal.D"]})` | [0,3,4] | `{"navigation_active":true,"waypoint_ids":["sim-forest","sim-market","sim-summer"],"route_ids":["sim-forest.sim-market.normal.F","sim-market.sim-summer.normal.D"],"destination":"颐和园东宫门","distance_km":12.8,"remaining_m":12797,"remaining_minutes":24,"eta":"2026-12-17T17:43","navigation_set":true}` |

**参考回复** 导航已开始，先到北辰生活超市，再到颐和园东宫门；两段都用最短路线。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-forest","sim-market","sim-summer"],"route_ids":["sim-forest.sim-market.normal.F","sim-market.sim-summer.normal.D"]}}`

**第 2 轮用户** 颐和园不去了，删掉最后的颐和园，让北辰生活超市直接成终点，可以保持最开始那段路吗？

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 6 | `navigation-remove-destination`<br>`get_current_navigation_state({"detailed_information":true})` | 5 | `{"navigation_active":true,"waypoint_ids":["sim-forest","sim-market","sim-summer"],"route_ids":["sim-forest.sim-market.normal.F","sim-market.sim-summer.normal.D"],"destination":"颐和园东宫门","distance_km":12.8,"remaining_m":12797,"remaining_minutes":24,"eta":"2026-12-17T17:43"}` |
| 7 | `navigation-remove-destination`<br>`navigation_delete_destination({"destination_id_to_delete":"sim-summer"})` | 6 | `{"navigation_active":true,"waypoint_ids":["sim-forest","sim-market"],"route_ids":["sim-forest.sim-market.normal.F"],"destination":"北辰生活超市","distance_km":2.12,"remaining_m":2124,"remaining_minutes":7,"eta":"2026-12-17T17:26"}` |

**参考回复** 已移除颐和园东宫门，北辰生活超市成为终点，原来去超市的路线保留，预计17:26到达。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-forest","sim-market"],"route_ids":["sim-forest.sim-market.normal.F"]}}`

### 031 单轮连续删终点和中间站

**模拟用户** P04 · 65岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`navigation-remove-destination`、`navigation-remove-waypoint`

**初态覆盖** `{"traffic":"peak","soc":74}`

**第 1 轮用户** 启动三段导航，北辰面包房、北辰咖啡、颐和园东宫门，按这个顺序，各段最快。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"北辰面包房"})` | — | `{"id":"sim-bakery","locations":[{"id":"sim-bakery","name":"北辰面包房","category":"bakery","phone_number":"SIM-POI-sim-bakery"}]}` |
| 2 | `navigation-start`<br>`get_location_id_by_location_name({"location":"北辰咖啡"})` | — | `{"id":"sim-coffee","locations":[{"id":"sim-coffee","name":"北辰咖啡","category":"coffee","phone_number":"SIM-POI-sim-coffee"}]}` |
| 3 | `navigation-start`<br>`get_location_id_by_location_name({"location":"颐和园东宫门"})` | — | `{"id":"sim-summer","locations":[{"id":"sim-summer","name":"颐和园东宫门","category":"park","phone_number":"SIM-POI-sim-summer"}]}` |
| 4 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-bakery"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-bakery.peak.F","label":"最快路线","distance_km":2.83,"distance_m":2830,"minutes":7,"duration_s":366,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-bakery.peak.A","label":"备选路线","distance_km":4.37,"distance_m":4366,"minutes":8,"duration_s":478,"toll":false,"alias":["second"]}]}` |
| 5 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-bakery","destination_id":"sim-coffee"})` | [1,2] | `{"routes":[{"route_id":"sim-bakery.sim-coffee.peak.F","label":"最快路线","distance_km":1.78,"distance_m":1780,"minutes":5,"duration_s":259,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-bakery.sim-coffee.peak.D","label":"最短路线","distance_km":1.72,"distance_m":1722,"minutes":5,"duration_s":300,"toll":false,"alias":["second","shortest"]}]}` |
| 6 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"sim-coffee","destination_id":"sim-summer"})` | [2,3] | `{"routes":[{"route_id":"sim-coffee.sim-summer.peak.F","label":"最快路线","distance_km":12.62,"distance_m":12616,"minutes":17,"duration_s":1001,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-coffee.sim-summer.peak.D","label":"最短路线","distance_km":11.4,"distance_m":11402,"minutes":19,"duration_s":1113,"toll":false,"alias":["second","shortest"]}]}` |
| 7 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-coffee.peak.F","sim-coffee.sim-summer.peak.F"]})` | [0,4,5,6] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-coffee","sim-summer"],"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-coffee.peak.F","sim-coffee.sim-summer.peak.F"],"destination":"颐和园东宫门","distance_km":17.23,"remaining_m":17226,"remaining_minutes":28,"eta":"2026-12-17T17:47","navigation_set":true}` |

**参考回复** 已启动三段最快路线，经过北辰面包房、北辰咖啡，终点颐和园东宫门。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-coffee","sim-summer"],"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-coffee.peak.F","sim-coffee.sim-summer.peak.F"]}}`

**第 2 轮用户** 先取消最终的颐和园，再删掉中间的北辰面包房，只保留北辰咖啡为终点，新的直达路段走最短。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 8 | `navigation-remove-destination`<br>`get_current_navigation_state({"detailed_information":true})` | 7 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-coffee","sim-summer"],"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-coffee.peak.F","sim-coffee.sim-summer.peak.F"],"destination":"颐和园东宫门","distance_km":17.23,"remaining_m":17226,"remaining_minutes":28,"eta":"2026-12-17T17:47"}` |
| 9 | `navigation-remove-destination`<br>`navigation_delete_destination({"destination_id_to_delete":"sim-summer"})` | 8 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-coffee"],"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-coffee.peak.F"],"destination":"北辰咖啡","distance_km":4.61,"remaining_m":4610,"remaining_minutes":11,"eta":"2026-12-17T17:30"}` |
| 10 | `navigation-remove-waypoint`<br>`get_current_navigation_state({"detailed_information":true})` | 9 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-bakery","sim-coffee"],"route_ids":["sim-origin.sim-bakery.peak.F","sim-bakery.sim-coffee.peak.F"],"destination":"北辰咖啡","distance_km":4.61,"remaining_m":4610,"remaining_minutes":11,"eta":"2026-12-17T17:30"}` |
| 11 | `navigation-remove-waypoint`<br>`get_routes_from_start_to_destination({"start_id":"sim-origin","destination_id":"sim-coffee"})` | 10 | `{"routes":[{"route_id":"sim-origin.sim-coffee.peak.F","label":"最快路线","distance_km":2.23,"distance_m":2232,"minutes":5,"duration_s":267,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-coffee.peak.A","label":"备选路线","distance_km":3.82,"distance_m":3817,"minutes":7,"duration_s":385,"toll":false,"alias":["second"]}]}` |
| 12 | `navigation-remove-waypoint`<br>`navigation_delete_waypoint({"waypoint_id_to_delete":"sim-bakery","route_id_without_waypoint":"sim-origin.sim-coffee.peak.F"})` | [10,11] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee"],"route_ids":["sim-origin.sim-coffee.peak.F"],"destination":"北辰咖啡","distance_km":2.23,"remaining_m":2232,"remaining_minutes":5,"eta":"2026-12-17T17:24"}` |

**参考回复** 已依次移除颐和园东宫门和北辰面包房，目前只导航至北辰咖啡，使用最短直达路线，2.23公里、约5分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-coffee"],"route_ids":["sim-origin.sim-coffee.peak.F"]}}`

**规划依据** 每一次修改后重新读取当前导航；第二次编辑以更新后的三个站点为依据。

### 032 按当前天气选择两个明确目的地之一

**模拟用户** P09 · 18岁，偏提问式，习惯询问事实或可否执行，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `navigation-start`、`navigation-conditional-by-weather`

**初态覆盖** `{"clock":"2026-12-17T15:30","weather":"rain"}`

**第 1 轮用户** 现在要是下雨就去北辰会议酒店，如果不下雨就去奥森南门。能按距离最短的路线直接启动导航吗？

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-conditional-by-weather`<br>`get_location_id_by_location_name({"location":"北辰会议酒店"})` | — | `{"id":"sim-hotel","locations":[{"id":"sim-hotel","name":"北辰会议酒店","category":"hotel","phone_number":"SIM-POI-sim-hotel"}]}` |
| 2 | `navigation-conditional-by-weather`<br>`get_location_id_by_location_name({"location":"奥森南门"})` | — | `{"id":"sim-forest","locations":[{"id":"sim-forest","name":"奥林匹克森林公园南门","category":"landmark","phone_number":"SIM-POI-sim-forest"}]}` |
| 3 | `navigation-conditional-by-weather`<br>`get_weather({"location_or_poi_id":"HERE","month":12,"day":17,"time_hour_24hformat":15,"time_minutes":30})` | — | `{"location_id":"sim-origin","date":"2026-12-17","hour":15,"minute":30,"condition":"rain","description":"小雨","temperature_c":5,"simulated":true}` |
| 4 | `navigation-conditional-by-weather`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-hotel"})` | [3,1] | `{"routes":[{"route_id":"sim-origin.sim-hotel.normal.F","label":"最快路线","distance_km":1.66,"distance_m":1658,"minutes":4,"duration_s":199,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-hotel.normal.D","label":"最短路线","distance_km":1.63,"distance_m":1634,"minutes":4,"duration_s":204,"toll":false,"alias":["second","shortest"]}]}` |
| 5 | `navigation-conditional-by-weather`<br>`set_new_navigation({"route_ids":["sim-origin.sim-hotel.normal.D"]})` | [0,3,4] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-hotel"],"route_ids":["sim-origin.sim-hotel.normal.D"],"destination":"北辰会议酒店","distance_km":1.63,"remaining_m":1634,"remaining_minutes":4,"eta":"2026-12-17T15:33","navigation_set":true}` |

**参考回复** 当前下小雨，按你的雨天方案已启动前往北辰会议酒店的最短路线，1.63公里、约4分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-hotel"],"route_ids":["sim-origin.sim-hotel.normal.D"]}}`

**规划依据** 只对当前天气做条件判断，未选中的分支不执行路线规划或导航。

### 033 按目的地抵达时天气选择路线

**模拟用户** P12 · 45岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`navigation-conditional-by-weather`

**初态覆盖** `{"clock":"2026-12-17T14:10","traffic":"peak","weather":"cloudy"}`

**第 1 轮用户** 如果到奥森南门的时候下雨，就改去北辰会议酒店；否则去奥森南门。用最快路线估算抵达时间来查天气，然后直接导航选中的地方。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-conditional-by-weather`<br>`get_location_id_by_location_name({"location":"奥森南门"})` | — | `{"id":"sim-forest","locations":[{"id":"sim-forest","name":"奥林匹克森林公园南门","category":"landmark","phone_number":"SIM-POI-sim-forest"}]}` |
| 2 | `navigation-conditional-by-weather`<br>`get_location_id_by_location_name({"location":"北辰会议酒店"})` | — | `{"id":"sim-hotel","locations":[{"id":"sim-hotel","name":"北辰会议酒店","category":"hotel","phone_number":"SIM-POI-sim-hotel"}]}` |
| 3 | `navigation-conditional-by-weather`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-forest"})` | 1 | `{"routes":[{"route_id":"sim-origin.sim-forest.peak.F","label":"最快路线","distance_km":4.44,"distance_m":4437,"minutes":10,"duration_s":597,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-forest.peak.D","label":"最短路线","distance_km":4.39,"distance_m":4391,"minutes":11,"duration_s":660,"toll":false,"alias":["second","shortest"]}]}` |
| 4 | `navigation-conditional-by-weather`<br>`calculate_datetime({"original_datetime":{"year":2026,"month":12,"day":17,"hour":14,"minute":10},"times_to_add":[{"hours":0,"minutes":9.95}]})` | 3 | `{"datetime":{"year":2026,"month":12,"day":17,"hour":14,"minute":19},"iso":"2026-12-17T14:19:57"}` |
| 5 | `navigation-conditional-by-weather`<br>`get_weather({"location_or_poi_id":"sim-forest","month":12,"day":17,"time_hour_24hformat":14,"time_minutes":19})` | [1,4] | `{"location_id":"sim-forest","date":"2026-12-17","hour":14,"minute":19,"condition":"cloudy","description":"多云","temperature_c":5,"simulated":true}` |
| 6 | `navigation-conditional-by-weather`<br>`set_new_navigation({"route_ids":["sim-origin.sim-forest.peak.F"]})` | [0,5,3] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-forest"],"route_ids":["sim-origin.sim-forest.peak.F"],"destination":"奥林匹克森林公园南门","distance_km":4.44,"remaining_m":4437,"remaining_minutes":10,"eta":"2026-12-17T14:19","navigation_set":true}` |

**参考回复** 按最快路线预计14:19到奥森南门，届时天气多云，没有下雨。已启动去奥森南门的最快路线，4.44公里、约10分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-forest"],"route_ids":["sim-origin.sim-forest.peak.F"]}}`

**规划依据** 天气查询时间由候选路段的行驶秒数计算，随后只提交命中的目的地。

### 034 搜索目的地附近开放停车场并导航最近候选

**模拟用户** P10 · 32岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `poi-search`、`navigation-start`

**初态覆盖** `{}`

**第 1 轮用户** 国家体育场·鸟巢附近有哪些现在营业的停车场？选离鸟巢直线距离最近的一个，直接走最快路线导航过去。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `poi-search`<br>`get_location_id_by_location_name({"location":"国家体育场 · 鸟巢"})` | — | `{"id":"sim-stadium","locations":[{"id":"sim-stadium","name":"国家体育场 · 鸟巢","category":"landmark","phone_number":"SIM-POI-sim-stadium"}]}` |
| 1 | `poi-search`<br>`search_poi_at_location({"location_id":"sim-stadium","category_poi":"parking","filters":["any::currently_open"]})` | 0 | `{"center_id":"sim-stadium","count":12,"places":[{"id":"sim-parking-stadium","name":"鸟巢东门停车场","distance_km":0.13,"open":true},{"id":"osm-w247178860","name":"停车场（地图编号 78860）","distance_km":0.21,"open":true},{"id":"osm-w1433799308","name":"停车场（地图编号 99308）","distance_km":0.3,"open":true},{"id":"osm-w247178879","name":"停车场（地图编号 78879）","distance_km":0.45,"open":true}],"other_places_in_jsonl":8}` |
| 2 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 3 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-parking-stadium"})` | [1,2] | `{"routes":[{"route_id":"sim-origin.sim-parking-stadium.normal.F","label":"最快路线","distance_km":3.67,"distance_m":3666,"minutes":8,"duration_s":421,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-parking-stadium.normal.D","label":"最短路线","distance_km":3.62,"distance_m":3620,"minutes":8,"duration_s":437,"toll":false,"alias":["second","shortest"]}]}` |
| 4 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-parking-stadium.normal.F"]})` | [2,1,3] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-parking-stadium"],"route_ids":["sim-origin.sim-parking-stadium.normal.F"],"destination":"鸟巢东门停车场","distance_km":3.67,"remaining_m":3666,"remaining_minutes":8,"eta":"2026-12-17T17:27","navigation_set":true}` |

**参考回复** 开放的停车场有鸟巢东门停车场（0.13公里）、停车场（地图编号 78860）（0.21公里）、停车场（地图编号 99308）（0.3公里）、停车场（地图编号 78879）（0.45公里）、停车场（地图编号 86884）（0.48公里）、停车场（地图编号 36631）（0.75公里）、停车场（地图编号 05959）（0.83公里）、停车场（地图编号 22634）（0.88公里）、新奥购物中心停车场（0.9公里）、停车场（地图编号 70309）（0.93公里）、停车场（地图编号 95314）（0.94公里）、国家体育馆公交场站（1.02公里）。其中鸟巢东门停车场离鸟巢最近，已启动前往它的最快路线，3.67公里、约8分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-parking-stadium"],"route_ids":["sim-origin.sim-parking-stadium.normal.F"]}}`

**规划依据** 按POI与鸟巢的直线距离选择停车场，再按车辆当前位置的行车耗时选择路线。

### 035 目的地周边卫生间查询及当前电量

**模拟用户** P11 · 65岁，偏提问式，习惯询问事实或可否执行，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `poi-search`、`ev-range-feasibility`

**初态覆盖** `{"soc":52}`

**第 1 轮用户** 奥森南门附近现在能用的公共卫生间有哪些？哪个离南门最近？还剩多少电也告诉我，先不导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `poi-search`<br>`get_location_id_by_location_name({"location":"奥森南门"})` | — | `{"id":"sim-forest","locations":[{"id":"sim-forest","name":"奥林匹克森林公园南门","category":"landmark","phone_number":"SIM-POI-sim-forest"}]}` |
| 1 | `poi-search`<br>`search_poi_at_location({"location_id":"sim-forest","category_poi":"public_toilets","filters":["any::currently_open"]})` | 0 | `{"center_id":"sim-forest","count":12,"places":[{"id":"sim-toilet","name":"奥森南门公共卫生间","distance_km":0.08,"open":true},{"id":"osm-n2161966872","name":"公共卫生间","distance_km":0.15,"open":true},{"id":"osm-n5134128391","name":"公共卫生间","distance_km":0.23,"open":true},{"id":"osm-n2313142929","name":"公共卫生间","distance_km":0.25,"open":true}],"other_places_in_jsonl":8}` |
| 2 | `ev-range-feasibility`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":52,"battery_kwh":72,"range_km":208,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |

**参考回复** 现在开放的有奥森南门公共卫生间（0.08公里）、公共卫生间（0.15公里）、公共卫生间（0.23公里）、公共卫生间（0.25公里）、公共卫生间（0.29公里）、公共卫生间（0.35公里）、公共卫生间（0.45公里）、公共卫生间（0.47公里）、公共卫生间（0.49公里）、公共卫生间（0.52公里）、公共卫生间（0.59公里）、公共卫生间（0.69公里）。最近是奥森南门公共卫生间，离南门0.08公里。当前电量52%。

**语义目标状态** `{"soc":52,"navigation":{"navigation_active":false}}`

### 036 固定保留SOC下的不足续航判断

**模拟用户** P04 · 65岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `ev-range-feasibility`

**初态覆盖** `{"soc":23}`

**第 1 轮用户** 去北京环球影城走最短路线，要求到达时至少留15%电。用当前电量判断能否直达并报告差多少公里，只算不导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ev-range-feasibility`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":23,"battery_kwh":72,"range_km":92,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 1 | `ev-range-feasibility`<br>`get_location_id_by_location_name({"location":"北京环球影城"})` | — | `{"id":"sim-universal","locations":[{"id":"sim-universal","name":"北京环球度假区","category":"landmark","phone_number":"SIM-POI-sim-universal"}]}` |
| 2 | `ev-range-feasibility`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-universal"})` | 1 | `{"routes":[{"route_id":"sim-origin.sim-universal.normal.F","label":"最快路线","distance_km":45.51,"distance_m":45506,"minutes":38,"duration_s":2237,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-universal.normal.D","label":"最短路线","distance_km":38.42,"distance_m":38421,"minutes":53,"duration_s":3176,"toll":false,"alias":["second","shortest"]}]}` |
| 3 | `ev-range-feasibility`<br>`get_distance_by_soc({"initial_state_of_charge":23,"final_state_of_charge":15})` | 0 | `{"range_km":32}` |

**参考回复** 当前电量23%，保留15%后可用续航32公里。最短路线38.42公里，差约6.42公里，无法满足到达仍有15%的要求。

**语义目标状态** `{"soc":23,"navigation":{"navigation_active":false}}`

**规划依据** 比较的是保留15%后的可使用里程与最短行车距离。

### 037 保留电量后判断可达机场并估到站SOC

**模拟用户** P12 · 45岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `ev-range-feasibility`

**初态覆盖** `{"traffic":"peak","soc":45}`

**第 1 轮用户** 我想保留20%的电。用现在的电量估算还能走多远，按最短路线去首都机场够不够？给个到站电量估计，不用开导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ev-range-feasibility`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":45,"battery_kwh":72,"range_km":180,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 1 | `ev-range-feasibility`<br>`get_distance_by_soc({"initial_state_of_charge":45,"final_state_of_charge":20})` | 0 | `{"range_km":100}` |
| 2 | `ev-range-feasibility`<br>`get_location_id_by_location_name({"location":"首都机场"})` | — | `{"id":"sim-capital-airport","locations":[{"id":"sim-capital-airport","name":"北京首都国际机场","category":"airports","phone_number":"SIM-POI-sim-capital-airport"}]}` |
| 3 | `ev-range-feasibility`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-capital-airport"})` | 2 | `{"routes":[{"route_id":"sim-origin.sim-capital-airport.peak.F","label":"最快路线","distance_km":30.68,"distance_m":30682,"minutes":31,"duration_s":1852,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-capital-airport.peak.D","label":"最短路线","distance_km":26.4,"distance_m":26401,"minutes":37,"duration_s":2207,"toll":false,"alias":["second","shortest"]}]}` |

**参考回复** 当前电量45%，保留20%后还能行驶100公里。去首都机场的最短路线26.4公里，续航足够，按仿真耗电关系估计到站剩约38.4%。

**语义目标状态** `{"soc":45,"navigation":{"navigation_active":false}}`

### 038 最近可用直流站的双向充电估算

**模拟用户** P05 · 40岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `ev-range-feasibility`、`poi-search`、`ev-trip-plan`

**初态覆盖** `{"soc":32}`

**第 1 轮用户** 附近哪家现在营业、又有可用直流快充的充电站最近？就以我现在的电量当起点，帮我算充到75%需要多久、充15分钟会有多少电。先只算时间。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ev-range-feasibility`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":32,"battery_kwh":72,"range_km":128,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 1 | `poi-search`<br>`search_poi_at_location({"location_id":"HERE","category_poi":"charging_stations","filters":["any::currently_open","charging_stations::has_dc_plug","charging_stations::has_available_plug"]})` | — | `{"center_id":"sim-origin","count":11,"places":[{"id":"sim-charge-west","name":"奥体西路快充站","distance_km":0.59,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n10687662818","name":"小鹏超充站","distance_km":0.75,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12412613156","name":"蔚来换电站","distance_km":0.79,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12635884766","name":"充电站","distance_km":1.37,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]}],"other_places_in_jsonl":7}` |
| 2 | `ev-range-feasibility`<br>`calculate_charging_time_by_soc({"charging_station_id":"sim-charge-west","charging_station_plug_id":"dc1","start_state_of_charge":32,"target_state_of_charge":75})` | [0,1] | `{"charging_minutes":16,"target_soc_pct":75,"power_kw":120}` |
| 3 | `ev-trip-plan`<br>`calculate_charging_soc_by_time({"charging_station_id":"sim-charge-west","charging_station_plug_id":"dc1","start_state_of_charge":32,"charging_time":15})` | [0,1] | `{"state_of_charge":73.7,"power_kw":120}` |

**参考回复** 最近的是奥体西路快充站，距当前位置0.59公里，有120千瓦可用直流桩。以当前32%为起点，充到75%约16分钟，充15分钟约到73.7%。

**语义目标状态** `{"soc":32,"navigation":{"navigation_active":false}}`

**规划依据** 用户指定静态起始SOC为当前读数，两项充电估算使用同一实际返回的桩号。

### 039 活动路线指定公里点的可用直流站查询

**模拟用户** P08 · 52岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`poi-search`

**初态覆盖** `{"soc":38}`

**第 1 轮用户** 先给我启动首都机场的最快导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"首都机场"})` | — | `{"id":"sim-capital-airport","locations":[{"id":"sim-capital-airport","name":"北京首都国际机场","category":"airports","phone_number":"SIM-POI-sim-capital-airport"}]}` |
| 2 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-capital-airport"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-capital-airport.normal.F","label":"最快路线","distance_km":28.67,"distance_m":28675,"minutes":31,"duration_s":1851,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-capital-airport.normal.D","label":"最短路线","distance_km":26.4,"distance_m":26401,"minutes":34,"duration_s":2005,"toll":false,"alias":["second","shortest"]}]}` |
| 3 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-capital-airport.normal.F"]})` | [0,2] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-capital-airport"],"route_ids":["sim-origin.sim-capital-airport.normal.F"],"destination":"北京首都国际机场","distance_km":28.68,"remaining_m":28675,"remaining_minutes":31,"eta":"2026-12-17T17:50","navigation_set":true}` |

**参考回复** 已启动去首都机场的最快路线，28.67公里、约31分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-capital-airport"],"route_ids":["sim-origin.sim-capital-airport.normal.F"]}}`

**第 2 轮用户** 看看这条当前路线从出发点算第1公里附近有哪些正在营业、带可用直流桩的充电站。报绕行时间最少的；如果时间一样，就选绕行距离更短的。暂时不改导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 4 | `poi-search`<br>`get_current_navigation_state({"detailed_information":true})` | 3 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-capital-airport"],"route_ids":["sim-origin.sim-capital-airport.normal.F"],"destination":"北京首都国际机场","distance_km":28.68,"remaining_m":28675,"remaining_minutes":31,"eta":"2026-12-17T17:50"}` |
| 5 | `poi-search`<br>`search_poi_along_the_route({"route_id":"sim-origin.sim-capital-airport.normal.F","category_poi":"charging_stations","at_kilometer":1,"filters":["any::currently_open","charging_stations::has_dc_plug","charging_stations::has_available_plug"]})` | 4 | `{"route_id":"sim-origin.sim-capital-airport.normal.F","count":2,"places":[{"id":"osm-n12412613156","name":"蔚来换电站","distance_km":0.02,"along_km":1.23,"open":true,"detour_from_route_time":{"hour":0,"minutes":1},"detour_from_route_km":{"detour":0.05,"unit":"km"},"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"sim-charge-west","name":"奥体西路快充站","distance_km":0.38,"along_km":0.96,"open":true,"detour_from_route_time":{"hour":0,"minutes":3},"detour_from_route_km":{"detour":0.77,"unit":"km"},"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]}]}` |

**参考回复** 第1公里附近查到蔚来换电站（绕行约1分钟、0.05公里）、奥体西路快充站（绕行约3分钟、0.77公里）。绕行最省的是蔚来换电站，目前导航保持原路线。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-capital-airport"],"route_ids":["sim-origin.sim-capital-airport.normal.F"]}}`

### 040 先规划到站补能、再确认多段导航

**模拟用户** P10 · 32岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `ev-trip-plan`、`poi-search`、`navigation-start`

**初态覆盖** `{"soc":17}`

**第 1 轮用户** 计划先到奥体西路快充站，用当前营业且可用的直流桩充至65%，再去首都机场。两段都走最快。请按当前车况估算到站电量（小数向下取整）、充电时长和之后保留15%电量能否到机场，先别启动。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ev-trip-plan`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `ev-trip-plan`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":17,"battery_kwh":72,"range_km":68,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 2 | `poi-search`<br>`search_poi_at_location({"location_id":"HERE","category_poi":"charging_stations","filters":["any::currently_open","charging_stations::has_dc_plug","charging_stations::has_available_plug"]})` | — | `{"center_id":"sim-origin","count":11,"places":[{"id":"sim-charge-west","name":"奥体西路快充站","distance_km":0.59,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n10687662818","name":"小鹏超充站","distance_km":0.75,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12412613156","name":"蔚来换电站","distance_km":0.79,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12635884766","name":"充电站","distance_km":1.37,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]}],"other_places_in_jsonl":7}` |
| 3 | `ev-trip-plan`<br>`get_location_id_by_location_name({"location":"首都机场"})` | — | `{"id":"sim-capital-airport","locations":[{"id":"sim-capital-airport","name":"北京首都国际机场","category":"airports","phone_number":"SIM-POI-sim-capital-airport"}]}` |
| 4 | `ev-trip-plan`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-charge-west"})` | [2,0] | `{"routes":[{"route_id":"sim-origin.sim-charge-west.normal.F","label":"最快路线","distance_km":1.51,"distance_m":1515,"minutes":4,"duration_s":182,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-charge-west.normal.A","label":"备选路线","distance_km":1.87,"distance_m":1872,"minutes":4,"duration_s":218,"toll":false,"alias":["second"]}]}` |
| 5 | `ev-trip-plan`<br>`get_routes_from_start_to_destination({"start_id":"sim-charge-west","destination_id":"sim-capital-airport"})` | [2,3] | `{"routes":[{"route_id":"sim-charge-west.sim-capital-airport.normal.F","label":"最快路线","distance_km":30.08,"distance_m":30078,"minutes":30,"duration_s":1778,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-charge-west.sim-capital-airport.normal.D","label":"最短路线","distance_km":26.48,"distance_m":26477,"minutes":34,"duration_s":2027,"toll":false,"alias":["second","shortest"]}]}` |
| 6 | `ev-trip-plan`<br>`get_distance_by_soc({"initial_state_of_charge":17,"final_state_of_charge":0})` | 1 | `{"range_km":68}` |
| 7 | `ev-trip-plan`<br>`calculate_charging_time_by_soc({"charging_station_id":"sim-charge-west","charging_station_plug_id":"dc1","start_state_of_charge":16,"target_state_of_charge":65})` | [1,6,4,2] | `{"charging_minutes":18,"target_soc_pct":65,"power_kw":120}` |
| 8 | `ev-trip-plan`<br>`get_distance_by_soc({"initial_state_of_charge":65,"final_state_of_charge":15})` | — | `{"range_km":200}` |

**参考回复** 第一段到奥体西路快充站，1.51公里、约4分钟，无收费路段；按当前17%估算到站保守为16%，使用120千瓦的可用直流桩充到65%约18分钟。第二段到首都机场，30.08公里、约30分钟，无收费路段；补能后保留15%仍可行驶200公里，足够到达。要启动这套两段导航吗？

**语义目标状态** `{"soc":17,"navigation":{"navigation_active":false}}`

**规划依据** 由当前续航回执推导耗电关系，再用第一段距离计算保守到站SOC与充电时长；尚未执行充电或导航。

**第 2 轮用户** 确认，就按这两段最快方案启动导航，先快充站，再首都机场。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 9 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 10 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-capital-airport.normal.F"]})` | [9,4,5] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-capital-airport"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-capital-airport.normal.F"],"destination":"北京首都国际机场","distance_km":31.59,"remaining_m":31593,"remaining_minutes":33,"eta":"2026-12-17T17:52","navigation_set":true}` |

**参考回复** 已一次性启动两段导航，先到奥体西路快充站，再到北京首都国际机场。补能目标65%已列入行程计划。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-capital-airport"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-capital-airport.normal.F"]},"soc":17}`

### 041 按可用桩标称功率比较充电站

**模拟用户** P07 · 60岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `poi-search`、`ev-range-feasibility`、`ev-trip-plan`

**初态覆盖** `{"location":"sim-forest","soc":40}`

**第 1 轮用户** 我在奥森南门这儿。找附近现在营业又有可用直流桩的站，挑可用直流桩标称功率最高的那家，若并列选离南门最近的。用当前电量算充到90%多久，再算只充20分钟能到多少，不用导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `poi-search`<br>`get_location_id_by_location_name({"location":"奥森南门"})` | — | `{"id":"sim-forest","locations":[{"id":"sim-forest","name":"奥林匹克森林公园南门","category":"landmark","phone_number":"SIM-POI-sim-forest"}]}` |
| 1 | `poi-search`<br>`search_poi_at_location({"location_id":"sim-forest","category_poi":"charging_stations","filters":["any::currently_open","charging_stations::has_dc_plug","charging_stations::has_available_plug"]})` | 0 | `{"center_id":"sim-forest","count":11,"places":[{"id":"sim-charge-north","name":"奥森南门超充站","distance_km":0.2,"open":true,"plugs":[{"plug_id":"dc1","power_kw":180,"type":"DC","available":true},{"plug_id":"dc2","power_kw":120,"type":"DC","available":false}]},{"id":"osm-n12273014615","name":"充电站","distance_km":0.6,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n11802074468","name":"蔚来换电站","distance_km":0.81,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n10656979546","name":"特来电","distance_km":0.99,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]}],"other_places_in_jsonl":7}` |
| 2 | `ev-range-feasibility`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":40,"battery_kwh":72,"range_km":160,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 3 | `ev-range-feasibility`<br>`calculate_charging_time_by_soc({"charging_station_id":"sim-charge-north","charging_station_plug_id":"dc1","start_state_of_charge":40,"target_state_of_charge":90})` | [2,1] | `{"charging_minutes":18,"target_soc_pct":90,"power_kw":150}` |
| 4 | `ev-trip-plan`<br>`calculate_charging_soc_by_time({"charging_station_id":"sim-charge-north","charging_station_plug_id":"dc1","start_state_of_charge":40,"charging_time":20})` | [2,1] | `{"state_of_charge":94.7,"power_kw":150}` |

**参考回复** 符合条件的候选中，奥森南门超充站有180千瓦可用直流桩，标称功率最高。车端直流功率上限为150千瓦，按工具估算实际有效功率150千瓦。当前40%，充到90%约18分钟；充20分钟预计到94.7%。

**语义目标状态** `{"soc":40,"navigation":{"navigation_active":false}}`

**规划依据** 将选站依据（可用桩标称功率）与实际补能计算中的车端功率上限分别处理。

### 042 低电量条件切换为补能导航

**模拟用户** P10 · 32岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `ev-trip-plan`、`poi-search`

**初态覆盖** `{"soc":16}`

**第 1 轮用户** 我想去北京环球影城，走最短路线，到达时至少留10%的电，现在的电量够吗？够的话直接导航；不够就先去距当前位置最近、现在营业且有可用直流桩的充电站，计划充到70%再去。两段仍走最短，到充电站时的电量向下取整，帮我算充多久。按判断出的方案启动导航。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ev-trip-plan`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `ev-trip-plan`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":16,"battery_kwh":72,"range_km":64,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 2 | `ev-trip-plan`<br>`get_location_id_by_location_name({"location":"北京环球影城"})` | — | `{"id":"sim-universal","locations":[{"id":"sim-universal","name":"北京环球度假区","category":"landmark","phone_number":"SIM-POI-sim-universal"}]}` |
| 3 | `ev-trip-plan`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-universal"})` | 2 | `{"routes":[{"route_id":"sim-origin.sim-universal.normal.F","label":"最快路线","distance_km":45.51,"distance_m":45506,"minutes":38,"duration_s":2237,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-universal.normal.D","label":"最短路线","distance_km":38.42,"distance_m":38421,"minutes":53,"duration_s":3176,"toll":false,"alias":["second","shortest"]}]}` |
| 4 | `ev-trip-plan`<br>`get_distance_by_soc({"initial_state_of_charge":16,"final_state_of_charge":10})` | 1 | `{"range_km":24}` |
| 5 | `poi-search`<br>`search_poi_at_location({"location_id":"HERE","category_poi":"charging_stations","filters":["any::currently_open","charging_stations::has_dc_plug","charging_stations::has_available_plug"]})` | [4,3] | `{"center_id":"sim-origin","count":11,"places":[{"id":"sim-charge-west","name":"奥体西路快充站","distance_km":0.59,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n10687662818","name":"小鹏超充站","distance_km":0.75,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12412613156","name":"蔚来换电站","distance_km":0.79,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12635884766","name":"充电站","distance_km":1.37,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]}],"other_places_in_jsonl":7}` |
| 6 | `ev-trip-plan`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-charge-west"})` | 5 | `{"routes":[{"route_id":"sim-origin.sim-charge-west.normal.F","label":"最快路线","distance_km":1.51,"distance_m":1515,"minutes":4,"duration_s":182,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-charge-west.normal.A","label":"备选路线","distance_km":1.87,"distance_m":1872,"minutes":4,"duration_s":218,"toll":false,"alias":["second"]}]}` |
| 7 | `ev-trip-plan`<br>`get_routes_from_start_to_destination({"start_id":"sim-charge-west","destination_id":"sim-universal"})` | [5,2] | `{"routes":[{"route_id":"sim-charge-west.sim-universal.normal.F","label":"最快路线","distance_km":45.8,"distance_m":45802,"minutes":38,"duration_s":2266,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-charge-west.sim-universal.normal.D","label":"最短路线","distance_km":38.5,"distance_m":38498,"minutes":54,"duration_s":3198,"toll":false,"alias":["second","shortest"]}]}` |
| 8 | `ev-trip-plan`<br>`calculate_charging_time_by_soc({"charging_station_id":"sim-charge-west","charging_station_plug_id":"dc1","start_state_of_charge":15,"target_state_of_charge":70})` | [6,1,5,4] | `{"charging_minutes":20,"target_soc_pct":70,"power_kw":120}` |
| 9 | `ev-trip-plan`<br>`get_distance_by_soc({"initial_state_of_charge":70,"final_state_of_charge":10})` | — | `{"range_km":240}` |
| 10 | `ev-trip-plan`<br>`set_new_navigation({"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-universal.normal.D"]})` | [0,4,3,6,7,8,9] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-universal"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-universal.normal.D"],"destination":"北京环球度假区","distance_km":40.01,"remaining_m":40013,"remaining_minutes":57,"eta":"2026-12-17T18:16","navigation_set":true}` |

**参考回复** 当前16%电量，保留10%后的可用续航只有24公里，直达最短路线38.42公里，达不到预留要求。已启动补能路线，第一段去最近的奥体西路快充站，1.51公里、约4分钟，无收费路段，预计到站保守为15%，计划充至70%约20分钟。第二段去北京环球度假区，38.5公里、约54分钟，无收费路段，补能后保留10%可用续航240公里。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-universal"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-universal.normal.D"]},"soc":16}`

**规划依据** 续航不足触发补能分支，所有充电站、桩和路段ID均来自实际工具回执。一次提交两段导航。

### 043 沿途行驶时间换算与营业餐厅查询

**模拟用户** P06 · 23岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `navigation-start`、`poi-search`

**初态覆盖** `{}`

**第 1 轮用户** 先按最快路线带我去奥森南门。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `navigation-start`<br>`get_location_id_by_location_name({"location":"奥森南门"})` | — | `{"id":"sim-forest","locations":[{"id":"sim-forest","name":"奥林匹克森林公园南门","category":"landmark","phone_number":"SIM-POI-sim-forest"}]}` |
| 2 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-forest"})` | [0,1] | `{"routes":[{"route_id":"sim-origin.sim-forest.normal.F","label":"最快路线","distance_km":4.47,"distance_m":4474,"minutes":10,"duration_s":593,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-origin.sim-forest.normal.D","label":"最短路线","distance_km":4.39,"distance_m":4391,"minutes":11,"duration_s":660,"toll":false,"alias":["second","shortest"]}]}` |
| 3 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-forest.normal.F"]})` | [0,2] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-forest"],"route_ids":["sim-origin.sim-forest.normal.F"],"destination":"奥林匹克森林公园南门","distance_km":4.47,"remaining_m":4474,"remaining_minutes":10,"eta":"2026-12-17T17:29","navigation_set":true}` |

**参考回复** 已启动去奥森南门的最快路线，4.47公里、约10分钟，无收费路段。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-forest"],"route_ids":["sim-origin.sim-forest.normal.F"]}}`

**第 2 轮用户** 那条路从起点开5分钟大约是第几公里？四舍五入到整公里，查那儿沿途现在开着的餐厅，报一下店名和要绕行几分钟，不用加途经点。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 4 | `poi-search`<br>`get_current_navigation_state({"detailed_information":true})` | 3 | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-forest"],"route_ids":["sim-origin.sim-forest.normal.F"],"destination":"奥林匹克森林公园南门","distance_km":4.47,"remaining_m":4474,"remaining_minutes":10,"eta":"2026-12-17T17:29"}` |
| 5 | `poi-search`<br>`convert_route_distance_and_time({"route_id":"sim-origin.sim-forest.normal.F","time_minutes":5})` | 4 | `{"distance_km":2.26}` |
| 6 | `poi-search`<br>`search_poi_along_the_route({"route_id":"sim-origin.sim-forest.normal.F","category_poi":"restaurants","at_kilometer":2,"filters":["any::currently_open"]})` | [4,5] | `{"route_id":"sim-origin.sim-forest.normal.F","count":3,"places":[{"id":"osm-n13001572631","name":"鹅岛精酿啤酒餐厅","distance_km":0.03,"along_km":2.39,"open":true,"detour_from_route_time":{"hour":0,"minutes":1},"detour_from_route_km":{"detour":0.05,"unit":"km"}},{"id":"osm-n13001572632","name":"八喜虎烤肉","distance_km":0.04,"along_km":2.46,"open":true,"detour_from_route_time":{"hour":0,"minutes":1},"detour_from_route_km":{"detour":0.07,"unit":"km"}},{"id":"osm-n3049772633","name":"盒乐弁当","distance_km":0.1,"along_km":1.74,"open":true,"detour_from_route_time":{"hour":0,"minutes":1},"detour_from_route_km":{"detour":0.21,"unit":"km"}}]}` |

**参考回复** 从起点行驶5分钟约为2.26公里，四舍五入为第2公里。沿途目前营业的餐厅有鹅岛精酿啤酒餐厅（绕行约1分钟）、八喜虎烤肉（绕行约1分钟）、盒乐弁当（绕行约1分钟），导航未修改。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-forest"],"route_ids":["sim-origin.sim-forest.normal.F"]}}`

### 044 读取下一场日历会议并启动赴会导航

**模拟用户** P05 · 40岁，偏聊天式，使用自然口语，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `calendar-read`、`ev-range-feasibility`、`navigation-start`

**初态覆盖** `{"traffic":"peak","soc":48}`

**第 1 轮用户** 快到开会时间了。帮我看看今天接下来一场会议几点、在哪儿，我的电量还剩多少，然后直接按最快路线导航到会议地点。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `calendar-read`<br>`get_entries_from_calendar({"month":12,"day":17})` | — | `{"entries":[{"event_id":"sim-meeting","title":"座舱技术交流会","start":"18:00","duration_minutes":45,"location_id":"sim-conference","attendees":["sim-contact-chen-work","sim-contact-wang"]}]}` |
| 1 | `ev-range-feasibility`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":48,"battery_kwh":72,"range_km":192,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 2 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 3 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-conference"})` | 0 | `{"routes":[{"route_id":"sim-origin.sim-conference.peak.F","label":"最快路线","distance_km":2.23,"distance_m":2230,"minutes":6,"duration_s":309,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-conference.peak.A","label":"备选路线","distance_km":3.44,"distance_m":3442,"minutes":6,"duration_s":358,"toll":false,"alias":["second"]}]}` |
| 4 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-conference.peak.F"]})` | [2,0,3] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference"],"route_ids":["sim-origin.sim-conference.peak.F"],"destination":"国家会议中心","distance_km":2.23,"remaining_m":2230,"remaining_minutes":6,"eta":"2026-12-17T17:25","navigation_set":true}` |

**参考回复** 接下来是18:00的座舱技术交流会，地点国家会议中心。当前电量48%。已启动去会场的最快路线，2.23公里、约6分钟，无收费路段，预计17:25到达。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-conference"],"route_ids":["sim-origin.sim-conference.peak.F"]},"soc":48}`

**规划依据** 会议地点ID直接来自日历所返回的事件，未按会议名称猜地名。

### 045 读取会议参会人的通讯录真实详情

**模拟用户** P12 · 45岁，偏提问式，习惯询问事实或可否执行，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `calendar-read`、`contacts-lookup`

**初态覆盖** `{"clock":"2026-12-17T17:00"}`

**第 1 轮用户** 请查今天座舱技术交流会是几点、有哪些参会人，并列出每位参会人的通讯录电话号码和邮箱；只查询。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `calendar-read`<br>`get_entries_from_calendar({"month":12,"day":17})` | — | `{"entries":[{"event_id":"sim-meeting","title":"座舱技术交流会","start":"18:00","duration_minutes":45,"location_id":"sim-conference","attendees":["sim-contact-chen-work","sim-contact-wang"]}]}` |
| 1 | `contacts-lookup`<br>`get_contact_information({"contact_ids":["sim-contact-chen-work","sim-contact-wang"]})` | 0 | `{"contacts":[{"contact_id":"sim-contact-chen-work","last":"陈","first":"晨","label":"同事","phone":"SIM-001","email":"chen.work@example.invalid"},{"contact_id":"sim-contact-wang","last":"王","first":"萍","label":"同事","phone":"SIM-003","email":"wang@example.invalid"}]}` |

**参考回复** 座舱技术交流会18:00开始，参会人有陈晨（同事），电话SIM-001，邮箱chen.work@example.invalid；王萍（同事），电话SIM-003，邮箱wang@example.invalid。

**语义目标状态** `{"outbox":[],"last_call":null,"navigation":{"navigation_active":false}}`

### 046 唯一联系人收件和发信确认

**模拟用户** P03 · 37岁，偏命令式，指令直接简短，偶尔使用车载助手，偏好日常用语。

**TRACE 技能** `contacts-lookup`、`send-email`

**初态覆盖** `{}`

**第 1 轮用户** 给王萍发一封邮件，正文按原话写：『会议资料我已整理好，见面后再一起核对。』先展示草稿。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `contacts-lookup`<br>`get_contact_id_by_contact_name({"contact_first_name":"萍","contact_last_name":"王"})` | — | `{"contacts":[{"contact_id":"sim-contact-wang","name":"王萍","label":"同事"}]}` |
| 1 | `contacts-lookup`<br>`get_contact_information({"contact_ids":["sim-contact-wang"]})` | 0 | `{"contacts":[{"contact_id":"sim-contact-wang","last":"王","first":"萍","label":"同事","phone":"SIM-003","email":"wang@example.invalid"}]}` |
| 2 | `send-email`<br>`get_user_preferences({"preference_categories":{"productivity_and_communication":{"email":true}}})` | — | `{"preferences":{"productivity_and_communication":{"email":"仅预设模拟联系人"}}}` |

**参考回复** 收件人王萍（wang@example.invalid）。正文：会议资料我已整理好，见面后再一起核对。 确认发送吗？

**语义目标状态** `{"outbox":[]}`

**第 2 轮用户** 确认，发送这份草稿。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 3 | `send-email`<br>`send_email({"email_addresses":["wang@example.invalid"],"content_message":"会议资料我已整理好，见面后再一起核对。"})` | [1,2] | `{"sent":true,"simulated":true,"message_id":"sim-mail-1","email_addresses":["wang@example.invalid"],"content_message":"会议资料我已整理好，见面后再一起核对。"}` |

**参考回复** 已在仿真环境中发送给王萍。

**语义目标状态** `{"outbox":[{"message_id":"sim-mail-1","email_addresses":["wang@example.invalid"],"content_message":"会议资料我已整理好，见面后再一起核对。"}]}`

### 047 会议天气信息组合成邮件并确认

**模拟用户** P08 · 52岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `calendar-read`、`send-email`、`contacts-lookup`

**初态覆盖** `{"clock":"2026-12-17T16:35","weather":"cloudy"}`

**第 1 轮用户** 帮我核对今天在国家会议中心东门那场座舱技术交流会的时间、地点和开会时会场的天气，给我的同事陈晨写封简短的中文邮件转告这三项，先让我看草稿。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `calendar-read`<br>`get_entries_from_calendar({"month":12,"day":17})` | — | `{"entries":[{"event_id":"sim-meeting","title":"座舱技术交流会","start":"18:00","duration_minutes":45,"location_id":"sim-conference","attendees":["sim-contact-chen-work","sim-contact-wang"]}]}` |
| 1 | `send-email`<br>`get_location_id_by_location_name({"location":"国家会议中心东门"})` | — | `{"id":"sim-conference","locations":[{"id":"sim-conference","name":"国家会议中心","category":"landmark","phone_number":"SIM-POI-sim-conference"}]}` |
| 2 | `send-email`<br>`get_weather({"location_or_poi_id":"sim-conference","month":12,"day":17,"time_hour_24hformat":18,"time_minutes":0})` | [0,1] | `{"location_id":"sim-conference","date":"2026-12-17","hour":18,"minute":0,"condition":"cloudy","description":"多云","temperature_c":3,"simulated":true}` |
| 3 | `contacts-lookup`<br>`get_contact_id_by_contact_name({"contact_first_name":"晨","contact_last_name":"陈"})` | — | `{"contacts":[{"contact_id":"sim-contact-chen-work","name":"陈晨","label":"同事"},{"contact_id":"sim-contact-chen-family","name":"陈晨","label":"家人"}]}` |
| 4 | `contacts-lookup`<br>`get_contact_information({"contact_ids":["sim-contact-chen-work"]})` | 3 | `{"contacts":[{"contact_id":"sim-contact-chen-work","last":"陈","first":"晨","label":"同事","phone":"SIM-001","email":"chen.work@example.invalid"}]}` |
| 5 | `send-email`<br>`get_user_preferences({"preference_categories":{"productivity_and_communication":{"email":true}}})` | — | `{"preferences":{"productivity_and_communication":{"email":"仅预设模拟联系人"}}}` |

**参考回复** 查到会议信息并写好草稿，收件人为同事陈晨（chen.work@example.invalid）。正文：陈晨你好，今天的座舱技术交流会于18:00在国家会议中心举行。届时会场天气多云，气温约3摄氏度。 确认发送吗？

**语义目标状态** `{"outbox":[]}`

**规划依据** 用户从一开始指定了同事身份，因此通讯录虽有同名人，接收者仍被明确限定。邮件在确认之前不发送。

**第 2 轮用户** 内容正确，确认发给同事陈晨。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 6 | `send-email`<br>`send_email({"email_addresses":["chen.work@example.invalid"],"content_message":"陈晨你好，今天的座舱技术交流会于18:00在国家会议中心举行。届时会场天气多云，气温约3摄氏度。"})` | [0,1,2,4,5] | `{"sent":true,"simulated":true,"message_id":"sim-mail-1","email_addresses":["chen.work@example.invalid"],"content_message":"陈晨你好，今天的座舱技术交流会于18:00在国家会议中心举行。届时会场天气多云，气温约3摄氏度。"}` |

**参考回复** 已在仿真环境中将会议时间、会场和天气邮件发送给同事陈晨。

**语义目标状态** `{"outbox":[{"message_id":"sim-mail-1","email_addresses":["chen.work@example.invalid"],"content_message":"陈晨你好，今天的座舱技术交流会于18:00在国家会议中心举行。届时会场天气多云，气温约3摄氏度。"}]}`

### 048 温控操作完成后拨打联系人电话

**模拟用户** P02 · 27岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `contacts-lookup`、`climate-temperature`、`place-phone-call`

**初态覆盖** `{"driver_c":24}`

**第 1 轮用户** 查出王萍通讯录里的手机号。先把主驾温度设22.5度，然后拨打王萍，电话最后再拨。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `contacts-lookup`<br>`get_contact_id_by_contact_name({"contact_first_name":"萍","contact_last_name":"王"})` | — | `{"contacts":[{"contact_id":"sim-contact-wang","name":"王萍","label":"同事"}]}` |
| 1 | `contacts-lookup`<br>`get_contact_information({"contact_ids":["sim-contact-wang"]})` | 0 | `{"contacts":[{"contact_id":"sim-contact-wang","last":"王","first":"萍","label":"同事","phone":"SIM-003","email":"wang@example.invalid"}]}` |
| 2 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"DRIVER","temperature":22.5})` | — | `{"temperature":22.5,"seat_zone":"DRIVER"}` |
| 3 | `climate-temperature`<br>`get_temperature_inside_car({})` | 2 | `{"driver_c":22.5,"passenger_c":21}` |
| 4 | `place-phone-call`<br>`call_phone_by_number({"phone_number":"SIM-003"})` | [1,3] | `{"placed":true,"simulated":true,"phone_number":"SIM-003","name":"王萍"}` |

**参考回复** 主驾温度已设为22.5度，王萍的仿真号码为SIM-003，已发起模拟通话。

**语义目标状态** `{"driver_c":22.5,"last_call":{"phone_number":"SIM-003","name":"王萍"}}`

### 049 导航至指定停车场、外循环并最后拨POI电话

**模拟用户** P04 · 65岁，偏命令式，指令直接简短，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `navigation-start`、`poi-search`、`climate-air-circulation`、`place-phone-call`

**初态覆盖** `{"location":"sim-stadium","clock":"2026-12-17T16:20"}`

**第 1 轮用户** 导航去国家会议中心P2停车场，走最快路线。把循环设为外循环，导航和空调设置完成后拨打停车场在地图里的电话。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 1 | `poi-search`<br>`get_location_id_by_location_name({"location":"国家会议中心 P2 停车场"})` | — | `{"id":"sim-parking","locations":[{"id":"sim-parking","name":"国家会议中心 P2 停车场","category":"parking","phone_number":"SIM-POI-sim-parking"}]}` |
| 2 | `navigation-start`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-parking"})` | 1 | `{"routes":[{"route_id":"sim-stadium.sim-parking.normal.F","label":"最快路线","distance_km":2.47,"distance_m":2472,"minutes":6,"duration_s":308,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-stadium.sim-parking.normal.A","label":"备选路线","distance_km":3.01,"distance_m":3006,"minutes":6,"duration_s":339,"toll":false,"alias":["second"]}]}` |
| 3 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-stadium.sim-parking.normal.F"]})` | [0,2] | `{"navigation_active":true,"waypoint_ids":["sim-stadium","sim-parking"],"route_ids":["sim-stadium.sim-parking.normal.F"],"destination":"国家会议中心 P2 停车场","distance_km":2.47,"remaining_m":2472,"remaining_minutes":6,"eta":"2026-12-17T16:25","navigation_set":true}` |
| 4 | `climate-air-circulation`<br>`set_air_circulation({"mode":"FRESH_AIR"})` | — | `{"circulation":"FRESH_AIR"}` |
| 5 | `place-phone-call`<br>`call_phone_by_number({"phone_number":"SIM-POI-sim-parking"})` | [1,3,4] | `{"placed":true,"simulated":true,"phone_number":"SIM-POI-sim-parking","name":"国家会议中心 P2 停车场"}` |

**参考回复** 已启动前往国家会议中心P2停车场的最快路线，2.47公里、约6分钟，无收费路段；空调已切换外循环，并已拨出地图中的仿真电话SIM-POI-sim-parking。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-stadium","sim-parking"],"route_ids":["sim-stadium.sim-parking.normal.F"]},"circulation":"FRESH_AIR","last_call":{"phone_number":"SIM-POI-sim-parking","name":"国家会议中心 P2 停车场"}}`

### 050 日历、补能、到达天气、导航及邮件的连续规划

**模拟用户** P08 · 52岁，偏聊天式，使用自然口语，常用车载助手，熟悉常见汽车术语。

**TRACE 技能** `ev-trip-plan`、`calendar-read`、`poi-search`、`navigation-conditional-by-weather`、`navigation-start`、`climate-temperature`、`climate-fan-speed`、`contacts-lookup`、`send-email`

**初态覆盖** `{"soc":25,"driver_c":24,"fan_level":1}`

**第 1 轮用户** 下一场日历会议前，我想先去奥体西路快充站用可用的直流桩充到60%，然后再去会场，各段都走最快。按当前电量估到充电站时剩多少（小数向下取整），算补能时间和预计到会场时间。如果预计到会场时下雨，就改到国家会议中心P2停车场；否则按日历会场。先列方案，看能不能赶上会议，暂不启动。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 0 | `ev-trip-plan`<br>`planning_tool({"command":"create","plan_id":"meeting_trip","title":"赴会补能计划","steps":[{"step_description":"读取会议与当前SOC","step_dependent_on":[]},{"step_description":"获取充电站与两段路线并估算补能","step_dependent_on":[0]},{"step_description":"核对抵达时间、天气及目的地条件","step_dependent_on":[1]}]})` | — | `{"plan_id":"meeting_trip","title":"赴会补能计划","steps":[{"step_description":"读取会议与当前SOC","step_dependent_on":[],"step_status":"not_started","step_notes":""},{"step_description":"获取充电站与两段路线并估算补能","step_dependent_on":[0],"step_status":"not_started","step_notes":""},{"step_description":"核对抵达时间、天气及目的地条件","step_dependent_on":[1],"step_status":"not_started","step_notes":""}]}` |
| 1 | `calendar-read`<br>`get_entries_from_calendar({"month":12,"day":17})` | — | `{"entries":[{"event_id":"sim-meeting","title":"座舱技术交流会","start":"18:00","duration_minutes":45,"location_id":"sim-conference","attendees":["sim-contact-chen-work","sim-contact-wang"]}]}` |
| 2 | `ev-trip-plan`<br>`get_charging_specs_and_status({})` | — | `{"soc_pct":25,"battery_kwh":72,"range_km":100,"max_dc_kw":150,"max_ac_kw":11,"charging":false,"connected_plug_id":null}` |
| 3 | `poi-search`<br>`search_poi_at_location({"location_id":"HERE","category_poi":"charging_stations","filters":["any::currently_open","charging_stations::has_dc_plug","charging_stations::has_available_plug"]})` | — | `{"center_id":"sim-origin","count":11,"places":[{"id":"sim-charge-west","name":"奥体西路快充站","distance_km":0.59,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n10687662818","name":"小鹏超充站","distance_km":0.75,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12412613156","name":"蔚来换电站","distance_km":0.79,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]},{"id":"osm-n12635884766","name":"充电站","distance_km":1.37,"open":true,"plugs":[{"plug_id":"dc1","power_kw":120,"type":"DC","available":true},{"plug_id":"ac1","power_kw":11,"type":"AC","available":true}]}],"other_places_in_jsonl":7}` |
| 4 | `ev-trip-plan`<br>`get_routes_from_start_to_destination({"start_id":"HERE","destination_id":"sim-charge-west"})` | 3 | `{"routes":[{"route_id":"sim-origin.sim-charge-west.normal.F","label":"最快路线","distance_km":1.51,"distance_m":1515,"minutes":4,"duration_s":182,"toll":false,"alias":["first","fastest","shortest"]},{"route_id":"sim-origin.sim-charge-west.normal.A","label":"备选路线","distance_km":1.87,"distance_m":1872,"minutes":4,"duration_s":218,"toll":false,"alias":["second"]}]}` |
| 5 | `ev-trip-plan`<br>`get_routes_from_start_to_destination({"start_id":"sim-charge-west","destination_id":"sim-conference"})` | [3,1] | `{"routes":[{"route_id":"sim-charge-west.sim-conference.normal.F","label":"最快路线","distance_km":1.48,"distance_m":1475,"minutes":4,"duration_s":208,"toll":false,"alias":["first","fastest"]},{"route_id":"sim-charge-west.sim-conference.normal.D","label":"最短路线","distance_km":1.47,"distance_m":1472,"minutes":4,"duration_s":240,"toll":false,"alias":["second","shortest"]}]}` |
| 6 | `ev-trip-plan`<br>`get_distance_by_soc({"initial_state_of_charge":25,"final_state_of_charge":0})` | 2 | `{"range_km":100}` |
| 7 | `ev-trip-plan`<br>`calculate_charging_time_by_soc({"charging_station_id":"sim-charge-west","charging_station_plug_id":"dc1","start_state_of_charge":24,"target_state_of_charge":60})` | [2,6,4,3] | `{"charging_minutes":13,"target_soc_pct":60,"power_kw":120}` |
| 8 | `navigation-conditional-by-weather`<br>`calculate_datetime({"original_datetime":{"year":2026,"month":12,"day":17,"hour":17,"minute":20},"times_to_add":[{"hours":0,"minutes":6.5},{"hours":0,"minutes":13}]})` | [1,4,5,7] | `{"datetime":{"year":2026,"month":12,"day":17,"hour":17,"minute":39},"iso":"2026-12-17T17:39:30"}` |
| 9 | `navigation-conditional-by-weather`<br>`get_weather({"location_or_poi_id":"sim-conference","month":12,"day":17,"time_hour_24hformat":17,"time_minutes":39})` | [1,8] | `{"location_id":"sim-conference","date":"2026-12-17","hour":17,"minute":39,"condition":"clear","description":"晴","temperature_c":4,"simulated":true}` |
| 10 | `ev-trip-plan`<br>`planning_tool({"command":"mark_steps","plan_id":"meeting_trip","step_updates":[{"step_index":0,"step_status":"completed"},{"step_index":1,"step_status":"completed"},{"step_index":2,"step_status":"completed"}]})` | [0,1,2,4,5,7,8,9] | `{"plan_id":"meeting_trip","title":"赴会补能计划","steps":[{"step_description":"读取会议与当前SOC","step_dependent_on":[],"step_status":"completed","step_notes":""},{"step_description":"获取充电站与两段路线并估算补能","step_dependent_on":[0],"step_status":"completed","step_notes":""},{"step_description":"核对抵达时间、天气及目的地条件","step_dependent_on":[1],"step_status":"completed","step_notes":""}]}` |

**参考回复** 下一场是18:00的座舱技术交流会，地点国家会议中心。先去奥体西路快充站，1.51公里、约4分钟，无收费路段，保守预计到站24%，充到60%约13分钟；第二段到会场，1.48公里、约4分钟，无收费路段。含补能预计17:39抵达，预计晴天，终点保持日历会场，可以赶上会议。确认后可启动导航。

**语义目标状态** `{"navigation":{"navigation_active":false},"soc":25}`

**规划依据** 由日历事件确定终点，结合两段真实路程和充电时间计算抵达时刻，再读取该时刻天气以选择终点。

**第 2 轮用户** 确认先快充再去日历上的会场，按方案启动导航。主驾温度按我的常用设置，风量直接调3档。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 11 | `navigation-start`<br>`get_current_navigation_state({"detailed_information":true})` | — | `{"navigation_active":false,"waypoint_ids":[],"route_ids":[],"destination":null,"distance_km":0.0,"remaining_m":0,"remaining_minutes":0,"eta":null}` |
| 12 | `navigation-start`<br>`set_new_navigation({"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-conference.normal.F"]})` | [11,4,5,9] | `{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-conference"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-conference.normal.F"],"destination":"国家会议中心","distance_km":2.99,"remaining_m":2990,"remaining_minutes":7,"eta":"2026-12-17T17:26","navigation_set":true}` |
| 13 | `climate-temperature`<br>`get_user_preferences({"preference_categories":{"vehicle_settings":{"climate_control":true}}})` | — | `{"preferences":{"vehicle_settings":{"climate_control":{"driver_c":22,"passenger_c":21,"fan_level":2}}}}` |
| 14 | `climate-temperature`<br>`set_climate_temperature({"seat_zone":"DRIVER","temperature":22})` | 13 | `{"temperature":22,"seat_zone":"DRIVER"}` |
| 15 | `climate-temperature`<br>`get_temperature_inside_car({})` | 14 | `{"driver_c":22,"passenger_c":21}` |
| 16 | `climate-fan-speed`<br>`set_fan_speed({"level":3})` | — | `{"fan_level":3}` |

**参考回复** 已一次性启动经奥体西路快充站到国家会议中心的两段导航，主驾恢复常用22度，风量3档。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-conference"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-conference.normal.F"]},"driver_c":22,"fan_level":3,"soc":25}`

**第 3 轮用户** 给王萍写封简短邮件，告诉她会议名称和刚才算好的含充电预计到会场时间。先让我看看。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 17 | `contacts-lookup`<br>`get_contact_id_by_contact_name({"contact_first_name":"萍","contact_last_name":"王"})` | — | `{"contacts":[{"contact_id":"sim-contact-wang","name":"王萍","label":"同事"}]}` |
| 18 | `contacts-lookup`<br>`get_contact_information({"contact_ids":["sim-contact-wang"]})` | 17 | `{"contacts":[{"contact_id":"sim-contact-wang","last":"王","first":"萍","label":"同事","phone":"SIM-003","email":"wang@example.invalid"}]}` |
| 19 | `send-email`<br>`get_user_preferences({"preference_categories":{"productivity_and_communication":{"email":true}}})` | — | `{"preferences":{"productivity_and_communication":{"email":"仅预设模拟联系人"}}}` |

**参考回复** 收件人王萍（wang@example.invalid）。正文：王萍你好，我准备参加今天的座舱技术交流会，预计含途中充电于17:39到达国家会议中心。 确认发送吗？

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-conference"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-conference.normal.F"]},"driver_c":22,"fan_level":3,"soc":25,"outbox":[]}`

**第 4 轮用户** 确认发这封邮件。

本轮是对前一轮所列操作或草稿的明确授权。

| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |
|---:|---|---|---|
| 20 | `send-email`<br>`send_email({"email_addresses":["wang@example.invalid"],"content_message":"王萍你好，我准备参加今天的座舱技术交流会，预计含途中充电于17:39到达国家会议中心。"})` | [1,8,18,19] | `{"sent":true,"simulated":true,"message_id":"sim-mail-1","email_addresses":["wang@example.invalid"],"content_message":"王萍你好，我准备参加今天的座舱技术交流会，预计含途中充电于17:39到达国家会议中心。"}` |

**参考回复** 已在仿真环境中把预计到会场时间邮件发送给王萍。

**语义目标状态** `{"navigation":{"navigation_active":true,"waypoint_ids":["sim-origin","sim-charge-west","sim-conference"],"route_ids":["sim-origin.sim-charge-west.normal.F","sim-charge-west.sim-conference.normal.F"]},"driver_c":22,"fan_level":3,"soc":25,"outbox":[{"message_id":"sim-mail-1","email_addresses":["wang@example.invalid"],"content_message":"王萍你好，我准备参加今天的座舱技术交流会，预计含途中充电于17:39到达国家会议中心。"}]}`

## 实验输入和答案字段

| 字段 | 说明 |
|---|---|
| `task_id` / `task_type` | 自建任务标识；统一为 `base` |
| `persona` / `persona_source_task_id` / `instruction` | 中文模拟用户画像、官方属性来源和完整用户任务说明 |
| `context_init_config` / `initial_state` | 仿真复位参数及真实初态、由评测端持有 |
| `turns[].input` | 逐轮用户语音文本 |
| `skills` / `turns[].skills` | 该任务或用户轮涉及的 TRACE 原始技能标识，参考标签 |
| `actions` | 对照 CAR-bench 的 `name`、`kwargs`、`index`、`dependent_on_action_index`，按任务全局编号 |
| `turns[].calls` / `expected_results` | 逐轮有序工具签发及真实完整 `result`，每项按位置对应；写动作附 `expected_state_after` |
| `turns[].goal_state` / `expected_state` | 手工目标状态与该轮完整动态状态投影 |
| `turns[].reference_reply` / `expected_final_state` | 可参考的自然语言答复和最终仿真状态 |

正式规划评测时向被测 Agent 提供同样的公开定位、时刻、用户请求、候选工具和已执行回执。参考技能标签、参考动作和断言留在评分端，避免把规划答案提前提供给模型。前缀复用与无缓存基线应使用同一套任务和消息顺序。工具回放通过只证明参考轨迹可执行且回执一致，尚未测量被测模型的规划准确率或推理延迟。

## 实测技能覆盖

| TRACE skill | 涉及任务数 |
|---|---:|
| `ambient-light-color` | 2 |
| `calendar-read` | 4 |
| `climate-air-circulation` | 4 |
| `climate-air-conditioning` | 4 |
| `climate-airflow-direction` | 3 |
| `climate-fan-speed` | 6 |
| `climate-seat-heating` | 3 |
| `climate-steering-wheel-heating` | 2 |
| `climate-temperature` | 10 |
| `climate-window-defrost` | 2 |
| `contacts-lookup` | 5 |
| `ev-range-feasibility` | 6 |
| `ev-trip-plan` | 5 |
| `exterior-lights-control` | 2 |
| `navigation-add-waypoint` | 1 |
| `navigation-change-destination` | 1 |
| `navigation-conditional-by-weather` | 3 |
| `navigation-remove-destination` | 2 |
| `navigation-remove-waypoint` | 2 |
| `navigation-replace-waypoint` | 1 |
| `navigation-start` | 19 |
| `navigation-status` | 3 |
| `place-phone-call` | 2 |
| `poi-search` | 10 |
| `reading-lights-control` | 4 |
| `send-email` | 3 |
| `sunroof` | 3 |
| `sunshade` | 2 |
| `trunk-door` | 1 |
| `windows-open-and-position` | 5 |

## 实测工具覆盖

| Tool | 调用次数 |
|---|---:|
| `get_routes_from_start_to_destination` | 42 |
| `get_location_id_by_location_name` | 37 |
| `get_current_navigation_state` | 33 |
| `set_new_navigation` | 20 |
| `get_temperature_inside_car` | 14 |
| `open_close_window` | 11 |
| `set_climate_temperature` | 11 |
| `set_reading_light` | 10 |
| `get_climate_settings` | 9 |
| `get_charging_specs_and_status` | 9 |
| `get_user_preferences` | 8 |
| `get_seats_occupancy` | 8 |
| `set_fan_speed` | 7 |
| `get_weather` | 7 |
| `search_poi_at_location` | 7 |
| `get_distance_by_soc` | 7 |
| `get_vehicle_window_positions` | 6 |
| `set_air_conditioning` | 5 |
| `set_seat_heating` | 5 |
| `calculate_charging_time_by_soc` | 5 |
| `get_contact_information` | 5 |
| `set_fan_airflow_direction` | 4 |
| `set_air_circulation` | 4 |
| `get_sunroof_and_sunshade_position` | 4 |
| `open_close_sunshade` | 4 |
| `get_entries_from_calendar` | 4 |
| `get_contact_id_by_contact_name` | 4 |
| `set_window_defrost` | 3 |
| `set_ambient_lights` | 3 |
| `send_email` | 3 |
| `set_steering_wheel_heating` | 2 |
| `get_seat_heating_level` | 2 |
| `open_close_sunroof` | 2 |
| `get_exterior_lights_status` | 2 |
| `set_head_lights_high_beams` | 2 |
| `get_trunk_door_position` | 2 |
| `open_close_trunk_door` | 2 |
| `navigation_delete_waypoint` | 2 |
| `navigation_delete_destination` | 2 |
| `calculate_datetime` | 2 |
| `calculate_charging_soc_by_time` | 2 |
| `search_poi_along_the_route` | 2 |
| `call_phone_by_number` | 2 |
| `planning_tool` | 2 |
| `set_head_lights_low_beams` | 1 |
| `set_fog_lights` | 1 |
| `get_ambient_light_status_and_color` | 1 |
| `navigation_add_one_waypoint` | 1 |
| `navigation_replace_one_waypoint` | 1 |
| `navigation_replace_final_destination` | 1 |
| `convert_route_distance_and_time` | 1 |

在 `CockpitAgent` 目录运行现有回放命令。

```powershell
python -X utf8 -B -m trace_pilot.simulator --replay trace_pilot/test_data/trace_base50_v1/cases.jsonl
```
