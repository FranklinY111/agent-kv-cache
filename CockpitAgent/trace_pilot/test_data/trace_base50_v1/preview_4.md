# TRACE × 北京座舱仿真 Base v1 审阅稿

4 个原创中文任务，按 CAR-bench Base 任务的结构编写。在同一任务内保留用户多轮交互和状态，跨任务重置车况。

## 来源和范围

- CAR-bench 作者发布的原始数据集包含 100 个 Base 任务（训练和测试各 50 个），另外发布了功能缺失、消歧任务。该版选取其 Base 数据结构及模拟用户的年龄、沟通风格、助手使用频率作为依据。 [官方数据集](https://huggingface.co/datasets/johanneskirmayr/car-bench-dataset/tree/main/tasks) · [论文](https://arxiv.org/abs/2601.22027)
- 技能直接使用 TRACE 最终版 `skills_bank/` 的 30 个原始技能目录。本地缓存的 30 个原始 SKILL.md 均通过记录的 SHA-256 校验，版本为 `309714aa7dcc4c54ae1f7d2bff0fbc4908593285`。 [TRACE 最终技能库](https://github.com/Darwin-Agent/Car-bench-TRACE/tree/309714aa7dcc4c54ae1f7d2bff0fbc4908593285/skills_bank)
- 工具调用执行本项目北京仿真 `beijing` profile 的现有函数定义，路网、车况、日历、通讯录和补能公式均属仿真。所有地点、路线、充电桩、联系人、电话号码及回执字段以该环境为准。电话和邮件仅产生模拟状态。
- 用例均为意图明确、接口具备、条件可由真实回执直接决定的 Base 任务。安全授权和邮件草稿确认作为预设后续用户轮保留。动态条件的两个分支都是明确行为。
- 当前版采用固定中文用户消息以保证精确复现。`persona_source_task_id` 可追溯所采用的官方角色属性，具体请求和轨迹均为本次新编。北京仿真的日历为公共固定数据，`calendar_id` 留空。

## 数据规模及验证结果

共 **4 个任务 / 6 个用户轮 / 34 次工具调用**。2 个多轮任务，3 个跨技能任务，单任务平均 8.5 次调用（7–11 次）。其中 4 个任务有至少 5 次调用，2 个有至少 9 次调用。

原始 TRACE 技能覆盖 8/30 项，仿真工具覆盖 21/61 项。共 48 条显式行动依赖。参考轨迹回放 4/4 通过（34 次完整工具回执检查，174 个逐轮顶层状态字段检查）。

| 主要场景 | 数量 |
|---|---:|
| 座舱温控 | 1 |
| 导航与改线 | 1 |
| 补能与兴趣点 | 1 |
| 跨域协同 | 1 |

| 模拟用户 | CAR-bench 来源 | 沟通方式 | 使用经验 | 用例数 |
|---|---|---|---|---:|
| P01（32岁） | `base_2` | 偏命令式，指令直接简短 | 常用车载助手，熟悉常见汽车术语 | 1 |
| P06（23岁） | `base_5` | 偏聊天式，使用自然口语 | 偶尔使用车载助手，偏好日常用语 | 1 |
| P08（52岁） | `base_36` | 偏聊天式，使用自然口语 | 常用车载助手，熟悉常见汽车术语 | 1 |
| P10（32岁） | `base_13` | 偏提问式，习惯询问事实或可否执行 | 常用车载助手，熟悉常见汽车术语 | 1 |

## 4 例总览

| 编号 | 请求主题 | 用户 | 用户轮 | 工具调用 | 技能数 |
|---:|---|---|---:|---:|---:|
| 001 | 空调开启的车窗与风机联动 | P01 | 1 | 7 | 1 |
| 026 | 活动导航中插入咖啡途经点 | P06 | 2 | 9 | 2 |
| 042 | 低电量条件切换为补能导航 | P10 | 1 | 11 | 2 |
| 047 | 会议天气信息组合成邮件并确认 | P08 | 2 | 7 | 3 |

## 逐例参考轨迹

以下依赖序号从 0 开始，与 CAR-bench `actions.index` 对应。表内给出完整工具入参及回执中的决策相关字段。完整原始 JSON 回执（含路线几何、全部 POI 和所有字段）见 `preview_4.jsonl` 的 `turns[].expected_results`，与 `calls` 按同一顺序逐项对应。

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
| `calendar-read` | 1 |
| `climate-air-conditioning` | 1 |
| `contacts-lookup` | 1 |
| `ev-trip-plan` | 1 |
| `navigation-add-waypoint` | 1 |
| `navigation-start` | 1 |
| `poi-search` | 1 |
| `send-email` | 1 |

## 实测工具覆盖

| Tool | 调用次数 |
|---|---:|
| `get_routes_from_start_to_destination` | 6 |
| `get_location_id_by_location_name` | 4 |
| `get_current_navigation_state` | 3 |
| `open_close_window` | 2 |
| `set_new_navigation` | 2 |
| `get_distance_by_soc` | 2 |
| `get_climate_settings` | 1 |
| `get_vehicle_window_positions` | 1 |
| `set_fan_speed` | 1 |
| `set_air_conditioning` | 1 |
| `get_temperature_inside_car` | 1 |
| `navigation_add_one_waypoint` | 1 |
| `get_charging_specs_and_status` | 1 |
| `search_poi_at_location` | 1 |
| `calculate_charging_time_by_soc` | 1 |
| `get_entries_from_calendar` | 1 |
| `get_weather` | 1 |
| `get_contact_id_by_contact_name` | 1 |
| `get_contact_information` | 1 |
| `get_user_preferences` | 1 |
| `send_email` | 1 |

在 `CockpitAgent` 目录运行现有回放命令。

```powershell
python -X utf8 -B -m trace_pilot.simulator --replay trace_pilot/test_data/trace_base50_v1/preview_4.jsonl
```
