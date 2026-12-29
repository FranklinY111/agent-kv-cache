# V3 实现记录

|阶段|验收|状态|
|---|---|---|
|F0 平台入口|python v3_run.py --smoke|通过，北京工具真实回执|
|F1 角色、记忆和动作|python -m unittest test_lab test_context test_v3|19 项通过|
|F2 同模型并行|python v3_run.py --pilot --out results/v3_examples|通过，串行并行均生成轨迹|
|F3 目录和原样本|按 V3.md 完整重跑命令或按模块调用|各阶段已分批执行，输出齐全|
|F4 数据复核|python v3_check.py results/v3|通过，含两项补测|

## Run record
本目录无 git，不创建仓库。

- 语义和接口决策全文见 [ASSUMPTIONS.md](ASSUMPTIONS.md)。按项目 venv 在 prefix_lab 目录运行，以下各阶段最终命令均为退出码 0。F0 首先生成 results/v3_smoke.json。F1 最后增加 Windows 输入回归检查。
- F2 初版 results/v3_pilot 严格通过 1/16，调整固定提示加入分类示例后 results/v3_examples 为 15/16。均是开发脚本。F3 先调用 v3_trace.run(api, dest)，再另起相同配置的服务连续运行 v3_catalog.run(api, dest) 和 v3_cases.experiment(api, pool, city, dest)。两进程分时使用，均为单份权重 6 槽。另行执行 v3_policy.py、v3_probe.py 和 v3_gate.py，参数均为 results/v3。F4 生成 audit.json。主入口的整套单命令路径没有重新跑第二遍。
- 交互入口首次经 PowerShell 管道测试发现首条指令带 BOM，已剥离首字符标记并复测。明示两条偏好、双域执行、删除、缺值澄清共 5 轮符合预期，状态为风量 3 档、氛围灯蓝色。交互退出后模型服务关闭。
- v3_view.py 输出 v3.html。通过 Node 的简化 DOM 测试切换 896 个视图及三个目录选项，核过 V3.md 本地链接。没有浏览器视觉验收。
- 同系列审查两轮，首轮列出 5 项未声明语义和 2 项接口，次轮 0 项未声明语义和 1 项接口。按记录已补 A15–A21、A23，更正 A5、A12 和 A21。两轮原始意见见 SILENT_ASSUMPTION_SWEEP.json。末轮修改及补测复核仅由执行方检查，暂定。没有用占位数据代替实验结果。
## Deferred
新协议只开放风量与氛围灯两项写入。原六域脚本独立。未做跨用户长期存储、自由聊天偏好归纳、并发版本仲裁、网页工作台改造、真车或硬实时验证。
## Blockers
现有验收无阻塞。导航 18 对分歧已复现，尚未定位后端根因。具体限制及数字见 [报告](../../prefix_lab/V3.md)。
