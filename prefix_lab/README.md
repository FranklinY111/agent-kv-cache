# 座舱 Agent 前缀复用研究包

**联合构造与历史更新**　[架构与实验进度快照](CONSTRUCTION_STATUS.md) · [第一轮协议](CONSTRUCTION_PROTOCOL.md) · [第二轮协议](CONSTRUCTION_ROLLOUT.md) · [全量历史更新](INTEGRATED_OFFLINE.md)。区分候选覆盖、实机填参与模拟器闭环。

**隐状态选择子 Agent 与四域实测**　[交互查看选组、错派与冷热缓存](joint.html) · [TRINITY、LatentGate、CERA-MoA、AOrchestra 与同输入对照](DELEGATION.md) · [四域联合前缀树和 432 次生成实测](JOINT.md) · [原文路由入口](joint_route.py)。分别验证 114 次历史委派和含 30 份完整座舱技能的长目录，保留热缓存与长尾反例。

**隐状态门控和前缀复用**　[交互实验页](latent.html) · [方法、结果与限制](LATENT.md) · [本机推断](latent_infer.py) · [同一模型双 KV 验证](latent_shared.py)。覆盖原版 τ-bench 两域的用户隔离训练、真实逐步预填充、原文前缀树、条件填参及跨域对照。

**对比 ICML 2026 AOrchestra**　[原文解读与本地对照](AORCHESTRA.md) · [动态目录回放](ao_compare.py) · [委派选名实验](results/ao_compare/delegate/protocol.md)。分开检验上层怎样分配工具、下层怎样选名与目录顺序如何影响 KV 复用。

**自动划分子 Agent 与共享前缀**　[查看工具树和切换成本](scoped.html) · [算法、模型实测与复现](SCOPED.md) · [自定义工具输入](results/scoped/example.json) · [通用编译器](scoped_compile.py)。新增可重叠的查询工具、自动选择组数、按调用频率优化目录顺序和读写依赖调度。

**τ-bench 可学习编排器**　[交互对照与逐折工具目录](orchestration.html) · [方法、跨域泛化与复现](ORCHESTRATION.md) · [推断入口](orchestrate_infer.py)。在两域评估学习调用顺序、错派风险和缓存复用，单独检验跨域选组、无样本分组和少样本校准。

**τ-bench 跨域自动划分**　[交互比较](partition_tau.html) · [方法、实测与局限](PARTITION_TAU.md) · [通用 JSON 编译入口](partition_compile.py)。在零售与航空上比较独立槽和共享策略前缀，包含官方历史轨迹的离线重放。

**第三轮 · 单模型并行与记忆撤回**　[交互实验页](v3.html) · [实现、实测与复现步骤](V3.md) · [11 篇文献对照](../refine-logs/V3_RELATED.md)。新增 CLI 与北京仿真协议，保留原有 V2 入口。

**第二轮 · 独立上下文**　[配置六个 Agent](CONTEXT.md) · [浏览 737 对实际模型输入](context_compare.html) · [新旧架构及评测](../refine-logs/CONTEXT_RESULTS.md)。新实验沿用旧座舱的动作约束思路，结合真实模拟器、开发集技能路由与 Qwen 参数复核。下面保留第一轮前缀实验说明。

[交互示例](explain.html) · [数学方案](../refine-logs/FINAL_PROPOSAL.md) · [实验结果](../refine-logs/EXPERIMENT_RESULTS.md) · [验证计划](../refine-logs/EXPERIMENT_PLAN.md)

本目录与 CockpitAgent、outputs 和 refine-logs 同级。没有修改现有车控、对话集或工作流。研究包的独立压缩版随附已存在的 TRACE_Cockpit_Workflow_v1、配套 tokenizer.json 和输入数学文件。模型约 1.1 GB，需沿用本地已有权重。实际模型服务和模型二进制不随包分发。所有新推理都只访问本机由脚本创建的 127.0.0.1 随机端口，退出时释放。不会继续旧的 Qwen3 对话生成。

## 可复现步骤

Python 3.12、tokenizers 0.23.3。项目根目录下运行。本机可用环境如下，其他机器将 $py 换为对应的可执行路径。结果写入 results。重新运行同一实验会替换该子目录中的同名结果，建议先保留原包。

~~~powershell
$py = "$HOME/Desktop/car-bench-main/.venv/Scripts/python.exe"
& $py -X utf8 -B prefix_lab/data.py
& $py -X utf8 -B prefix_lab/retrieve.py
& $py -X utf8 -B prefix_lab/test_lab.py
& $py -X utf8 -B prefix_lab/replay.py
& $py -X utf8 -B prefix_lab/retention.py
& $py -X utf8 -B prefix_lab/radix.py
& $py -X utf8 -B prefix_lab/score.py
~~~

data.py 为了记录哈希需要本地权重放在 CockpitAgent/trace_pilot/models/Qwen3-1.7B-Q4_K_M.gguf。无权重时跳过第一条命令即可用包内抽样与分词数据进行后续 CPU 复算。每个脚本都用 data.sample 从同一随机种子确定样本。开发轨迹与测试 ID 不重叠。运行全文回放使用的是 Codex 版 JSON 真实选中变体。

## 原生诊断

以下为可选的本地推理命令，沿用项目已安装的 llama.cpp b11719。它们测量的是固定输入接口下的规划诊断。编号式方案在原测试中未通过准确率检查。每项诊断一个种子随机抽 500 条，组内按对话配对。用另一个已生成的种子可重做独立轮次，样本可能有重叠。

~~~powershell
$env:LLAMA_SERVER = "$HOME/Desktop/car-bench-main/external/minicpm-v4.7/b11719/llama-server.exe"
& $py -X utf8 -B prefix_lab/probe.py --seed 314159 router
& $py -X utf8 -B prefix_lab/paired.py --seed 314159 frequency joint rerank
& $py -X utf8 -B prefix_lab/first_call.py --seed 314159
& $py -X utf8 -B prefix_lab/score.py
~~~

本机顺序运行耗时约 22 分钟，取决于服务启动、设备负载与时钟。关闭 RAM prompt cache，单槽，温度 0，思考关闭，约束输出。单槽配对的每条输入归档在 results/314159/paired_frequency_joint_rerank/inputs.jsonl.gz，各行依次为 case ID、方法、用户轮下标和实际输入 token 数组。score.py 逐一核对 SHA-256。服务器诊断日志中的绝对路径只反映本机运行环境。

## 实现入口

- data.py 校验技能原文、解析工具绑定、采样和开发转移。retrieve.py 实现多域匹配。roles.json 是原始技能与工具名的静态关系，不是新的工具权限。
- ordering.py 实现对齐和下一次可重排的 Bellman 求解。retention.py 枚举本次写入的槽，并补回幸存价值。radix.py 用精确 token 前缀实现公开锚点压缩树的等价计量与边际淘汰。均不实际修改服务端 KV。
- replay.py 构建原始技能全文、工具契约和事件历史的受控重放，含小规模离线全知下界。超长请求仅做离线计量。score.py 的参考数据读取只属于评分或明确标注的压力诊断。
- native.py 管理本地服务。probe.py 是直接路由，paired.py 是固定检索结果的真实单槽对照，first_call.py 只测首个工具名。它们均不触发真实车辆操作。
- 后续完整闭环使用 [工作流](../outputs/TRACE_Cockpit_Workflow_v1/README.md)，将原生函数调用、实际 kwargs、工具回执、失败记录与到达目标状态一并纳入。模拟器的 reference_smoke 不能作为模型准确率。

双击 explain.html 可离线调整下一步概率、幸存槽和静态 token 预算。页面使用随本次结果固定保存的数字。
