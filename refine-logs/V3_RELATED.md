# 单模型多角色的研究位置

**问题**　同一种模型扮演多个角色、一个进程同时服务多个序列、不同请求复用同一段 KV，是三件可以分别验证的事情。角色论文可以支持前一项。要证明后两项，需要运行时计数和真实输入对照。

## 已发表工作

|工作与原文|方法与作者报告的结果|与本项目的交集及边界|
|---|---|---|
|Hong 等，[MetaGPT](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6507b115562bb0a305f1958ccc87355a-Abstract-Conference.html)，ICLR 2024|把标准作业流程编入不同角色，软件工程任务上改善协作一致性|分角色和固定职责已有先例，不能推出共享物理实例|
|Qian 等，[ChatDev](https://aclanthology.org/2024.acl-long.810/)，ACL 2024|设计、编程、测试角色按对话链合作，论文[实验设置](https://aclanthology.org/2024.acl-long.810.pdf#page=6)使用 ChatGPT-3.5|是同一模型型号驱动不同角色的参考。论文未由此证明单 GPU 合批|
|Kim 等，[LLMCompiler](https://proceedings.mlr.press/v235/kim24y.html)，ICML 2024|规划、任务派发和执行分离，函数调用延时加速最高 3.7 倍|有依赖等回执，无依赖才并行。工具层并行无法替代模型合批证据|
|Zheng 等，[SGLang](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)，NeurIPS 2024|支持并行控制流、RadixAttention 和结构化输出，综合吞吐最高提高至 6.4 倍|精确前缀树是直接系统基线。当前 llama.cpp 分槽实验不等价于共享基数树|
|Ye 等，[KVCOMM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1a074a28c3a6f2056562d00649ae6416-Abstract-Conference.html)，NeurIPS 2025|用在线锚点校正不同前缀下相同内容的 KV 偏移，报告多类工作负载复用率超过 70%|直接涉及多智能体 KV。这里让相同 token 前缀留在原槽，不近似拼接不同角色的缓存|
|Luo 等，[Agentix](https://www.usenix.org/conference/nsdi26/presentation/luo)，NSDI 2026|把调用放回所属程序的上下文调度，同延迟下程序吞吐提高 4–15 倍|端到端指标须含排队、路由和后续依赖|
|Rajib 等，[Learning What to Retain](https://aclanthology.org/2026.emnlp-main.1735/)，EMNLP 2026|学习写入和读取门控，用执行记忆选择角色和模型并自适应停止，五项任务平均准确率比最强基线高 2.44 个点|与 Router、Memory、停止判断最接近。研究重心是推理步骤选择，这里的对象是用户偏好撤销和模拟车状态|

## 直接竞争的预印本

以下只按 arXiv 版本处理。数字来自论文作者，各自的模型、硬件和工作负载不同。

|原文|已覆盖的思路|对本实验的约束|
|---|---|---|
|Norgren，[Stateful Inference for Low-Latency Multi-Agent Tool Calling](https://arxiv.org/abs/2605.26289)，2026|持久 KV、基数前缀和推测解码，六轮工作流报告每轮 2.1 倍加速|多轮只计算增量已有先例，必须分离缓存、解码与输入缩短|
|Zha 等，[CacheRouter](https://arxiv.org/abs/2608.22708)，2026|固定核心工具，长尾工具另交路由模型，30 问比较中输入约为全工具一半|固定核心和按需发现的组合也已有先例。需区别独立路由模型与同一份权重|
|Ni 等，[TOPAS](https://arxiv.org/abs/2608.25523)，2026|联合决定前缀驻留和请求调度，MetaGPT-SOP 平均作业时间下降 9.8%|不能将固定角色槽或关键路径调度本身当作首创|
|Malvankar 与 Castro，[Residency Is Not Enough](https://arxiv.org/abs/2612.11419)，2026|区分内容改写和驱逐，稳定历史以减少重复 prefill，100 个 SWE-bench 任务每次调用减少 40%|“稳定历史”本身已有直接对手。偏好撤销不能等待批量改写窗口|

## 建议研究问题

上述工作说明，路由、分工、记忆、并发和缓存各自都有先例。当前检索没有证明整个组合具有首创性。更容易证伪的假设是，**在用户可随时纠正或撤销信息、控制命令又可能产生副作用的环境中，按字段和消费者决定记忆何时进入提示，可以缩小前缀失效范围，同时避免用过期记忆发起写入。**

把偏好、上次成功动作、当前车况、当轮授权分开。修改风量偏好时，不让照明提示的任何 token 因这次改动而变化；需要记忆的请求只读取指定键。目录固定，先验证依赖，再按顺序提交动作。记忆只能提供参数证据。一个旧偏好或一条旧回执单独出现，都不能触发新的控制动作。

关键反例也要保留。角色很少再次被调用时，全域常驻会浪费预填充。请求很短时，多一次模型路由可能比所省的计算还贵。只测命中率会奖励冗长目录。更合适的指标有无效写入、撤回后错误使用、每次成功任务的重算量、端到端 P95 和内存相同时的吞吐。需要增加未见组合、否定、同域多用户、并发更正与工具失败测试，才能讨论泛化。

检索覆盖为 2026-12-21 选取的 7 篇会议论文和 4 篇预印本，11 个标识均已核对，未覆盖 0。资料来自会议论文集、USENIX、ACL Anthology 和 arXiv，以摘要与部分正文为主。本地无配置论文库。此表是与实现直接相关的样本，未作穷尽性查新。
