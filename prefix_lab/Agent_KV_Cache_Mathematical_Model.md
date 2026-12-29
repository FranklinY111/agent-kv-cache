# Agent KV Cache：动态技能与时空前缀缓存联合优化
## 数学建模、理论推导与 Codex 实现说明

整理日期：2026-12-19

文档用途：将本次讨论中有关数学建模的内容整理为独立研究设计文档，供 Codex 阅读、建立离线模拟器、推导算法以及后续进行 SGLang 系统实验。本文是候选研究方案，不是已有论文的完整复现，不代表已完成实验或已通过创新查重。

---

## 1. 研究背景与研究问题

当前已搭建智能座舱仿真平台。系统采用单 LLM 推理服务、多逻辑 SubAgent 协同执行的形式，应用层组织为 SubAgent → Skills → Tools；全局 Orchestrator 负责任务分解和 DAG 调度。研究场景为单用户、持续、多轮对话，存在同一任务跨轮持续、多个领域 Agent 并行、动态技能切换和工具调用。

参考思想：SGLang 的 RadixAttention、KVFlow 的工作流感知 KV Cache 管理、TRACE 的动态技能选择。本文不依赖它们的具体版本接口，相关文献及代码细节须另行核实。

核心矛盾：技能动态注入可能改变 Prompt 的早期 token，而精确前缀复用要求从起始位置开始 token 一致，即使后续历史和技能文本完全相同，也不能任意拼接原有 KV。上层的 Skill Selection、Prompt Layout 与底层缓存状态存在双向耦合。

提出统一问题：

**Spatio-Temporal Prefix Cache Optimization with Dynamic Skill Selection**

在保证任务语义、工具权限及执行质量的条件下，通过技能子集选择、约束排列和跨轮在线决策，最小化长期前缀重计算成本。座舱是问题发现和验证场景，目标是形成适用于动态交互式 Agent 的一般算法。

初期研究范围：固定 LLM、Agent 路由及原生缓存策略，先求解布局优化，再扩展到技能与布局联合优化。缓存淘汰及多 Agent 调度是后续扩展，不强制第一版实现。

## 2. 符号与基本模型

设系统具有 N 个 Agent：

$$
\mathcal A=\{A_1,\ldots,A_N\}.
$$

Agent i 的技能集合与工具集合分别为：

$$
\mathcal S_i=\{s_{i1},\ldots,s_{iM_i}\},\qquad
\mathcal T_i=\{T_{i1},\ldots,T_{iK_i}\}.
$$

将上下文统一表示为 Block：

| 符号 | 内容 | 典型更新方式 |
|---|---|---|
| G | 全局系统规则、安全约束 | 系统版本变化 |
| A_i | Agent 角色 | Agent 版本变化 |
| T_i | 工具 Schema | 工具版本变化 |
| S_{i,t} | 激活技能 | 请求、任务阶段变化 |
| E_{i,t} | Episode 上下文 | 持续任务生命周期 |
| H_{i,t} | 历史事件 | 增量追加或主动重构 |
| D_{i,t} | 当前任务、实时状态 | 每轮或每步变化 |

每个 Block 为 token 序列：

$$
B_j(t)=(b_{j,1}^t,\ldots,b_{j,l_j(t)}^t).
$$

技能选择变量：

$$
\mathbf z_t\in\{0,1\}^{m},\quad z_{j,t}=1\iff s_j\text{ 被选择}.
$$

选定技能后得到上下文集合 \(\mathcal B_t(\mathbf z_t)\)。布局变量 \(\pi_t\) 是该集合的一种合法排列。

$$
P_t(\mathbf z_t,\pi_t)=\operatorname{Compile}(X_t,\mathbf z_t,\pi_t)
\equiv\bigoplus_{k=1}^{n_t} B_{\pi_k}(t).
$$

注意：拼接是抽象表示。实际必须通过相同模型的 Chat Template、Tokenizer、角色和分隔符生成完整 token 序列；单独 token 化各段再拼接未必等于整段 token 化。工具 Schema 可能由模板固定位置，实际合法排列集合并非任意全排列。

### 2.1 精确前缀与缓存状态

对于 token 序列 P、R：

$$
\operatorname{LCP}(P,R)=\max\{k: P_{1:k}=R_{1:k}\}.
$$

设 \(\mathcal C_t\) 是请求到达时有效驻留 KV Cache 的逻辑前缀树，\(\mathcal R(\mathcal C_t)\) 是其可匹配路径：

$$
m_t=\max_{R\in\mathcal R(\mathcal C_t)}\operatorname{LCP}(P_t,R),\qquad
u_t=|P_t|-m_t.
$$

空树命中为 0。实际引擎命中受缓存分页、模型配置、位置编码、缓存命名空间、在途请求、插入时机和可用性限制。公式是理想 token 粒度的精确前缀模型。

普通精确复用不能把相同文本任意拼接：Transformer 深层 KV 取决于前序上下文。

例如 P1=[A,B,C,D,E]，P2=[A,B,F,D,E]，其公共前缀为 [A,B]，D、E 即使相同也不能直接复用全部层的旧 KV。

### 2.2 非可加成本

$$
C(\mathbf z,\pi,\mathcal C)=|P(\mathbf z,\pi)|-
\max_{R\in\mathcal R(\mathcal C)}\operatorname{LCP}(P(\mathbf z,\pi),R).
$$

技能的成本不是它自身的长度，而是取决于整个上下文顺序和已有缓存。一个早期 Skill 的改变可能使后面上千 token 的历史无法命中。

---

## 3. Model I：独立随机变化下的前缀排列优化

固定 Block 集合，忽略淘汰，比较采用同一排列的相邻两个请求。假设模块长度固定、变化相互独立，只统计完整 Block 命中，排列不受限制，且旧前缀驻留。

第 i 个 Block 长度为 \(l_i\)，完整不变概率为 \(p_i\)。定义独立伯努利变量：

$$
X_i=\mathbf 1\{B_i^{t+1}=B_i^t\},\quad X_i\sim\operatorname{Bernoulli}(p_i).
$$

完整 Block 命中长度：

$$
L(\pi,\mathbf X)=\sum_{k=1}^{n}l_{\pi_k}\prod_{j=1}^{k}X_{\pi_j}.
$$

期望优化目标：

$$
\max_{\pi\in\mathfrak S_n} F(\pi)
=\sum_{k=1}^{n}l_{\pi_k}\prod_{j=1}^{k}p_{\pi_j}.
$$

### 定理 1（简化模型最优排序）

按以下指数降序排列可获得全局最优：

$$
R_i=\frac{l_ip_i}{1-p_i}.
$$

证明：考虑相邻 i、j。忽略共同前缀的非负乘子和不受两者顺序影响的后续项：

$$
F_{ij}=l_ip_i+l_jp_ip_j,\qquad F_{ji}=l_jp_j+l_ip_ip_j.
$$

$$
F_{ij}-F_{ji}=l_ip_i(1-p_j)-l_jp_j(1-p_i).
$$

当 \(0<p_i,p_j<1\) 时，\(F_{ij}\ge F_{ji}\) 等价于 \(R_i\ge R_j\)。不断交换逆序相邻项可使目标单调不减，最终得到降序最优解。正长度且 p=1 的块优先，p=0 的块放后；零收益的特殊块可按合法性处理。

时间复杂度 O(n log n)，而全排列枚举为 O(n!)。

### 数值例子（假设数据）

| Block | l | p | R |
|---|---:|---:|---:|
| Agent Role | 300 | 0.99 | 29700 |
| Episode Context | 2000 | 0.90 | 18000 |
| Tool Schema | 500 | 0.95 | 9500 |
| Skill | 1200 | 0.70 | 2800 |

按 p 降序：A → T → E → S。
按 R 降序：A → E → T → S。

结论：长度与稳定性均影响布局；不应仅按变化频率排序。这里四个块可以交换只是理论假设，不表示实际 Chat Template 允许如此排列。

## 4. Model II：部分匹配与增量历史的广义排序

History 通常只追加：

$$
H_{t+1}=H_t\oplus\Delta H_{t+1}.
$$

完整保持不变的概率可能为 0，但已有历史仍然可以复用。引入：

$$
Y_i=\operatorname{LCP}(B_i^t,B_i^{t+1}),\quad
E_i=\{B_i^t=B_i^{t+1}\},
$$

$$
a_i=\mathbb E[Y_i],\quad p_i=P(E_i).
$$

a_i 表示当前模块自身期望匹配 token 数，p_i 表示允许继续匹配下一个块的概率。

假设 Block 的编码具有明确且可辨别的边界，在某模块不完全相同时公共前缀在该模块终止，不发生跨边界偶然匹配；各块对 (Y_i,E_i) 独立。则：

$$
L(\pi)=\sum_{k=1}^{n}Y_{\pi_k}\prod_{j<k}\mathbf1(E_{\pi_j}),
$$

$$
\boxed{F(\pi)=\sum_{k=1}^{n}a_{\pi_k}\prod_{j<k}p_{\pi_j}.}
$$

### 定理 2（广义最优排序）

$$
\boxed{R_i=\frac{a_i}{1-p_i}.}
$$

证明：

$$
F_{ij}=a_i+p_i a_j,\qquad F_{ji}=a_j+p_j a_i,
$$

$$
F_{ij}-F_{ji}=a_i(1-p_j)-a_j(1-p_i).
$$

再次应用相邻交换法，得到按 R 降序排列的全局最优性，时间复杂度 O(n log n)。若 p=1 且 a>0，置于前部；p=1 且 a=0 的块不影响目标，按其他约束处理。

Model I 是 Model II 在 a_i=l_i p_i 时的特殊情况。

重要说明：若真实 Tokenizer 产生跨块边界 token 或跨块偶然公共前缀，上式未必等于完整 Prompt 的实际 LCP。实现时应同时使用完整 token 序列验证，必要时采用稳定分隔符和真实模板，不可把抽象公式当成所有实际场景下的精确等式。

### 4.1 Skill-first vs. History-first 的临界条件

记固定共同前缀长度为 B，Skill 长度为 s，旧历史长度为 h。假设下次历史严格增长且其旧部分完全一致，Skill 以概率 q 不变、切换时没有公共前缀；两种布局分别从此前请求起就采用且缓存驻留。

Skill-first：

$$
P_S=G\oplus A\oplus T\oplus S_t\oplus H_t\oplus D_t,
$$

$$
\mathbb E[L_S]=B+q(s+h).
$$

History-first：

$$
P_H=G\oplus A\oplus T\oplus H_t\oplus S_t\oplus D_t,
$$

$$
\mathbb E[L_H]=B+h.
$$

因此 Skill-first 更优当且仅当：

$$
\boxed{q>q^*=\frac{h}{h+s}.}
$$

例：B=2000，h=3000，s=600，则临界概率 q*=83.33%。技能切换时 Skill-first 命中约 2000 tokens，History-first 命中约 5000 tokens。若第二轮总长 6200，未命中分别为 4200 和 1200（假设值，不是实测速度）。

若切换的 Skill 仍有内部公共前缀，以 \(a_S=\mathbb E[\operatorname{LCP}(S_t,S_{t+1})]\) 与 q 代入广义排序条件 \(a_S/(1-q)>h\)。

注意：该比较针对固定布局的期望，不包括从旧布局切换到新布局的失配成本，也不包括更早缓存分支的额外命中。

---

## 5. Model III：相关随机变化与偏序约束

真实场景中 Agent、Skill、Episode、工具状态等高度相关。去掉独立性假设后：

$$
F(\pi)=\sum_{k=1}^{n}\mathbb E\left[
Y_{\pi_k}\prod_{j<k}\mathbf1(E_{\pi_j})
\right].
$$

等价地：

$$
F(\pi)=\sum_{k=1}^n
P\left(\bigcap_{j<k}E_{\pi_j}\right)
\mathbb E\left[Y_{\pi_k}\mid\bigcap_{j<k}E_{\pi_j}\right].
$$

零概率事件对应项取零。

一般不能使用固定的全局排序指数，因为下一个模块的边际贡献依赖已放置的模块。

### 5.1 集合动态规划

令 U 为已放入前缀的 Block 集合，定义：

$$
w(U,i)=\mathbb E\left[Y_i\prod_{j\in U}\mathbf1(E_j)\right],\quad i\notin U.
$$

Bellman 方程：

$$
V(U)=\max_{i\notin U}\{w(U,i)+V(U\cup\{i\})\},
$$

$$
V(\{1,\ldots,n\})=0.
$$

求 V(∅)，并记录 argmax 以恢复排列。

若每个 Block 存在偏序依赖 Pred(i)，只考虑：

$$
i\notin U,\quad \operatorname{Pred}(i)\subseteq U.
$$

在联合变化分布与排列无关、固定布局比较相邻请求、块编码边界假设成立且缓存驻留的条件下，上述 DP 可得到目标函数的精确最优排列。预计算转移收益后，DP 时间 O(n 2^n)，值函数及回溯空间 O(2^n)；如显式保存全部转移收益，额外空间可达 O(n 2^n)。估计与预计算 w 的成本需另计。

### 5.2 从轨迹估计联合收益

对 M 个真实请求转移样本 r，记录每个块的 LCP \(Y_i^{(r)}\) 和完全一致标记 \(e_i^{(r)}\)。经验估计：

$$
\widehat w(U,i)=\frac1M\sum_{r=1}^{M}Y_i^{(r)}\prod_{j\in U}e_j^{(r)}.
$$

训练轨迹估计参数；测试轨迹评估布局，禁止通过测试集未来请求的信息选择在线动作。

大型 n 时，DP 指数复杂度，可考虑 beam search、贪心或局部交换；暂不宣称这些方法具有近似保证。

## 6. Model IV：动态技能与布局联合组合优化

### 6.1 技能选择作为集合覆盖

任务需要 K 类能力 U={u_1,...,u_K}。定义二元覆盖矩阵 \(M\in\{0,1\}^{K\times m}\) 与当前需求向量 \(\mathbf d_t\in\{0,1\}^K\)。

$$
M_{kj}=1\iff s_j\text{ 覆盖能力 }u_k.
$$

必要的覆盖约束：

$$
M\mathbf z_t\ge\mathbf d_t.
$$

其他约束：

- 技能 i 依赖技能 j：z_i ≤ z_j。
- 技能 i 与 j 冲突：z_i+z_j ≤ 1。
- 选择技能必须满足工具权限、前置条件、安全规则等。
- 不允许为了缓存命中而忽略用户约束。

传统带权集合覆盖目标为 \(\min \sum_j c_jz_j\)，但我们的成本依赖实际前缀，因此无法为每个 Skill 固定一个独立加载成本。

### 6.2 联合优化目标

$$
\boxed{
\begin{aligned}
\min_{\mathbf z,\pi}\quad &C(\mathbf z,\pi,\mathcal C_t)\\
\text{s.t.}\quad & M\mathbf z\ge\mathbf d_t,\\
&\mathbf z\in\{0,1\}^m,\\
&\pi\in\Pi(\mathbf z),\\
&Q(\mathbf z,\pi\mid X_t)\ge q_{\min},\\
&|P(\mathbf z,\pi)|\le L_{\max}.
\end{aligned}}
$$

其中 \(\Pi(\mathbf z)\) 为满足模板、消息角色、指令优先级和语义偏序的合法布局集合。Q 表示任务质量，包括模型对布局变化的敏感性。

复杂性：当缓存为空、质量约束恒成立、布局不影响长度时，该问题退化为带权集合覆盖。一般形式至少 NP-hard（在上述特殊情形可嵌入原问题的前提下）。

覆盖矩阵是结构化必要条件，不能当作 LLM 真实成功率的证明。

### 6.3 求解：Top-K × Top-M 联合搜索

1. Skill Selector 生成 K 个满足任务意图的候选技能集合；
2. Temporal Optimizer 给出 M 个合法候选布局；
3. 通过实际 Chat Template 编译每个组合的 token_ids；
4. 查询缓存树最长匹配长度 m；
5. 估计未命中成本、质量以及未来缓存收益；
6. 淘汰违反约束的方案，选择预计总成本最低的方案；
7. 无可行方案则回退原始语义正确策略。

第一版不要训练 RL。关键前置验证是确实存在多个质量接近、职责和权限均满足的技能组合。若没有此选择空间，应以固定技能的布局优化为主，而非强行降低技能质量。

对于技能库可以提取真正语义等价的公共知识，例如：

$$
S_{route}=C_{nav}\oplus R,\quad
S_{POI}=C_{nav}\oplus P,\quad
S_{update}=C_{nav}\oplus U.
$$

将公共核心与专项规则拆分，减少重复并创造稳定前缀；必须验证重构后执行语义等价，不可只凭文本相似度合并安全规则。

## 7. Model V：多轮对话的随机动态优化

### 7.1 状态、动作、转移

令 t 为推理请求决策时刻（用户每轮可包含多个请求；多 Agent 并发见第 9 节）。状态：

$$
X_t=(D_t,H_t,E_t,G_t,\mathcal C_t,\pi_{t-1}).
$$

其中 D 为任务需求与环境实时状态，H 为交互历史，E 为活跃 Episode，G_t 为当前任务 DAG（注意与全局规则 G 区分），\(\mathcal C_t\) 为实际缓存，必要时包含 GPU 队列、活跃请求、缓存锁和外部随机过程的充分状态。

动作：

$$
a_t=(\mathbf z_t,\pi_t,K_t,\sigma_t),
$$

其中 K_t 为缓存保留决策，\(\sigma_t\) 为调度决策。初版固定 K_t、\(\sigma_t\)，只优化技能和布局。

$$
X_{t+1}=f(X_t,a_t,\xi_{t+1}).
$$

\(\xi_{t+1}\) 包含下一条用户指令、环境变化、工具返回及模型输出等随机因素。

缓存状态转移为概念模型：

$$
\mathcal C_{t+1}=\operatorname{Evict}
(\operatorname{Insert}(\mathcal C_t,R_t),K_t,B),
$$

R_t 表示本次实际产生且可缓存的 Prompt / generation 路径，B 为内存预算。缓存不能保留缺少祖先的普通精确前缀树节点；正在被请求使用的物理 KV 不得非法淘汰。实际引擎还需建模并发插入及分配行为。

### 7.2 即时成本

最小可行版本：

$$
c_t=u_t.
$$

更完整的全因果注意力计算量代理：

$$
c_t^{prefill}=\alpha u_t+
\beta\left(u_tm_t+\frac{u_t(u_t+1)}2\right).
$$

第一项近似新增 token 的线性投影、MLP 等计算，第二项近似新增 token 参加的注意力位置对数。alpha、beta 由计算复杂度分析或 GPU trace 拟合，不是实测延迟的直接等式。

后续引入：

$$
c_t=\hat C_{prefill}(m_t,u_t,b_t)+\hat C_{decode}+C_{select}+C_{compile}+C_{cache}+C_{schedule}.
$$

b_t 表示 batch 和推理引擎资源状态。所有项需采用一致单位或明确归一化。端到端时间包含工具执行与用户等待；GPU 上请求并行时，简单求和并不等于端到端延迟。

### 7.3 完整约束在线优化目标

策略 \(\mu\) 根据已观察到的状态决定动作（不可访问未来真实请求）。

$$
\boxed{
\begin{aligned}
\min_{\mu}\quad &\mathbb E_\mu\left[\sum_{t=1}^{T}\gamma^{t-1}c_t\right]\\
\text{s.t.}\quad &X_{t+1}=f(X_t,a_t,\xi_{t+1}),\\
&M\mathbf z_t\ge\mathbf d_t,\\
&a_t\in\mathcal A_{valid}(X_t),\\
&\operatorname{Memory}(\mathcal C_t)\le B,\\
&|P_t|\le L_{max},\\
&Q(\mu)\ge Q_{baseline}-\epsilon.
\end{aligned}}
$$

其中 gamma 为折扣系数、epsilon 为允许的质量下降幅度。安全、权限与依赖应作为硬约束；整体成功率等为统计质量约束。若状态包含全部必要的转移信息，该问题可视为具有组合动作空间的约束 MDP；否则更一般是部分可观测或历史依赖的随机控制问题。

如果论文目标为交互响应速度，则可以将 c_t 改为每个用户轮次的端到端 makespan。多 Agent 共享 GPU 时应明确调度、资源竞争、批处理以及工具等待的影响。

## 8. Model VI：带布局切换成本的时序优化

布局不能在每轮任意重排，否则新布局可能破坏旧前缀。

设离散候选布局集合 \(\Pi=\{\pi^1,\ldots,\pi^K\}\)。简化模型：

$$
\min_{\pi_1,\ldots,\pi_T}
\sum_{t=1}^T[g_t(\pi_t)+d_t(\pi_{t-1},\pi_t)].
$$

g_t 为基础运行成本，d_t 为布局切换导致的额外重计算。若即时成本已通过真实缓存匹配计入切换失配，不能额外重复计算同一成本。

### 8.1 已知未来时的离线 DP（简化 Oracle）

在 g 与 d 已知且切换成本仅依赖前后布局的假设下：

$$
V_t(j)=g_t(j)+\min_{i=1,\ldots,K}
\{V_{t-1}(i)+d_t(i,j)\}.
$$

按初始布局初始化，最终取 \(\min_j V_T(j)\)。复杂度 O(TK^2)，回溯得到布局轨迹。对于能够保留多个历史分支的有限缓存树，这不是完整系统的离线最优解；完整 Oracle 需把缓存树作为状态，或使用小规模枚举。

### 8.2 在线决策：滚动预测（MPC）与滞回

$$
\min_{a_t,\ldots,a_{t+H}}
\mathbb E\left[\sum_{k=0}^{H}\gamma^k c_{t+k}\mid X_t\right].
$$

执行第一个动作，观察新状态后重新预测。

在更简单的启发式中，如果切换一次的预计额外成本是 C_switch，每次未来调用的预计节省为 DeltaC：

$$
N_{break-even}=\left\lceil\frac{C_{switch}}{\Delta C}\right\rceil,\qquad \Delta C>0.
$$

例如切换成本 3000 tokens，每次预计节省 800 tokens，至少四次后续调用才能覆盖冷启动成本。建议只有预测累计收益超过切换成本和不确定性裕量时重构布局。对于严格大于、折扣、预测的随机任务时长等情况，应按真实累计成本改写判据。

### 8.3 双时间尺度

- Fast optimizer：每次 Agent 调用，根据任务语义生成技能候选、查询缓存、执行即时重排序。
- Slow optimizer：Episode 切换或任务演化显著时更新布局，尽可能在生命周期内稳定。
- 预测变量包括技能持续概率、技能转移、Agent 激活、历史增长和预计 Episode 长度。先使用统计估计，暂不训练 GRPO。

今后的理论扩展可研究 online regret 或 competitive ratio。对于任意未来请求和动态全知 Oracle，不应未经证明宣称存在次线性遗憾界。

$$
\operatorname{Regret}(T)=\mathbb E\left[\sum_t c_t^\mu-\sum_t c_t^{Oracle}\right].
$$

## 9. Model VII：多 Agent 的时空前缀树优化

记用户第 t 轮激活的 Agent i 的第 r 次 LLM 调用为 \(P_{i,t,r}\)。在最简单版本，每 Agent 每轮最多一次调用，记作 \(P_{i,t}\)。

- Temporal reuse：同一 Agent 在不同轮次或不同调用中的复用。
- Spatial reuse：不同 Agent 在同一轮或同一 DAG 中的共享。

所有序列的集合记为 \(\mathcal P\)。定义未压缩 token Trie（压缩 Radix Tree 应用边的 token 数，而不是单纯节点数）：

$$
M(\mathcal P)=|\operatorname{Trie}(\mathcal P)|-1.
$$

冷启动、无限缓存、前缀精确匹配、没有生成路径的额外覆盖、所有共享部分在使用前已经插入且可用、忽略分页的理想条件下，处理固定输入集合需要计算的不同 token 前缀位置数量等于 M。

因此理想冗余消除率：

$$
R(\mathcal P)=1-
\frac{|\operatorname{Trie}(\mathcal P)|-1}{\sum_{P\in\mathcal P}|P|}.
$$

结构优化目标：

$$
\min_{\{\mathbf z_{i,t,r},\pi_{i,t,r}\}}
|\operatorname{Trie}(\{P_{i,t,r}\})|.
$$

同时满足每个请求的质量和语义约束。

Agent-first 可能增加同 Agent 跨轮固定角色复用；Conversation/Episode-first 可能增加同轮跨 Agent 共享，但会破坏不同任务之间角色缓存。需要联合优化全局布局，不让每个 Agent 完全独立最大化局部命中。

此目标为理想离线结构性指标，不等价于有限显存真实在线开销；并发冷请求也未必共享在途计算。

### 9.1 后续扩展：关键路径感知缓存价值

在固定 DAG 且资源独立理想模型下，任务完成时间由关键路径决定。保留某缓存节点可能节省局部推理时间，但不一定缩短任务总体时间。

可定义：

$$
V(v\mid K,X_t)=
\frac{\mathbb E[L(K\setminus\{v\})-L(K)\mid X_t]}{M_v}.
$$

或者累计未来多轮的折扣收益。共享 GPU 条件下关键路径随调度和 batching 动态变化；淘汰应遵守树依赖及引用计数。该扩展不是初版必要模块，也尚未验证其新颖性。

---

## 10. 建议软件架构

```text
Agent Harness
  Orchestrator / Task DAG
  SubAgents: Navigation, Energy, Comfort, ...
  Skill Registry / Tool Registry
  Episode Manager / Blackboard / Append-only Event Log
                     |
                     v
Skill-Prefix Joint Optimizer
  Fast: feasible Top-K Skill Selection
  Slow: Temporal Layout Optimizer
  Prefix Compiler -> Chat Template -> Tokenizer
  Cache Inspector -> longest common prefix estimation
  Cost Estimator / Quality Validator
                     |
                     v
Single LLM Runtime (SGLang)
  Radix Cache / KV Pool / Scheduler
                     |
                     +---- cache and latency feedback
```

Blackboard 是显式权威当前状态，不是 KV Cache。环境状态必须使用最新可信值；历史作为事件记录，而非永远正确的当前意图。过期约束必须能撤销、修改或清理，即使牺牲缓存。

### 10.1 数据结构

```python
@dataclass
class ContextBlock:
    block_id: str
    content: str
    version: int
    scope: str
    lifetime: str
    role: str
    dependencies: list[str]
    mandatory: bool
    reorderable: bool
```

技能记录应包含 skill_id, version, agent, dependencies, required_tools, activation_conditions, conflicts, context_blocks 等。缓存可用性不能只由 skill_id 判断，必须匹配完整前缀。

### 10.2 核心伪代码

```python
def optimize_request(state, agent, cache):
    episode = episode_manager.get(state, agent)
    skill_sets = selector.top_k_valid(state, agent, k=3)
    layouts = temporal_optimizer.candidates(episode)
    best = None
    for skills in skill_sets:
        for layout in layouts:
            if not validator.is_valid(state, agent, skills, layout):
                continue
            token_ids = compiler.compile(state, agent, skills, layout)
            matched = cache.match(token_ids)
            uncached = len(token_ids) - matched
            if not validator.meets_quality_floor(state, skills, layout):
                continue
            cost = current_cost(matched, uncached)
            cost += future_cost(state, skills, layout, cache)
            if best is None or cost < best.cost:
                best = Plan(skills, layout, token_ids, cost)
    return best if best is not None else baseline_plan(state, agent)
```

此为概念 API，不能假设 SGLang 存在相同的公开接口。应用层镜像查询只能估计实际驻留缓存，应记录与引擎实测差异。

## 11. Codex 实现任务（建议按阶段实施）

先检查现有 repo、AGENTS.md、Agent 路由和模板，再以最小侵入方式添加模块；不要假设已有平台的路径或接口，不要未经确认修改车控执行逻辑。

建议目录（按实际项目调整）：

```text
prefix_optimizer/
  context_block.py
  compiler.py
  layout_optimizer.py
  joint_optimizer.py
  transition_predictor.py
  cost_estimator.py
runtime/
  cache_inspector.py
evaluation/
  trace_collector.py
  radix_simulator.py
  replay.py
  benchmarks.py
tests/
  test_lcp.py
  test_sorting_theorem.py
  test_correlated_dp.py
  test_cache_simulator.py
  test_candidate_validation.py
```

### Milestone 0：采集并分析问题

- 采集约 100 条多轮交互轨迹，每条 5–20 轮；这是起步规模建议，实际规模按置信区间调整。
- 每个 LLM 请求记录 session_id、episode_id、turn_id、request_id、agent_id、skill_ids、技能版本、布局、完整实际 token_ids、各 Block 边界、DAG 依赖、请求及缓存插入时间、缓存命中 token 数、Prefill/Decode/工具时延、执行质量与终止原因。
- 不记录不必要的用户隐私；真实车况及敏感数据脱敏。
- 计算 LCP、相似历史的前缀碎片化损失、技能转移矩阵、历史增长率、各 Block 的 a_i/p_i/联合变化统计。
- 验证是否确有动态技能导致的大规模前缀损失、是否存在足够的跨 Agent 共享、缓存压力是否真实存在。

### Milestone 1：离线理论与模拟器

- 实现 token 级 LCP、token Trie 或带边长度的 Radix Tree；命中查询、插入、容量统计、基准 LRU。
- 无限缓存时验证 distinct-prefix count 与累计未命中 token 数的一致性（按串行请求且没有额外 generation 覆盖的限定条件）。
- 实现 Model I / II 指数排序，以及小规模全排列枚举进行 correctness test；独立概率生成仿真样本。
- 实现 Model III 相关分布的 bitmask DP、合法偏序约束和回溯，与小 n 全排列验证结果一致。
- 比较固定 Skill-first、History-first、Agent-first、Episode/Conversation-first、按稳定性排序、按理论指数排序、相关 DP。
- 实现布局切换成本离线 DP，以及线上滞回/MPC 简化算法；区分简化 Oracle 和真实缓存树模拟。
- 验证极端情况（p=0/1、历史严格增长、Skill 不变/切换、部分前缀、有缓存旧分支、有限容量、重构历史、空缓存）。

### Milestone 2：技能与排列联合优化

- 固定真实任务、工具权限和 LLM，定义可行技能候选、依赖、冲突和结构化能力覆盖。
- 通过真实 token 序列进行 K×M 候选搜索，而非让底层直接按 Skill ID 拼 KV。
- 小规模穷举或整数约束模型求最优作为对照。评估贪心、beam search 等近似方法的成本与搜索开销。
- 无可行候选时回退基线；任何安全与语义约束不能被缓存收益覆盖。
- 评估质量—成本曲线，若可替代技能不足，则收缩到固定 Skill 的布局优化。

### Milestone 3：推理引擎与闭环评测

- 先使用原生 SGLang，通过标准客户端发送真实 Prompt；核实部署版本的缓存统计接口、工具模板和缓存行为。
- 再决定是否需要 Runtime cache inspector、cache scheduler 或自定义淘汰策略；先不修改 CUDA kernel。
- 使用日志回放区分缓存效率与 Agent 行为变化；使用仿真闭环验证任务成功率和安全。
- 有限显存与并发的测试要覆盖实际合理预算，不能只制造极端缓存压力。

## 12. 实验与评价

核心对照：

| 对照组 | 目的 |
|---|---|
| No prefix reuse | 测全部重复 Prefill |
| 原生前缀缓存 + LRU | 主要系统对照 |
| 固定 Skill-first / History-first | 比较布局本身 |
| 静态启发式排序 | 排除简单经验规则收益 |
| Temporal Layout Only | 只改变布局，固定技能 |
| Cache-aware Skill Only | 只改变技能，固定布局 |
| Joint Optimizer | 联合优化 |
| Offline Oracle | 小规模上界或下界，明确假设 |
| KVFlow、会话感知缓存等 | 后续实现及版本核实后比较 |

指标：

$$
\text{HitRate}=\frac{\sum_t m_t}{\sum_t|P_t|},\qquad
\text{UncachedTokens}=\sum_t u_t.
$$

另外报告 Prefill 实际时间、TTFT、端到端延迟 P50/P95、GPU 显存、淘汰与重计算、搜索决策成本、任务成功率、失败类型、安全及工具权限遵守率。任务质量最好采用配对实验与置信区间。

至少进行两种评测：
1. Trace replay：固定工作负载/输出或明确记录有反事实限制的布局重排，隔离计算效率。
2. Closed-loop execution：真实环境交互，检测布局与技能改变是否影响模型行为及任务质量。

训练/验证/测试按会话或 Episode 划分；实验时各组固定模型版本、工具定义、任务分布、允许的上下文信息及显存预算。对于上下文压缩导致的 token 数变化，单独报告其贡献，不能完全归因于缓存复用。

## 13. 结论、研究范围与待确认事项

最重要的基础研究问题：

> 在随机变化的 token 序列集合中，如何通过受语义约束的子集选择与序列排列，最小化具有状态依赖性的长期前缀重计算成本？

理论路径依次是独立随机排列 → 部分匹配 → 相关排列与偏序 → 技能集合覆盖与排列联合 → 有切换成本的在线决策 → 时空前缀树联合优化。

建议论文主线集中于时序布局和 Skill-Prefix 联合优化，座舱多 Agent Harness 作为实验基础，后续再将跨 Agent 并发与有限缓存调度扩展进来。

已在本文给出：简化条件下两个排序定理的相邻交换证明、相关模型集合 DP、技能组合约束与联合目标、在线统一模型和简化布局切换 DP。

尚未确认：独立性或真实任务相关分布、块边界模型在实际 Tokenizer 中是否成立、质量阈值、功能等价技能的选择空间、有效显存压力、模型配置、SGLang 的运行版本及 API、实测速度提升、一般在线模型的理论性能保证以及与 2025–2026 相关研究的完整创新查重。不得将这些待验证事项写成已完成结果。

Codex 下一步：先阅读实际仓库与 AGENTS.md，输出现有平台与本建模的接口映射，按 Milestone 0–1 建立独立、可测试的离线分析与模拟器；在可复现的证据支持后才引入闭环技能修改及底层推理引擎改造。
