# ESearch-R1: Learning Cost-Aware MLLM Agents for Interactive Embodied Search via Reinforcement Learning

paper_id: semanticscholar:72fe115d50a99dc753a08ddf9873e33b9b37bad6
tier: T2
source_used: html_arxiv
warning: none

## Intro

Fig. 1:
From passive search to proactive interactive disambiguation. In scenes with multiple candidate instances, traditional agents rely on exhaustive navigation and inspection, incurring high movement cost. ESearch-R1 behaves as a collaborative partner: it first narrows down the candidate set via asking the user and retrieving episodic memory, and then executes the shortest path to the uniquely identified goal, thereby reducing both navigation cost and the number of user interruptions.
The integration of Multimodal Large Language Models (MLLMs) into robotic systems has catalyzed a shift from rigid instruction following to general-purpose embodied agents capable of long-horizon planning
[
1
,
2
,
3
,
4
,
5
,
6
]
. While these agents demonstrate impressive semantic understanding, a critical misalignment remains between the MLLM’s digital training objective (next-token prediction) and the physical reality of robotic operation
[
7
,
8
,
9
,
10
,
11
,
12
]
.
In the digital world, generating a thought is cheap; in the physical world, execution is expensive. A major challenge arises when agents face ambiguity—such as under-specified instructions (e.g., ”Find the cup” in a room with multiple cups)
[
13
,
14
,
15
]
. Standard MLLM agents
[
16
,
17
,
18
]
, often relying on ReAct
[
19
]
or zero-shot prompting, tend to hallucinate a specific target or resort to ”brute-force” physical search
[
20
,
21
]
, sequentially inspecting every candidate. This passive exploration strategy incurs prohibitive costs in terms of time, energy, and wear-and-tear. Conversely, overly cautious agents might spam the user with trivial questions, degrading the human interaction experience.
We argue that resolving ambiguity is not merely a perception task but a cost-aware reasoning challenge. A truly intelligent embodied agent should possess ”System 2” thinking capabilities: explicitly weighing the high cost of physical movement against the low cost of internal memory retrieval or the moderate cost of asking a clarification question. The agent must learn a meta-policy that trades off information gain against these heterogeneous costs before taking a step.
To achieve this, we introduce ESearch-R1, a novel framework that aligns MLLM reasoning with physical constraints. We formulate the interactive search problem as a Partially Observable Markov Decision Process (POMDP) where dialogue, memory, and navigation are unified actions with distinct cost profiles.
The core contribution of ESearch-R1 is its learning paradigm. We propose HC-GRPO (Heterogeneous Cost-Aware Group Relative Policy Optimization). Instead of training a complex value network (Critic) as in standard PPO—which is often unstable for Large Language Models—HC-GRPO leverages group-based sampling. For each query, the agent generates a group of reasoning trajectories (Chain-of-Thought) and actions. The optimization step then reinforces trajectories that maximize a trajectory-level hybrid reward, specifically penalizing high-cost physical actions when cheaper information-seeking alternatives (like referencing episodic memory) were available.
This approach enables the emergence of sophisticated disambiguation strategies without explicit rule-coding. The agent learns to ”think before it moves”: checking its internal memory first, asking a targeted question if necessary, and navigating only when the target is uniquely identified. We validate ESearch-R1 on ESearch-Bench, a benchmark built on AI2-THOR representing unstructured semantic environments. Experiments show that our GRPO-tuned agent outperforms strong ReAct baselines (including larger models like Gemini-Pro) by reducing total task costs by
∼
\sim
50%, effectively bridging the gap between digital reasoning and physical efficiency.
Our main contributions are:
•
A Cost-Aware Embodied Decision Framework (ESearch-R1)
that unifies dialogue, episodic memory, and navigation, enabling agents to actively resolve ambiguity.
•
Heterogeneous Cost-Aware GRPO (HC-GRPO)
, a reinforcement learning algorithm tailored for MLLMs that eliminates the need for a critic network. It effectively optimizes reasoning chains (CoT) to minimize the joint cost of navigation and human interaction.
•
Emergent Efficient Behaviors.
We empirically demonstrate that cost-sensitive RL induces the agent to substitute expensive physical exploration with low-cost cognitive retrieval and strategic dialogue, achieving state-of-the-art efficiency in simulation.

## Method

This section details the proposed ESearch-R1 framework. We first present the cognitive architecture built upon a Multimodal Large Language Model (MLLM). Then, we formalize the problem as a Cost-Aware Partially Observable Markov Decision Process (POMDP). Finally, we introduce HC-GRPO, a group-relative reinforcement learning algorithm designed to align reasoning capabilities with physical cost constraints.
III-A
Cognitive Agent Architecture
The core of ESearch-R1 is a cognitive agent that integrates multimodal perception, semantic memory, and a unified reasoning interface. The agent operates in a closed perception-action loop to progressively reduce target uncertainty.
III-A
1
Unified Reasoning Core
We leverage a pre-trained Multimodal Large Language Model (MLLM) as the central policy
π
θ
\pi_{\theta}
. At each time step
t
t
, the MLLM processes a multimodal context
h
t
h_{t}
, outputs a
Chain-of-Thought (CoT)
reasoning trace, and executes an action
a
t
a_{t}
. This enables the agent to deliberate—weighing information value against acquisition cost—before acting.
III-A
2
Unified Action Space
We define a hybrid action space
𝒜
\mathcal{A}
that unifies communicative, cognitive, and physical capabilities:
•
Navigate(loc)
: A high-cost physical action moving the agent to a semantic location to acquire visual info.
•
Ask(query)
: A communicative action to query the user, incurring a social cost (cognitive load).
•
GetMemory(key)
: A cognitive action retrieving past experiences, incurring negligible cost.
•
Found(target)
: A terminal action to conclude the task.
III-B
Problem Formulation: Cost-Aware POMDP
We formulate the interactive search as a POMDP defined by
⟨
𝒮
,
𝒜
,
𝒪
,
ℛ
,
𝒞
,
γ
⟩
\langle\mathcal{S},\mathcal{A},\mathcal{O},\mathcal{R},\mathcal{C},\gamma\rangle
.
III-B
1
Heterogeneous Cost Function
A critical component is the cost function
C
⁡
(
a
t
,
h
t
)
C(a_{t},h_{t})
, explicitly modeling the disparate nature of resources. We define it as:
C
⁡
(
a
t
)
=
{
c
nav
⋅
d
⁡
(
p
t
,
p
t
+
1
)
if
​
a
t
=
Nav
c
ask
⋅
(
1
+
α
​
N
ask
)
if
​
a
t
=
Ask
c
mem
if
​
a
t
=
Mem
C(a_{t})=\begin{cases}c_{\text{nav}}\cdot d(p_{t},p_{t+1})&\text{if }a_{t}=\texttt{Nav}\\
c_{\text{ask}}\cdot(1+\alpha N_{\text{ask}})&\text{if }a_{t}=\texttt{Ask}\\
c_{\text{mem}}&\text{if }a_{t}=\texttt{Mem}\end{cases}
(1)
where
d
⁡
(
⋅
)
d(\cdot)
denotes physical distance,
N
ask
N_{\text{ask}}
is the cumulative number of questions, and
α
\alpha
is a fatigue penalty factor. We enforce
c
nav
>
c
ask
≫
c
mem
c_{\text{nav}}>c_{\text{ask}}\gg c_{\text{mem}}
, reflecting that internal recall is cheap while physical movement is expensive.
III-B
2
Objective
The agent aims to maximize the expected return
J
⁡
(
θ
)
=
𝔼
τ
∼
π
θ
​
[
R
⁡
(
τ
)
]
J(\theta)=\mathbb{E}_{\tau\sim\pi_{\theta}}[R(\tau)]
, where the trajectory reward is:
R
⁡
(
τ
)
=
R
task
−
λ
​
∑
t
=
0
T
C
⁡
(
a
t
)
R(\tau)=R_{\text{task}}-\lambda\sum_{t=0}^{T}C(a_{t})
(2)
Here,
R
task
R_{\text{task}}
is a sparse success reward, and
λ
\lambda
balances success against efficiency.
III-C
HC-GRPO: Heterogeneous Cost-Aware Optimization
Standard PPO is often unstable for reasoning-heavy MLLMs due to the difficulty of training a reliable value critic. We propose
HC-GRPO
(Heterogeneous Cost-Aware Group Relative Policy Optimization), which eliminates the critic by leveraging group-based advantage estimation.
III-C
1
Group Relative Advantage
For each instruction
q
q
, the policy generates a group of
G
G
outputs
{
o
1
,
…
,
o
G
}
\{o_{1},\dots,o_{G}\}
. We compute the advantage
A
i
A_{i}
of each output
o
i
o_{i}
relative to the group statistics:
A
i
=
r
i
−
μ
R
σ
R
+
ϵ
A_{i}=\frac{r_{i}-\mu_{R}}{\sigma_{R}+\epsilon}
(3)
where
r
i
r_{i}
is the reward of trajectory
i
i
, and
μ
R
,
σ
R
\mu_{R},\sigma_{R}
are the mean and standard deviation of rewards within the group. This encourages trajectories that achieve the task with lower costs than their peers.
III-C
2
Optimization Objective
The policy is optimized to maximize the surrogate objective subject to a KL-divergence constraint. To fit the double-column layout, we formulate the loss
ℒ
⁡
(
θ
)
\mathcal{L}(\theta)
as:
ℒ
(
θ
)
=
𝔼
q
∼
D
[
1
G
∑
i
=
1
G
(
min
⁡
(
ρ
i
​
A
i
,
clip
​
(
ρ
i
,
1
−
ϵ
,
1
+
ϵ
)
​
A
i
)
−
β
D
K
​
L
(
π
θ
|
|
π
ref
)
)
]
\begin{split}\mathcal{L}(\theta)=\mathbb{E}_{q\sim D}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\bigg(&\min\left(\rho_{i}A_{i},\text{clip}(\rho_{i},1-\epsilon,1+\epsilon)A_{i}\right)\\
&-\beta D_{KL}(\pi_{\theta}||\pi_{\text{ref}})\bigg)\Bigg]\end{split}
(4)
where
ρ
i
=
π
θ
​
(
o
i
|
q
)
π
old
​
(
o
i
|
q
)
\rho_{i}=\frac{\pi_{\theta}(o_{i}|q)}{\pi_{\text{old}}(o_{i}|q)}
is the importance sampling ratio, and
π
ref
\pi_{\text{ref}}
is the SFT warm-up policy.
III-C
3
Emergent Reasoning
By optimizing Eq.
4
with the cost-aware reward (Eq.
1
), the agent learns to associate ”thinking” (Cost
≈
0
\approx 0
) with higher relative rewards compared to ”acting blindly” (Cost
≫
0
\gg 0
). This induces emergent behaviors where the agent checks memory first, effectively functioning as a ”System 2” planner.
