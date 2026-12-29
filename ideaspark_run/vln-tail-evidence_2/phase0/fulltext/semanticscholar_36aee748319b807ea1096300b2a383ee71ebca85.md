# LookStep: Efficient Vision-Language Navigation with Linguistic Foresight and Event Driven Memory

paper_id: semanticscholar:36aee748319b807ea1096300b2a383ee71ebca85
tier: T2
source_used: html_arxiv
warning: none

## Intro

Vision-Language Navigation (VLN) is a fundamental task in embodied intelligence, requiring an agent to perform navigation in real or simulated environments according to natural-language instructions and visual observations. In recent years, with the rapid development of Multimodal Large Language Models (MLLMs)
(
Lan et al., 2025b
;
Lan et al., 2025a
;
Qi et al., 2026
)
, an increasing number of studies have begun to use MLLMs as end-to-end navigation models, leveraging their visual perception, semantic understanding, and language reasoning abilities to directly predict navigation actions from instructions and visual inputs
(
Zhang et al., 2024a
;
Liang et al., 2026
;
Yuan et al., 2026
;
Shan et al., 2025
)
.
Existing MLLM-based VLN methods usually introduce additional state modeling mechanisms beyond action prediction. One line of work converts visual scenes into textual descriptions and continuously maintains semantic cognitive maps
(
Zhang et al., 2025a
;
Zeng et al., 2024
;
Chen et al., 2024
;
Liu et al., 2025a
)
or navigation memory in language form. Another line of work directly preserves historical visual frames and feeds them together with the current observation into the model for decision-making
(
Cheng et al., 2024a
;
Yang et al., 2025b
;
Xiang et al., 2025
;
Wei et al., 2025
)
. In addition, some methods introduce external visual-spatial tools or geometric modeling modules to compensate for the limited 3D spatial understanding of general-purpose visual encoders
(
Zeng et al., 2025b
)
.
Figure 1:
Memory efficiency comparison of different methods in R2R. LookStep performs the best memory efficiency and does not require extra data for training.
Although these methods improve navigation state awareness, they still suffer from clear limitations. Textual scene descriptions can hardly preserve spatial relations, directional information, and fine-grained visual changes in a complete manner, which requires a large quantity of data for training. Directly accumulating historical observations introduces substantial computational overhead, while fixed-window, uniform sampling, or heuristic sampling strategies may retain redundant frames and miss key navigation events. Relying on external spatial tools can provide additional geometric information, but it also significantly increases system complexity and GPU memory requirements, weakening the efficiency for practical deployment.
Therefore, efficient VLN is not merely a problem of state representation, but relies on the synergy between efficient data utilization and memory management. In this end, we propose
LookStep
, an VLN framework for continuous VLN, consisting of two modules:
Language Centric Future State Modeling
and
Event Driven Rolling Memory
. Language Centric Future State Modeling reformulates action prediction from direct next-step into future state modeling action evaluation to better use the data in training.
Viewed through the lens of test-time learning
Zhou et al. (2025b)
;
Zhou et al. (2025a)
;
Tian et al. (2025)
;
Tian et al. (2026b)
, Event Driven Rolling Memory can be regarded as a form of online adaptation in the memory space that requires no parameter updates. The model actively maintains navigation-critical historical information by autonomously determining, at each step, whether the current observation should be written into a bounded episodic memory and what semantic role it should play, thereby continually updating the agent’s episodic state.
Furthermore, we provide an oracle-level information-theoretic motivation showing that expert-derived future-state labels can contain action-relevant information. Empirically, we evaluate the effectiveness and efficiency of LookStep on two VLN-CE benchmarks. As shown in Figure
1
,
LookStep enables data- and memory-efficient navigation without relying on large-scale additional data or auxiliary spatial modeling tools, and achieves SOTA performance among methods under the same training settings, reaching a success rate of 49.7% on R2R-CE Val-Unseen.
Our contributions are summarized as follows:
•
We propose
LookStep
, a resource efficiency VLN framework. The framework explicitly models navigation progress and candidate-action future states before predicting the final action, and actively preserves navigation-critical historical observations through model-generated memory write decisions and semantic memory roles.
•
We provide an oracle-level information-theoretic motivation showing that expert-derived future-state labels can contain action-relevant information.
•
We conduct extensive experiments on the VLN-CE benchmarks to validate the effectiveness and efficiency of our method. The results show that, using only monocular RGB observations and without relying on external spatial modeling tools, our framework still achieves competitive navigation performance with data and memory efficiency.

## Method

3.1
Navigation Task Definition
The Vision-and-Language Navigation task in continuous environments is defined as follows. At timestamp
t
t
, an embodied agent is provided with a natural language instruction
I
I
and an ego-centric RGB observation
x
t
∈
R
3
×
H
×
W
x_{t}\in\mathrm{R}^{3\times H\times W}
. The observation sequence is
O
t
=
{
x
0
,
…
,
x
t
}
O_{t}=\{x_{0},\dots,x_{t}\}
and the action space is
A
=
{
MOVE
,
TURN_LEFT
,
TURN_RIGHT
,
STOP
}
A=\{\texttt{MOVE},\texttt{TURN\_LEFT},\texttt{TURN\_RIGHT},\texttt{STOP}\}
. The goal is to predict the next action
a
t
+
1
∈
A
a_{t+1}\in A
. Each action corresponds to a fine-grained physical change. After the action is executed, a new observation
x
t
+
1
x_{t+1}
is obtained. This process iterates until the agent executes the
Stop
action at the target location as specified by the instruction.
3.2
Methods Architecture
Figure 2:
Structure of LookStep approach. It uses language tags in Language Centric Future State Modeling and Event Driven Rolling Memory to realize data and memory efficiency navigation.
Existing VLN methods typically predict the next action directly from language instructions, often with the assistance of visual-side spatial modules. Current approaches suffer from two orthogonal limitations in both data usage and memory management. On the one hand, the prevailing next-step action prediction paradigm requires large-scale expert data supervision, limiting the data efficiency and scalability of VLN training. Moreover, its dependence on external spatial modeling modules increases memory cost and underutilizes the intrinsic visual-spatial understanding and language reasoning abilities of MLLMs. On the other hand, existing memory management strategies mainly rely on memory sampling, which may fail to preserve navigation-relevant historical information and therefore introduce ineffective or missing memory contexts during long-horizon navigation.
To address the above two limitations, we propose
LookStep
, whose overall framework is illustrated in Figure
2
. LookStep consists of two complementary components:
Language Centric Future State Modeling
and
Event Driven Rolling Memory
.
First, to overcome the limitations of existing VLN methods that mainly rely on next-step action imitation and suffer from inefficient data utilization,
Language Centric Future State Modeling
leverages the visual understanding and linguistic expression abilities of MLLMs to represent the short-term navigation consequence of each candidate action as a compact language label. Given the VLN input, the model jointly predicts the current coarse-grained navigation progress, the future navigation state associated with each candidate action, and the final action. In this way, VLN training is transformed from simple action imitation into future-oriented action evaluation. This design enables the model to make fuller use of trajectory data during training and enhances its understanding of actions during navigation.
Second, to address the redundancy of historical observations and the difficulty of preserving key events,
Event Driven Rolling Memory
models historical context as a memory bank dynamically updated by navigation events. At each step, the model not only predicts the next action, but also determines whether the current observation should be written into long-term memory and assigns it a semantic role. During inference, key events trigger memory writes. When the memory exceeds its capacity, the earliest entries are removed in a first-in-first-out (FIFO) manner. This strategy reduces computational overhead while retaining the most critical historical information for navigation decision-making.
Formally, given the instruction
I
I
, the current observation
x
t
x_{t}
, and the historical observations
O
t
−
1
O_{t-1}
, the model is required to predict three components in natural language:
MLLM
​
(
I
,
O
t
−
1
,
x
t
)
=
{
𝒫
t
,
ℳ
t
,
a
t
+
1
}
\text{MLLM}(I,O_{t-1},x_{t})=\{\mathcal{P}_{t},\ \mathcal{M}_{t},\ a_{t+1}\}
(1)
where
𝒫
t
\mathcal{P}_{t}
is the future state prediction and
ℳ
t
\mathcal{M}_{t}
is the memory management state. We will introduce them in detail below.
3.3
Language Centric Future State Modeling
We adopt a
L
anguage Centric
F
uture
S
tate Modeling (LFS) strategy to explicitly model the possible navigation outcomes of candidate actions, which enables the model to make fuller use of trajectory data during training and enhances its understanding of actions during navigation.
Specifically,
𝒫
t
\mathcal{P}_{t}
consists of two aspects of the navigation process. Firstly, we predict the current coarse-grained navigation progress
p
t
p_{t}
, which strengthens the model’s understanding of its current position, path completion status, and proximity to the target. We use a predefined label set to describe the navigation progress. Secondly, we model the short-term navigation outcome
F
t
F_{t}
that each candidate action in the action space may lead to, enabling the model to compare the consequences of different actions before producing the final action. For each action in the action space, we use an outcome label set to describe the possible outcomes.
𝒫
t
=
{
p
t
,
F
t
}
\mathcal{P}_{t}=\{p_{t},F_{t}\}
(2)
For effective training and prediction, we organize the corresponding outcomes into a structured language sequence using the tags described below.
•
<Progress>
p
t
p_{t}
</Progress>
: current coarse grained navigation progress
•
<Outcome>
F
t
F_{t}
</Outcome>
:future navigation states outcomes
All outcomes are selected from a predefined label set designed according to navigation-specific rules to ensure output consistency and controllability. Detailed definitions of these labels are provided in the Appendix
B
.
3.4
Event Driven Rolling Memory
We adopt
E
vent
D
riven
R
olling
M
emory (EDRM) to address the loss of critical historical information and contextual inconsistency caused by sampling-based history modeling methods. Our method introduces an active memory selection mechanism, where the navigation model autonomously determines whether the current observation constitutes a navigation-critical event, whether it should be incorporated into historical memory, and what semantic role it plays in the navigation process.
At each navigation step, the model performs unified memory management, denoted as
ℳ
t
\mathcal{M}_{t}
. The goal of
ℳ
t
\mathcal{M}_{t}
is to actively identify navigation-critical information, such as key action transitions, important landmarks, and goal-related evidence, and preserve them as part of the historical context. This enhances the informativeness of historical observations for estimating the current navigation state. Specifically,
ℳ
t
\mathcal{M}_{t}
consists of two components: a memory write label
W
t
W_{t}
, which determines whether the current observation should be stored in historical memory, and a memory role label
R
t
m
R_{t}^{m}
, which specifies the semantic role of this observation in the navigation process:
ℳ
t
=
{
W
t
,
R
t
}
\mathcal{M}_{t}=\{W_{t},R_{t}\}
(3)
Similar to the Language Centric Future State Modeling, the memory management state is also organized in language sequence, with a detailed predefined label set described in the Appendix
B
:
•
<MemoryWrite>
W
t
W_{t}
</MemoryWrite>
: indicates whether the current observation should be written into long-term memory.
•
<MemoryRole>
R
t
R_{t}
</MemoryRole>
: describes the semantic role of the current observation in the navigation process.
During inference, the model updates the event memory online according to the generated memory write label
W
t
W_{t}
. When
W
t
=
keep
W_{t}=\text{keep}
, the current observation
x
t
x_{t}
and its corresponding memory role
R
t
m
R_{t}^{m}
are written into memory. When
W
t
=
drop
W_{t}=\text{drop}
, the current observation is not added to memory and is only temporarily retained as part of the recent observation context. We implement the memory with first-in-first-out (FIFO) queues, which enable lightweight rolling memory updates while preserving the most critical historical information for navigation decision-making.
3.5
Training Process
We train LookStep to autoregressively generate, at every step
t
t
along an expert trajectory, a single structured target that unifies the two components introduced above:
𝒯
t
⋆
=
(
p
t
⋆
,
F
t
⋆
,
W
t
⋆
,
R
t
⋆
,
a
t
+
1
⋆
)
.
\mathcal{T}_{t}^{\star}=\bigl(p_{t}^{\star},\,F_{t}^{\star},\,W_{t}^{\star},\,R_{t}^{\star},\,a_{t+1}^{\star}\bigr).
(4)
The action
a
t
+
1
⋆
a_{t+1}^{\star}
is taken directly from the ground-truth action label, while the progress
p
t
⋆
p_{t}^{\star}
, candidate-action outcomes
F
t
⋆
F_{t}^{\star}
, memory-write decision
W
t
⋆
W_{t}^{\star}
, and memory role
R
t
m
,
⋆
R_{t}^{m,\star}
are derived automatically from the ground-truth trajectory according to the labelling rules detailed in the Appendix
B
. Denoting the input context as
X
t
=
(
I
,
O
t
−
1
,
x
t
)
X_{t}=(I,O_{t-1},x_{t})
, the model factorizes the joint distribution autoregressively in order. Let
w
1
⋆
,
…
,
w
K
t
⋆
w_{1}^{\star},\dots,w_{K_{t}}^{\star}
denote the tokenization of
𝒯
t
⋆
\mathcal{T}_{t}^{\star}
. The training objective is the standard next-token negative log-likelihood over the full structured sequence:
ℒ
(
θ
)
=
−
𝔼
(
X
t
,
𝒯
t
⋆
)
∼
𝒟
∑
k
=
1
K
t
log
P
θ
(
w
k
⋆
|
X
t
,
w
<
k
⋆
)
.
\mathcal{L}(\theta)=-\,\mathbb{E}_{(X_{t},\mathcal{T}_{t}^{\star})\sim\mathcal{D}}\sum_{k=1}^{K_{t}}\log P_{\theta}\!\left(w_{k}^{\star}\,\middle|\,X_{t},\,w_{<k}^{\star}\right).
(5)
Unlike conventional VLN training that only back-propagates through the action token, Eq. (
5
) simultaneously supervises progress estimation, future-state imagination, memory-event recognition, and final action selection under a single loss. As a result, the final action prediction is compelled to route through the language-form future-state variable
F
t
F_{t}
rather than being inferred directly from
X
t
X_{t}
, converting otherwise implicit reasoning over candidate-action consequences into an explicit and supervised intermediate signal. Meanwhile, key-event recognition for memory management is internalized into the same autoregressive generation process without any auxiliary objective or hand-crafted heuristics. More importantly, this auxiliary task design extends supervision from action-level imitation to trajectory-level reasoning, thereby improving data utilization. The label of LookStep used in the training process is constructed based on the expert trajectory, which is detailed described in the Appendix
B
Table 1:
Comparison with SOTA methods on VLN-CE R2R and RxR Val-Unseen splits.
External data includes any sources beyond the standard R2R/RxR-CE datasets.
All results are from their respective papers.
Pano, Odo, Depth, and S.RGB respectively represent panoramic view, odometry, depth, and single RGB. NaVILA* excludes human-following data. JanusVLN means 0K extra training data version. StreamVLN* uses EnvDrop as external data version.
Method
Observation
Training
R2R Val-Unseen
RxR Val-Unseen
Pano.
Odo.
Depth
S.RGB
Auxiliary Modules
External Data
NE
↓
\downarrow
OS
↑
\uparrow
SR
↑
\uparrow
SPL
↑
\uparrow
NE
↓
\downarrow
SR
↑
\uparrow
SPL
↑
\uparrow
HPN+DN
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
6.31
40.0
36.0
34.0
-
-
-
CMA
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
6.20
52.0
41.0
36.0
8.76
26.5
22.1
Sim2Sim
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
6.07
52.0
43.0
36.0
-
-
-
VLN
↻
\circlearrowright
BERT
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
5.74
53.0
44.0
39.0
8.98
27.0
22.6
Ego
2
-Map
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
5.54
56.0
47.0
41.0
-
-
-
DreamWalker
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
5.53
59.0
49.0
44.0
-
-
-
GridMM
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
5.11
61.0
49.0
41.0
-
-
-
Reborn
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
5.40
57.0
50.0
46.0
5.98
48.6
42.0
InstructNav
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
6.89
-
31.0
24.0
-
-
-
COSMO
✓
\checkmark
-
-
-
56.0
47.0
40.0
-
-
-
AO-Planner
✓
\checkmark
✓
\checkmark
-
-
5.55
59.0
47.0
33.0
7.06
43.3
30.5
LAW
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
6.83
44.0
35.0
31.0
10.90
8.0
8.0
MapNav
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
4.93
53.0
39.7
37.2
-
-
-
g3D-LF
✓
\checkmark
✓
\checkmark
✓
\checkmark
-
-
5.70
59.5
47.2
34.6
-
-
-
Seq2Seq
✓
\checkmark
✓
\checkmark
-
-
7.77
37.0
25.0
22.0
12.10
13.9
11.9
Navid-4D
✓
\checkmark
✓
\checkmark
-
-
5.99
55.7
43.8
37.1
-
-
-
NavMorph
✓
\checkmark
✓
\checkmark
-
-
5.75
56.9
47.9
33.2
8.85
30.8
22.8
NaVid
✓
\checkmark
✓
\checkmark
953K
5.47
49.1
37.4
35.9
-
-
-
Uni-NaVid
✓
\checkmark
✓
\checkmark
3577K
5.58
53.3
47.0
42.7
6.24
48.7
40.9
NaVILA*
✓
\checkmark
✓
\checkmark
12574K
5.37
57.6
49.7
45.5
6.77
49.3
44.0
JanusVLN
✓
\checkmark
✓
\checkmark
0K
5.17
58.0
52.8
49.2
6.46
51.4
44.3
Sim2Real
✓
\checkmark
0K
5.95
55.8
44.9
30.4
8.79
36.7
25.5
StreamVLN*
✓
\checkmark
10033K
6.05
53.8
45.5
41.6
-
-
-
Ours
✓
\checkmark
0K
5.34
55.9
49.7
45.3
6.89
46.9
39.9
3.6
Theoretical Motivation
We provide an oracle-level information-theoretic perspective to motivate the design of Language-Centric Future State Modeling. Let
X
t
X_{t}
denote the navigation context,
a
t
+
1
⋆
a_{t+1}^{\star}
the expert action, and
F
t
⋆
F_{t}^{\star}
the action-relevant future-
state labels constructed from the expert trajectory. Under log loss, the Bayes-optimal risks of direct action prediction and oracle future-state-conditioned prediction are
ℛ
base
⋆
=
H
⁡
(
a
t
+
1
⋆
∣
X
t
)
,
\mathcal{R}_{\mathrm{base}}^{\star}=H(a_{t+1}^{\star}\mid X_{t}),
(6)
ℛ
oracle
​
-
​
fsm
⋆
=
H
⁡
(
a
t
+
1
⋆
∣
X
t
,
F
t
⋆
)
.
\mathcal{R}_{\mathrm{oracle\text{-}fsm}}^{\star}=H(a_{t+1}^{\star}\mid X_{t},F_{t}^{\star}).
(7)
Their difference is
ℛ
base
⋆
−
ℛ
oracle
​
-
​
fsm
⋆
\displaystyle\mathcal{R}_{\mathrm{base}}^{\star}-\mathcal{R}_{\mathrm{oracle\text{-}fsm}}^{\star}
=
I
⁡
(
a
t
+
1
⋆
;
F
t
⋆
∣
X
t
)
≥
0
.
\displaystyle=I(a_{t+1}^{\star};F_{t}^{\star}\mid X_{t})\geq 0.
(8)
The inequality is strict when
I
⁡
(
a
t
+
1
⋆
;
F
t
⋆
∣
X
t
)
>
0
I(a_{t+1}^{\star};F_{t}^{\star}\mid X_{t})>0
.
This identity shows that an oracle future-state representation can reduce action uncertainty by explicitly exposing information relevant to candidate-action selection. It therefore motivates our design of structured candidate-action outcomes. Additionally, at inference time, LookStep does not observe
F
t
⋆
F_{t}^{\star}
, but generates
F
^
t
\hat{F}_{t}
, this may introduce the gap between optimal predictor and real situation. We provide a detailed analysis about this gap in Appendix
A
and our experiment result in Section 4 shows the effectiveness of the Language Centric Future State Modeling.
Figure 3:
Qualitative results of our methods on real-world.
