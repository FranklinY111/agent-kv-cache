# AgentVLN: Towards Agentic Vision-and-Language Navigation

paper_id: arxiv:2603.17670
tier: H
source_used: html_arxiv
warning: none

## Intro

Vision-and-Language Navigation (VLN) requires embodied agents to make sequential decisions in complex physical environments by following natural-language instructions based on dynamically acquired egocentric observations.
Despite the strong semantic understanding exhibited by Vision-Language Models (VLMs) on 2D images
[
44
,
4
,
5
,
32
,
12
,
39
,
27
]
, a significant gap remains in effectively deploying them in the highly unstructured and uncertain 3D physical world
[
6
,
16
,
35
,
53
,
52
]
.
Figure 1
:
Performance comparison
on the Val-Unseen split of RxR-CE dataset
[
23
]
. AgentVLN outperforms existing state-of-the-art models while utilizing a substantially smaller parameter footprint. Furthermore, owing to its lightweight architecture, AgentVLN supports real-time local inference on Jetson embedded edge boards, eliminating the reliance on remote cloud deployment.
Current VLN systems can be primarily categorized into two paradigms: single-system and dual-system architectures.
Despite their progress, both still face critical challenges.
Single-system approaches
[
48
,
57
,
63
]
seek to implicitly map visual and linguistic features to action chunks using massive amounts of video-trajectory data. This black-box mapping
struggles to learn
the underlying geometric structure of navigation, limiting its cross-environment generalization.
Dual-system methods
[
41
,
47
]
typically introduce diffusion-based modules as trajectory generators while employing VLMs as low-frequency global planners. However, a pronounced cross-space disconnect frequently emerges between the generated 3D trajectories and the 2D visual representations of the VLMs. This stems from the fact that pre-trained VLMs inherently lack the capacity to reason about 3D geometry and metric scale.
Moreover, both paradigms struggle with spatial scale ambiguity.
Monocular RGB observations lack reliable depth cues, making it hard for
VLMs to localize targets involving spatial prepositions. While some methods
[
63
,
57
,
41
]
inject spatial information through additional depth-estimation modules
[
43
,
29
]
, this typically increases inference latency and context length, hindering efficient deployment.
To address the aforementioned issues, we propose
AgentVLN
, a novel and highly efficient embodied navigation framework. We reformulate the VLN system under a “VLM-as-Brain” paradigm that decouples high-level cognitive reasoning from low-level planning execution, and model the task as a Partially Observable Semi-Markov Decision Process (POSMDP). In AgentVLN, the VLM acts as the central controller and makes decisions based solely on the current multimodal context, performing global path navigation and local target localization.
By alternately invoking perception-level skills and cross-timestep planning-level skills, the system seamlessly scales from short-horizon exploration and error correction to long-horizon navigation, enabling robust generalization.
To tackle the multi-level representation inconsistency in dual-system VLN, we propose a cross-space representation mapping mechanism. In contrast to prior approaches that forcefully align multimodal features in an implicit high-dimensional latent space, we explicitly project 3D waypoints calculated by the perception layer onto the
2D image plane via perspective projection, producing pixel-aligned visual prompts that are directly consumable by the VLM.
This design closes the semantic gap between 2D visual representations and 3D physical structure, significantly improving generalization in long-horizon navigation.
We further equip AgentVLN with a context-conditioned self-correction mechanism.
When the system encounters occlusions, blind spots, or trajectory deviations,
it generates fine-grained exploratory actions to actively recover, mitigating error accumulation and improving robustness in complex, unseen environments.
Furthermore, to mitigate spatial scale ambiguity during local target localization, we introduce a Query-Driven Perceptual Chain-of-Thought (QD-PCoT) to
enable a VLN system to actively query for geometric cues on demand.
When confronted with spatial ambiguity, the agent actively formulates natural-language queries and invokes perception-layer skills.
By integrating multi-round interactive feedback into an explicit chain-of-thought deduction, the agent ultimately infers instruction-consistent target pixel coordinates, which are then passed to planning-level skills to execute navigation.
Finally, we build AgentVLN-Instruct, a large-scale instruction-tuning dataset that tightly aligns high-level instructions with low-level skill invocations. It features a dynamic stage-routing mechanism conditioned on target visibility, explicitly mirroring the human wayfinding process: navigate coarsely first, localize precisely second.
As shown in Fig.
1
, AgentVLN consistently outperforms prior state-of-the-art methods on the VLN-CE benchmark while using a substantially smaller parameter budget, delivering a superior accuracy–efficiency trade-off. Benefiting from its lightweight design, AgentVLN enables real-time, on-device inference on Jetson embedded edge platforms, removing the need for remote cloud deployment and the associated communication and decoding latency. Moreover, real-world evaluations further validate its robustness in long-horizon planning and efficient execution across diverse scenarios.
In summary, our key contributions are threefold:
•
We propose AgentVLN under a “VLM-as-Brain” paradigm, which decomposing long-horizon navigation into high-level semantic reasoning and skill scheduling over a plug-and-play library, yielding strong generalization in unseen, complex environments.
•
We introduce a cross-space representation mapping mechanism that converts the environment’s implicit 3D geometric topology into explicit, pixel-aligned visual prompts, and couple it with context-aware fine-grained self-correction and active exploration to enhance robustness.
•
We present a novel Query-Driven Perceptual Chain-of-Thought (QD-PCoT), enabling metacognitive target localization by actively querying for missing spatial cues during instruction grounding.

## Method

3.1
Overview
Figure 2
:
Overview of the AgentVLN framework. AgentVLN employs a VLM-as-Brain paradigm, decomposing long-horizon navigation into modular skill executions.
Additionally, a context-driven fine-grained strategy and QD-PCoT mitigate localization errors and scale ambiguities, ensuring precise 3D target grounding.
In this section, we present AgentVLN, a novel and efficient embodied navigation framework. Unlike prevailing end-to-end approaches that require massive video datasets for pre-training to implicitly learn spatial geometry into policies, AgentVLN adopts a
VLM-as-Brain
embodied paradigm. This paradigm explicitly decouples high-level cognitive reasoning from low-level skill execution. Specifically, we leverage a VLM as the central controller to interpret complex natural-language instructions and decompose long-horizon navigation into a structured sequence of skill invocations.
As a general-purpose embodied agent, AgentVLN can generalize
to various downstream tasks, including instruction-guided navigation, autonomous exploration, and semantic mapping.
Moreover, AgentVLN abstracts the underlying motion mechanics into a highly modular and plug-and-play skill library. As a result,
adapting to novel environments or tasks
can be achieved by updating or expanding the skill library, without retraining the multi-billion-parameter VLM.
3.2
Problem Definition
We formalize AgentVLN’s
decision-making process as a Partially Observable Semi-Markov Decision Process (POSMDP) jointly conditioned on natural language and temporal memory, defined as
ℳ
=
⟨
𝒮
,
𝒪
,
ℱ
,
𝒯
,
ℐ
,
ℋ
⟩
\mathcal{M}=\langle\mathcal{S},\mathcal{O},\mathcal{F},\mathcal{T},\mathcal{I},\mathcal{H}\rangle
. The state
s
∈
𝒮
s\in\mathcal{S}
encodes the agent’s global position and pose, while the observation
o
t
∈
𝒪
o_{t}\in\mathcal{O}
comprises
egocentric data streams acquired from onboard sensors at time step
t
t
.
The agent’s action space is no longer defined by low-level continuous velocity commands or discrete directional movements (
e.g.
, forward/left/right), but rather by a set of skill functions
ℱ
=
{
f
1
,
f
2
,
…
,
f
K
}
\mathcal{F}=\{f_{1},f_{2},\dots,f_{K}\}
.
The multi-step transition dynamics
𝒯
\mathcal{T}
describe the state evolution laws over a variable time steps
τ
\tau
induced by executing a skill, denoted as
P
(
s
t
+
τ
,
τ
∣
s
t
,
f
)
P(s_{t+\tau},\tau\mid s_{t},f)
. Concretely, at each decision step
t
t
, the agent generates a high-level control policy or a structured calling instruction to activate a skill based on the current history context
ℋ
t
\mathcal{H}_{t}
, visual observations
o
t
o_{t}
, and user instructions
ℐ
\mathcal{I}
:
c
k
∼
π
θ
​
(
f
∣
ℋ
t
k
,
o
t
k
,
ℐ
)
,
f
∈
ℱ
,
c_{k}\sim\pi_{\theta}(f\mid\mathcal{H}_{t_{k}},o_{t_{k}},\mathcal{I}),\hskip 9.24994ptf\in\mathcal{F},
(1)
where
π
θ
\pi_{\theta}
is
the policy model parameterized by VLM.
Motivated by the human cognitive pattern of “perceive before act”, we further decompose the skill set into perception-level skills
ℱ
p
​
e
​
r
​
c
​
e
​
p
​
(
τ
=
0
)
\mathcal{F}_{percep}(\tau=0)
and planning-level skills
ℱ
p
​
l
​
a
​
n
​
(
τ
>
0
)
\mathcal{F}_{plan}(\tau>0)
, with
ℱ
=
ℱ
p
​
e
​
r
​
c
​
e
​
p
∪
ℱ
p
​
l
​
a
​
n
\mathcal{F}=\mathcal{F}_{percep}\cup\mathcal{F}_{plan}
.
Perception-level skills extract geometric or semantic features from the environment and return augmented observations
Δ
​
o
\Delta o
, which are integrated into the context to reduce local ambiguity and inform subsequent decisions. In contrast, planning-level skills perform closed-loop physical execution: given a skill policy
π
f
\pi_{f}
, they produce a sequence of low-level actions
a
t
a_{t}
over
τ
\tau
time steps, following the multi-step transition distribution:
P
(
s
t
k
+
τ
,
τ
∣
s
t
k
,
f
c
k
)
=
∑
a
1
​
…
​
a
τ
(
∏
i
=
0
τ
−
1
P
(
s
t
k
+
i
+
1
∣
s
t
k
+
i
,
a
t
k
+
i
)
π
f
c
k
(
a
t
k
+
i
)
)
β
f
c
k
(
s
t
k
+
τ
)
.
P(s_{t_{k}+\tau},\tau\mid s_{t_{k}},f_{c_{k}})=\sum_{a_{1}\dots a_{\tau}}\left(\prod_{i=0}^{\tau-1}P(s_{t_{k}+i+1}\mid s_{t_{k}+i},a_{t_{k}+i})\pi_{f_{c_{k}}}(a_{t_{k}+i})\right)\beta_{f_{c_{k}}}(s_{t_{k}+\tau}).
(2)
Here,
π
f
c
k
​
(
a
t
k
+
i
)
\pi_{f_{c_{k}}}(a_{t_{k}+i})
is the control signal produced by the navigation skill at step
i
i
,
P
⁡
(
s
t
k
+
i
+
1
∣
s
t
k
+
i
,
a
t
k
+
i
)
P(s_{t_{k}+i+1}\mid s_{t_{k}+i},a_{t_{k}+i})
denotes the local state transition under action
a
t
k
+
i
a_{t_{k}+i}
,
and
β
f
c
k
​
(
s
t
k
+
τ
)
∈
[
0
,
1
]
\beta_{f_{c_{k}}}(s_{t_{k}+\tau})\in[0,1]
is the skill termination condition that determines whether the VLM needs to initiate a new decision cycle. If
β
=
0
\beta=0
, the current planning skill continues; otherwise, the VLM updates the state context and proceeds to the next semi-Markov decision-making cycle.
In VLN,
the VLM is optimized to precisely translate high-dimensional, complex semantic intentions with spatiotemporal motion trajectories in the physical space.
In the initial stages of an episode, the VLM tends to alternately invoke perception and planning skills. First, it calls upon
ℱ
p
​
e
​
r
​
c
​
e
​
p
\mathcal{F}_{percep}
given
𝒪
\mathcal{O}
to construct a local geometric map. Subsequently, incorporating the spatial prepositions within
ℐ
\mathcal{I}
, the VLM triggers a planning skill to execute a
τ
\tau
-step movement. When the visual features in the observation
o
t
o_{t}
highly match the destination description in the navigation instruction
ℐ
n
​
a
​
v
\mathcal{I}_{nav}
, the decision-making process automatically switches from global path navigation to local target localization, guiding the robot to accomplish precise docking.
3.3
Global Path Navigation
To address 3D trajectory failures arising from multi-level representation inconsistencies, typically of popular dual-system architectures, AgentVLN introduces a novel cross-space representation mapping mechanism.
During navigation, the VLM first invokes the perception-level skill
ℱ
p
​
e
​
r
​
c
​
e
​
p
\mathcal{F}_{percep}
to update the agent’s global state
𝒮
\mathcal{S}
and construct an incremental exploration map.
At each time step
t
t
, the agent receives multimodal observations
o
t
=
{
I
t
r
​
g
​
b
,
D
t
}
o_{t}=\{I_{t}^{rgb},D_{t}\}
together with its pose in the world coordinate system
T
t
=
[
R
t
∣
𝐭
t
]
∈
S
​
E
​
(
3
)
T_{t}=[R_{t}\mid\mathbf{t}_{t}]\in SE(3)
, where
R
t
∈
S
​
O
​
(
3
)
R_{t}\in SO(3)
is the rotation matrix and
𝐭
t
=
[
x
t
,
y
t
,
h
c
]
T
\mathbf{t}_{t}=[x_{t},y_{t},h_{c}]^{T}
is the translation vector with camera height
h
c
h_{c}
. Given the camera intrinsic matrix
K
∈
ℝ
3
×
3
K\in\mathbb{R}^{3\times 3}
, for any valid pixel
𝐩
i
​
m
​
g
=
[
u
,
v
,
1
]
T
\mathbf{p}_{img}=[u,v,1]^{T}
with depth
d
d
in
D
t
D_{t}
, we back-project
it into a 3D point
𝐏
w
\mathbf{P}^{w}
in the world coordinate system via
𝐏
w
=
R
t
​
(
d
⋅
K
−
1
​
𝐩
i
​
m
​
g
)
+
𝐭
t
.
\mathbf{P}^{w}=R_{t}(d\cdot K^{-1}\mathbf{p}_{img})+\mathbf{t}_{t}.
(3)
As the agent moves, these back-projected points are incrementally updated into a global occupancy grid map, enabling planning-level skills to generate a series of 3D waypoints.
To enable the VLM to make navigation decisions directly within the visual space, let a globally feasible path point in the world coordinate system be denoted as
𝐏
p
​
a
​
t
​
h
w
=
[
X
p
​
a
​
t
​
h
,
Y
p
​
a
​
t
​
h
,
0
]
T
\mathbf{P}_{path}^{w}=[X_{path},Y_{path},0]^{T}
. Through the inverse transformation of the camera pose
T
t
T_{t}
and perspective projection, we calculate the pixel coordinates
𝐩
p
​
a
​
t
​
h
i
​
m
​
g
=
[
u
p
​
a
​
t
​
h
,
v
p
​
a
​
t
​
h
,
1
]
T
\mathbf{p}_{path}^{img}=[u_{path},v_{path},1]^{T}
of this 3D path point on the current observation:
s
⋅
𝐩
p
​
a
​
t
​
h
i
​
m
​
g
=
K
​
R
t
−
1
​
(
𝐏
p
​
a
​
t
​
h
w
−
𝐭
t
)
,
s\cdot\mathbf{p}_{path}^{img}=KR_{t}^{-1}(\mathbf{P}_{path}^{w}-\mathbf{t}_{t}),
(4)
where
s
s
is the depth scale factor of the mapped point in the camera coordinate system. By converting the environment’s implicit 3D topology into explicit, pixel-aligned visual prompts,
the VLM only needs to select the matching path in the pixel space based on the semantics of
ℐ
\mathcal{I}
.
It then invokes the planning-level skills
ℱ
p
​
l
​
a
​
n
\mathcal{F}_{plan}
to restore this selection to a 3D waypoint for navigation control.
This mechanism not only resolves the VLM’s inherent deficit in spatial perception but also significantly improves generalization in long-horizon navigation.
Furthermore, to mitigate the issues, like view occlusions, instruction ambiguity, and accumulated localization errors in complex environments, we present a context-driven, fine-grained closed-loop self-correction and active exploration mechanism. When the current observation
o
t
o_{t}
contains no globally feasible path projection that is semantically relevant to
ℐ
\mathcal{I}
,
the agent performs commonsense reasoning and local geometric inference conditioned on
ℋ
t
\mathcal{H}_{t}
and
ℐ
\mathcal{I}
, and outputs fine-grained actions:
a
t
∼
π
θ
​
(
a
∣
ℋ
t
,
o
t
,
ℐ
)
,
a
∈
{
Forward, Left, Right
}
.
a_{t}\sim\pi_{\theta}(a\mid\mathcal{H}_{t},o_{t},\mathcal{I}),\quad a\in\{\texttt{Forward, Left, Right}\}.
(5)
Importantly, in blind spots without feasible global path guidance, the agent is not forced to execute long-distance blind displacements.
Instead, this context-based fine-tuning enables the agent to autonomously look around and to promptly correct its course when deviating from the intended route. Once a valid global path mapping is successfully captured, AgentVLN resumes alternating between perception- and planning-level skills for efficient long-horizon execution.
This dynamic switching between macro-skill invocation and context-driven corrective fine-tuning endows AgentVLN with both high efficiency and strong self-recovery, improving robustness under trajectory deviations.
3.4
Local Target Localization
As navigation proceeds, once the agent’s observation
o
t
o_{t}
contains multimodal evidence that strongly matches the destination description in the instruction
ℐ
\mathcal{I}
,
AgentVLN smoothly transitions from exploration-based global path planning to local target localization.
In this stage, the VLM locks onto the destination target coordinates in the egocentric 2D view, and achieves precise docking through spatial geometric remapping.
However, in real-world unstructured environments, instructions frequently exhibit spatial ambiguity. Under such ambiguity, relying solely on monocular RGB makes it difficult for the VLM to accurately predict the target’s pixel coordinates, frequently leading to failures due to scale uncertainty and depth-perspective ambiguity.
To address this key limitation, we propose a novel Query-Driven Perceptual Chain-of-Thought (QD-PCoT), endowing the agent with the metacognitive ability to actively query missing information.
Specially, when the model detects spatial ambiguity, it does not blindly output coordinates. Instead, it generates an intermediate natural-language query
(e.g., “How many meters away is the chair in front of me?”)
and triggers a specific perception-level skill
ℱ
p
​
e
​
r
​
c
​
e
​
p
\mathcal{F}_{percep}
. The returned geometric/semantic information is then fed back into the context as an incremental textual prompt.
Guided by this multi-step reasoning process,
the model then outputs precise destination pixel coordinates
𝐩
t
​
a
​
r
​
g
​
e
​
t
i
​
m
​
g
=
[
u
t
​
a
​
r
​
g
​
e
​
t
,
v
t
​
a
​
r
​
g
​
e
​
t
,
1
]
T
\mathbf{p}_{target}^{img}=[u_{target},v_{target},1]^{T}
that strictly align with the instructional intent. To project the pixel coordinates into 3D coordinate system, we extract its depth
d
t
​
a
​
r
​
g
​
e
​
t
=
D
t
​
(
u
t
​
a
​
r
​
g
​
e
​
t
,
v
t
​
a
​
r
​
g
​
e
​
t
)
d_{target}=D_{t}(u_{target},v_{target})
from the depth map
D
t
D_{t}
and back-project it into the local camera coordinate system:
𝐏
t
​
a
​
r
​
g
​
e
​
t
c
=
d
t
​
a
​
r
​
g
​
e
​
t
⋅
K
−
1
​
𝐩
t
​
a
​
r
​
g
​
e
​
t
i
​
m
​
g
=
[
(
u
t
​
a
​
r
​
g
​
e
​
t
−
c
x
)
⋅
d
t
​
a
​
r
​
g
​
e
​
t
f
x
(
v
t
​
a
​
r
​
g
​
e
​
t
−
c
y
)
⋅
d
t
​
a
​
r
​
g
​
e
​
t
f
y
d
t
​
a
​
r
​
g
​
e
​
t
]
,
\mathbf{P}_{target}^{c}=d_{target}\cdot K^{-1}\mathbf{p}_{target}^{img}=\begin{bmatrix}\frac{(u_{target}-c_{x})\cdot d_{target}}{f_{x}}\\
\frac{(v_{target}-c_{y})\cdot d_{target}}{f_{y}}\\
d_{target}\end{bmatrix},
(6)
where
f
x
f_{x}
,
f
y
f_{y}
are focal lengths, and
c
x
c_{x}
,
c
y
c_{y}
represent the principal point. Given the current pose
T
t
T_{t}
, we transform the 3D point to the global coordinate system via a rigid-body transformation:
𝐏
t
​
a
​
r
​
g
​
e
​
t
w
=
R
t
​
𝐏
t
​
a
​
r
​
g
​
e
​
t
c
+
𝐭
t
.
\mathbf{P}_{target}^{w}=R_{t}\mathbf{P}_{target}^{c}+\mathbf{t}_{t}.
(7)
In this way, the VLM’s high-level semantic selection in the 2D visual plane is seamlessly translated into 3D target coordinates
𝐏
t
​
a
​
r
​
g
​
e
​
t
w
\mathbf{P}_{target}^{w}
in physical space, after which planning-level skills are invoked to execute accurate goal-reaching and docking.
3.5
AgentVLN-Instruct Dataset
To address the instruction-skill alignment gap, we construct AgentVLN-Instruct, a large-scale dataset based on Habitat. Deviating from singular control policies, it introduces a dynamic stage-routing mechanism conditioned on target visibility in
I
t
r
​
g
​
b
I_{t}^{rgb}
, emulating coarse-to-fine human wayfinding. In global path planning, the model invokes perception skills
ℱ
p
​
e
​
r
​
c
​
e
​
p
\mathcal{F}_{percep}
to select expert-aligned waypoints. To foster robust self-localization and closed-loop error correction, we inject trajectory noise and utilize fine-grained action sequences as fallbacks when visual waypoints are absent. In local target localization, a multi-round perceptual Chain-of-Thought (CoT) simulates active reasoning to predict precise target pixel coordinates. Ultimately, by activating pre-trained VLM commonsense via explicit CoT and modular skills, this natural-language-guided paradigm effectively bridges 2D-3D modalities. It significantly enhances both localization success and interpretability in ambiguous environments, establishing a robust framework for embodied agents. Please refer to the
supplemental material
for more details.
Table 1
:
Comparison results with SOTA methods on the Val-Unseen dataset for R2R-CE. Our method outperforms other approaches on the same benchmarks, even having fewer parameters.
Method
Observation
R2R-CE
S.RGB
Pano.
Depth
Odo.
NE ↓
OS ↑
SR ↑
SPL ↑
HPN+DN
[
21
]
✓
✓
✓
6.31
40.0
36.0
34.0
VLN BERT
[
18
]
✓
✓
✓
5.74
53.0
44.0
39.0
CMA
[
18
]
✓
✓
✓
6.20
52.0
41.0
36.0
Reborn
[
2
]
✓
✓
✓
5.40
57.0
50.0
46.0
Ego
2
-Map
[
19
]
✓
✓
✓
5.54
56.0
47.0
41.0
DreamWalker
[
42
]
✓
✓
✓
5.53
59.0
49.0
44.0
ETPNav
[
1
]
✓
✓
✓
4.71
65.0
57.0
49.0
Seq2Seq
[
22
]
✓
✓
7.77
37.0
25.0
22.0
RGB-CMA
[
22
]
✓
9.55
10.0
5.0
4.0
AG-CMTP
[
9
]
✓
✓
7.90
39.0
23.0
19.0
R2R-CMTP
[
9
]
✓
✓
7.90
38.0
26.0
22.0
LAW
[
38
]
✓
✓
✓
6.83
44.0
35.0
31.0
CM2
[
15
]
✓
✓
7.02
41.0
34.0
27.0
WS-MGMap
[
10
]
✓
✓
6.28
47.0
38.0
34.0
ETPNav+FF
[
46
]
✓
✓
5.95
55.8
44.9
30.4
AO-Planner
[
8
]
✓
✓
5.55
59.0
47.0
33.0
NaVid-7B
[
61
]
✓
5.47
49.0
37.0
35.0
Uni-NaVid-7B
[
60
]
✓
5.58
53.3
47.0
42.7
NaVILA-7B
[
13
]
✓
5.22
62.5
54.0
49.0
StreamVLN-7B
[
48
]
✓
5.10
64.0
55.7
50.9
NavFoM-7B
[
59
]
✓
5.01
64.9
56.2
51.2
DecoVLN-7B
[
50
]
✓
5.01
63.5
56.3
50.5
JanusVLN-8.2B
[
58
]
✓
4.78
65.2
60.5
56.8
EfficientVLN-4B
[
63
]
✓
4.18
73.7
64.2
55.9
DualVLN-7.1B
[
47
]
✓
4.05
70.7
64.3
58.5
StreamVLN-7B
[
48
]
✓
✓
4.98
64.2
56.9
51.9
InternVLA-N1-8.3B
[
41
]
✓
✓
4.83
63.3
58.2
54.0
AgentVLN-3B
✓
✓
3.88
73.5
67.2
64.7
