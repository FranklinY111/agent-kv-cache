# HAM-VLN: Harnessing Hierarchical Agentic Memory for Zero-Shot Vision-and-Language Navigation

paper_id: semanticscholar:f2c8152d4174ed4f6fb30fed28bd0c01f937f9b8
tier: T2
source_used: html_arxiv
warning: none

## Intro

Vision-and-Language Navigation (VLN) asks a robot to follow a natural-language instruction through an unseen environment and stop at the intended location or object
(
Anderson et al. 2018b
;
Krantz et al. 2020
;
Gu et al. 2022
)
. Multimodal large language models (MLLMs) can provide the robot with agentic reasoning without any training: at each waypoint, the robot uses a model to understand its observation and choose the next action
(
Zhou et al. 2024
)
. However, each model call can reason only over the information presented to it. Over a long trajectory, later decisions need to know where the robot has been, how the instruction has progressed, and which branches have failed. Providing this information without continually expanding the context is the memory bottleneck.
Figure 1:
Prior systems (left) present navigation history through either a
dense semantic map
, whose storage grows with area, or the
raw visual history
, whose context grows with the trajectory. HAM-VLN (right) stores long-term navigation history in a depth-grounded world graph and uses hierarchical agentic memory to determine what remains in context and what is retrieved for each decision.
There are two common representations of navigation history in zero-shot VLN.
Dense semantic maps
store tensors aligned to pixels or voxels
(
Chaplot et al. 2020
)
. Their size grows with the mapped area, and their contents—whether closed-category labels or open-vocabulary features
(
Huang et al. 2023
)
—are built separately from the navigation decision. Instructions such as “the table in the bedroom” or “the hallway toward the kitchen” must then be matched to metric cells.
Raw visual histories
instead append past panoramas to the model context. Important landmarks become buried in other visual details, context grows at every step, and a past dead end is not marked as a branch to avoid. Both make past observations available, but the MLLM does not decide what to retain for later decisions.
HAM-VLN brings agentic memory into the robot’s navigation loop. It keeps observations from the most recent
K
K
waypoints in working memory and stores older experience in a depth-grounded world graph. When the MLLM selects the robot’s high-level action, the same call records place semantics, observed objects, instruction progress, and failure evidence. For each subgoal, a local encoder ranks places by relevance, recency, and salience, and HAM-VLN includes their topological neighbors. This design adapts the memory principles of generative agents
(
Park et al. 2023
)
by linking memory to the robot’s spatial experience and current subgoal.
Our contributions are as follows:
1.
A world graph for robot navigation.
We represent navigation history as a graph of places and objects located using depth, with edges that record topology. The graph grows with the places and objects discovered by the robot rather than with the mapped area, while preserving spatial and semantic information for navigation.
2.
Hierarchical agentic memory.
The MLLM call selects the robot’s action and records semantic state and failure notes. Working, episodic, semantic, and reflection views determine what remains in context, what is retrieved, and how failure evidence is reused, without extra LLM calls for memory maintenance.
3.
Results and memory efficiency.
Without any training, the same configuration reaches
61.0
%
61.0\%
and
52.7
%
52.7\%
success on R2R-CE and RxR-CE, respectively, and
79.7
%
79.7\%
success on HM3D-v2 ObjectNav. On R2R-CE, HAM-VLN improves all four navigation metrics over full raw history while reducing per-episode context by
67
%
67\%
.
Figure 2:
HAM-VLN overview. At each waypoint, System 2 reads the current panorama, the bounded
K
K
-waypoint working memory, and the retrieved graph slice, then emits the navigation action
and
the memory writes (room type, objects, progress, failure notes) in one structured call; System 1 grounds the chosen direction into pixels, and the controller executes. The current subgoal retrieves a task-relevant slice that re-enters the next planning context.

## Method

HAM-VLN equips a zero-shot VLN agent with decision-coupled memory that preserves task-relevant state over long trajectories. Within its dual-process architecture, a world graph records agent-authored state and supports subgoal-conditioned retrieval and grounded backtracking, turning failed exploration into reusable evidence. Figure
2
illustrates how these components interact throughout a navigation episode.
3.1
Dual-Process Architecture
Deploying MLLMs for continuous navigation requires converting high-level semantic decisions into executable actions grounded in the robot’s current visual and geometric state. Inspired by hierarchical VLA
(
Shi et al. 2025a
)
and dual-system VLN
(
Wei et al. 2026a
)
, HAM-VLN adopts a dual-process architecture. A slow, deliberative
System 2
determines where to go and why, while a fast, reactive
System 1
grounds this high-level intent in the current observation by predicting a pixel-space target, which is subsequently converted into executable motion commands. The policy at each step is factorized as
A
t
=
π
robot
​
(
φ
1
​
(
φ
2
​
(
𝒯
,
O
t
,
M
t
)
)
,
D
t
,
P
t
,
𝐊
cam
)
,
A_{t}=\pi_{\mathrm{robot}}\big(\varphi_{1}\big(\varphi_{2}(\mathcal{T},O_{t},M_{t})\big),\,D_{t},P_{t},\mathbf{K}_{\mathrm{cam}}\big),
(1)
where
A
t
∈
𝒜
robot
A_{t}\in\mathcal{A}_{\mathrm{robot}}
denotes the low-level action executed at step
t
t
in the simulator’s executable action space. Here,
𝒯
\mathcal{T}
denotes the navigation instruction,
O
t
O_{t}
the observation at the current waypoint,
M
t
M_{t}
the retrieved memory context,
D
t
D_{t}
the corresponding depth observation,
P
t
P_{t}
the robot’s odometric pose, and
𝐊
cam
\mathbf{K}_{\mathrm{cam}}
the camera intrinsic matrix. In the following, we use the lowercase
a
t
a_{t}
to denote the high-level decision produced by System 2.
System 2: reasoning and planning.
φ
2
\varphi_{2}
is a large MLLM invoked once per waypoint—the pose where the robot stops, looks around, and decides. Reading
𝒯
\mathcal{T}
,
O
t
O_{t}
, and
M
t
M_{t}
, it commits to one discrete decision: a direction to pursue, a backtrack to a previously visited waypoint, or a verified stop. The decision arrives wrapped in a structured JSON record carrying progress analysis and action reasoning.
System 1: fast policy.
Once System 2 commits to a direction, the remaining challenge is to translate this high-level intent into fast perception-to-action execution.
φ
1
\varphi_{1}
is a lightweight grounding-specialized MLLM that observes the selected view along with the planner’s target description and predicts a bounding box for the intended target, without relying on a pretrained waypoint predictor. This design preserves the ability to ground distant semantic cues, such as a hallway opening, which may not correspond to explicit intermediate waypoints. The deterministic controller
π
robot
\pi_{\mathrm{robot}}
then selects a representative pixel within the predicted box, back-projects it into 3D using the depth map and camera intrinsics, and transforms the resulting point into the world frame using the robot’s odometry pose. Finally, it executes a short-horizon trajectory through fast-marching planning over a lightweight local traversability map.
3.2
Hierarchical Agentic Memory
The dual-process architecture separates deliberation from execution, but System 2 still requires navigation history beyond the current observation. HAM-VLN therefore uses hierarchical agentic memory: working memory retains recent frames, while an instruction-progress record and a depth-grounded world graph maintain instruction progress, visitation history, semantic state, and failure evidence. At each decision step, HAM-VLN retrieves a compact graph slice conditioned on the current subgoal.
Memory state.
Formally, at decision waypoint
t
t
, let
W
t
W_{t}
denote the frame stream retained from the most recent
K
K
completed waypoint transitions. We use
L
t
L_{t}
for the ordered instruction-progress record and
G
t
G_{t}
for the long-term world graph accumulated during the episode. The current subgoal
q
t
q_{t}
is derived from
L
t
L_{t}
, and the memory context supplied to System 2 is
M
t
=
W
t
⊕
L
t
⊕
ℛ
⁡
(
G
t
,
q
t
)
,
M_{t}=W_{t}\oplus L_{t}\oplus\mathcal{R}(G_{t},q_{t}),
(2)
where
ℛ
\mathcal{R}
is the query-conditioned read operator defined in Section
3.3
, and
⊕
\oplus
denotes composition into the planning context. The current panorama
O
t
O_{t}
remains immediate perception and is supplied separately. The window size
K
K
therefore defines a
consolidation boundary
: visual history inside
W
t
W_{t}
remains verbatim, whereas older observations can return only through a structured readout of
G
t
G_{t}
.
Sparse grounded world graph.
We represent the persistent state as a typed place–object graph
G
t
=
(
𝒱
t
P
,
𝒱
t
O
,
ℰ
t
P
​
P
,
ℰ
t
P
​
O
)
.
G_{t}=\big(\mathcal{V}^{P}_{t},\mathcal{V}^{O}_{t},\mathcal{E}^{PP}_{t},\mathcal{E}^{PO}_{t}\big).
(3)
Place states are formed by incremental single-link clustering. Each place state in
𝒱
t
P
\mathcal{V}^{P}_{t}
aggregates spatial anchors, agent-authored semantic context, visitation statistics, and optional failure evidence. Each object state in
𝒱
t
O
\mathcal{V}^{O}_{t}
associates a depth-grounded category observation with open-vocabulary descriptions and soft attributes at the place/category level. Place–place edges
ℰ
t
P
​
P
\mathcal{E}^{PP}_{t}
encode navigational connectivity, while place–object edges
ℰ
t
P
​
O
\mathcal{E}^{PO}_{t}
encode semantic containment and its confidence. This representation allocates persistent state only to discovered places and entities while retaining the geometry and topology needed for recall and backtracking.
Decision-coupled updates.
The System 2 call produces a structured decision record
J
t
=
(
a
t
,
w
t
,
r
t
)
J_{t}=(a_{t},w_{t},r_{t})
, where
a
t
a_{t}
is the high-level action,
w
t
w_{t}
contains place semantics, observed objects, and instruction-progress updates, and
r
t
r_{t}
is the action rationale. Let
Γ
⁡
(
O
t
,
D
t
,
P
t
)
\Gamma(O_{t},D_{t},P_{t})
denote the grounded geometric evidence extracted from the current RGB-D observation and pose. The routine task-progress and world-model states evolve jointly as
L
t
+
1
\displaystyle L_{t+1}
=
𝒰
L
​
(
L
t
,
w
t
)
,
\displaystyle=\mathcal{U}_{L}(L_{t},w_{t}),
(4)
G
t
+
1
\displaystyle G_{t+1}
=
𝒰
G
​
(
G
t
,
w
t
,
Γ
⁡
(
O
t
,
D
t
,
P
t
)
)
,
\displaystyle=\mathcal{U}_{G}\!\left(G_{t},w_{t},\Gamma(O_{t},D_{t},P_{t})\right),
where
𝒰
L
\mathcal{U}_{L}
applies progress updates and
𝒰
G
\mathcal{U}_{G}
associates observations with places and objects, fuses repeated evidence, and updates topology. When
a
t
a_{t}
is a backtrack, the event-specific update in Section
3.4
attaches
r
t
r_{t}
as failure evidence. The agent authors
w
t
w_{t}
and
r
t
r_{t}
, while grounding, association, projection, and graph maintenance are automatic operations. Grounding DINO
(
Liu et al. 2024
)
and SAM
(
Kirillov et al. 2023
)
provide open-set detections and masks that are projected through depth and consolidated into place-level object states.
Functional views of hierarchical memory.
HAM-VLN exposes the state in Equation
2
through four functional views (Figure
3
):
•
Working memory
retains recent verbatim frames in
W
t
W_{t}
, while
O
t
O_{t}
supplies immediate perception separately.
•
Episodic memory
reads the visitation trajectory and temporal metadata in
G
t
G_{t}
, supplying recency to retrieval.
•
Semantic memory
reads place–object content and topology in
G
t
G_{t}
, supplying relevance to retrieval.
•
Reflection memory
returns failure evidence attached to retrieved places, conditioning later decisions on previously abandoned branches.
Salience in the retrieval score is an importance term based on landmark and object evidence; reflection is orthogonal to scoring and re-enters context only when its associated place is retrieved.
3.3
Subgoal-Conditioned Memory Retrieval
Subgoal-conditioned place ranking.
At waypoint
t
t
, the first pending item in
L
t
L_{t}
defines the current subgoal
q
t
q_{t}
. A local sentence encoder
(
Xiao et al. 2024
)
embeds
q
t
q_{t}
and the summary of each place state
p
∈
𝒱
t
P
p\in\mathcal{V}^{P}_{t}
. We score each place by
s
t
​
(
p
)
=
α
​
rel
​
(
q
t
,
p
)
+
β
​
rec
t
​
(
p
)
+
γ
​
sal
​
(
p
)
,
s_{t}(p)=\alpha\,\mathrm{rel}(q_{t},p)+\beta\,\mathrm{rec}_{t}(p)+\gamma\,\mathrm{sal}(p),
(5)
where
rel
\mathrm{rel}
is query–place cosine similarity,
rec
t
​
(
p
)
=
ρ
t
−
τ
⁡
(
p
)
\mathrm{rec}_{t}(p)=\rho^{t-\tau(p)}
measures recency from the last visit
τ
⁡
(
p
)
\tau(p)
, and
sal
\mathrm{sal}
combines landmark agreement with object richness. We use
(
α
,
β
,
γ
)
=
(
1.0
,
0.3
,
0.3
)
(\alpha,\beta,\gamma)=(1.0,0.3,0.3)
and a per-waypoint decay
ρ
=
0.85
\rho=0.85
in all experiments. These terms capture task relevance, temporal continuity, and perceptual importance, respectively.
Topology-aware memory readout.
Using a seed budget
K
s
=
3
K_{s}=3
and final place budget
K
p
=
5
K_{p}=5
, the read operator
ℛ
⁡
(
G
t
,
q
t
)
\mathcal{R}(G_{t},q_{t})
retains the
K
s
K_{s}
highest-scoring places as seeds, expands them by one hop, and includes the current-place neighborhood before keeping at most
K
p
K_{p}
places. The resulting place–object subgraph is serialized into
M
t
M_{t}
, including semantic content, relative geometry, topology, and any associated failure evidence.
3.4
Grounded Failure Memory for Backtracking
In partially observable navigation, an abandoned branch is not merely motion to undo; it is negative evidence about the compatibility between the current subgoal and an explored region. HAM-VLN therefore models backtracking as a coupled control–memory transition. When System 2 returns to a previously visited waypoint
b
t
b_{t}
, the abandoned suffix
ℬ
t
\mathcal{B}_{t}
is mapped to its associated place states and the decision rationale
r
t
r_{t}
is stored as grounded failure evidence. The return target remains waypoint-level to preserve executable geometry, while the evidence is place-level so that it can persist across repeated visits.
This evidence is advisory rather than prohibitive: it neither changes
s
t
​
(
p
)
s_{t}(p)
nor blocks a place. It re-enters
M
t
M_{t}
only when
ℛ
⁡
(
G
t
,
q
t
)
\mathcal{R}(G_{t},q_{t})
retrieves the associated region, allowing System 2 to reinterpret the earlier failure under the current subgoal. Backtracking therefore changes both the agent’s pose and the memory state on which subsequent decisions are conditioned, closing the loop from action and failure to grounded write, conditional recall, and revised action.
Algorithm
1
summarizes how control, memory writing, retrieval, and backtracking interact over a navigation episode.
Algorithm 1
One episode of HAM-VLN
0:
Navigation instruction
𝒯
\mathcal{T}
1:
Initialize progress
L
0
L_{0}
from
𝒯
\mathcal{T}
;
G
0
,
W
0
←
∅
G_{0},W_{0}\leftarrow\emptyset
2:
for
each decision waypoint
t
t
do
3:
Receive the current observation
(
O
t
,
D
t
,
P
t
)
(O_{t},D_{t},P_{t})
4:
q
t
←
CurrentSubgoal
​
(
L
t
)
q_{t}\leftarrow\textsc{CurrentSubgoal}(L_{t})
5:
M
t
←
W
t
⊕
L
t
⊕
ℛ
⁡
(
G
t
,
q
t
)
M_{t}\leftarrow W_{t}\oplus L_{t}\oplus\mathcal{R}(G_{t},q_{t})
6:
(
a
t
,
w
t
,
r
t
)
←
φ
2
​
(
𝒯
,
O
t
,
M
t
)
(a_{t},w_{t},r_{t})\leftarrow\varphi_{2}(\mathcal{T},O_{t},M_{t})
7:
L
t
+
1
←
𝒰
L
​
(
L
t
,
w
t
)
L_{t+1}\leftarrow\mathcal{U}_{L}(L_{t},w_{t})
8:
G
t
+
1
←
𝒰
G
​
(
G
t
,
w
t
,
Γ
⁡
(
O
t
,
D
t
,
P
t
)
)
G_{t+1}\leftarrow\mathcal{U}_{G}(G_{t},w_{t},\Gamma(O_{t},D_{t},P_{t}))
9:
if
a
t
=
Stop
a_{t}=\textsc{Stop}
then
10:
return
11:
else
if
a
t
=
Backtrack
​
(
b
t
)
a_{t}=\textsc{Backtrack}(b_{t})
then
12:
ℬ
t
←
\mathcal{B}_{t}\leftarrow
trajectory suffix after
b
t
b_{t}
13:
ℱ
t
←
Places
​
(
ℬ
t
)
∖
{
p
⁡
(
b
t
)
}
\mathcal{F}_{t}\leftarrow\textsc{Places}(\mathcal{B}_{t})\setminus\{p(b_{t})\}
14:
G
t
+
1
←
MarkFailure
​
(
G
t
+
1
,
ℱ
t
,
r
t
)
G_{t+1}\leftarrow\textsc{MarkFailure}(G_{t+1},\mathcal{F}_{t},r_{t})
15:
Return to the stored waypoint anchor
b
t
b_{t}
via
π
robot
\pi_{\mathrm{robot}}
16:
else
17:
g
t
←
φ
1
​
(
a
t
,
O
t
)
g_{t}\leftarrow\varphi_{1}(a_{t},O_{t})
18:
Execute
g
t
g_{t}
via
π
robot
​
(
g
t
,
D
t
,
P
t
,
𝐊
cam
)
\pi_{\mathrm{robot}}(g_{t},D_{t},P_{t},\mathbf{K}_{\mathrm{cam}})
19:
end
if
20:
W
t
+
1
←
UpdateWindow
​
(
W
t
,
O
t
,
K
)
W_{t+1}\leftarrow\textsc{UpdateWindow}(W_{t},O_{t};K)
21:
end
for
