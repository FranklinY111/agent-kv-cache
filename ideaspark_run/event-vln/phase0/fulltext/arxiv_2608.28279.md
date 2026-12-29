# STEGNav: Spatio-Temporal Event Graph Reasoning for Multimodal Lifelong Object Navigation

paper_id: arxiv:2608.28279
tier: H
source_used: html_arxiv
warning: none

## Intro

Embodied navigation requires an agent to understand a target, explore an unseen environment, and reach the target location
(
Savva et al. 2019
;
Batra et al. 2020
)
. Recent advances in Vision Language Models (VLMs) enable zero-shot navigation toward open-vocabulary targets without task-specific training
(
Yokoyama et al. 2024a
;
Majumdar et al. 2022
;
Yu et al. 2023
;
Cai et al. 2024
;
Zhao et al. 2023
;
Li et al. 2026
;
Zhang et al. 2024
)
. Meanwhile, navigation tasks are evolving from isolated single-target search to multimodal lifelong navigation, where an agent must sequentially complete multiple subtasks specified by object categories, language descriptions, or reference images
(
Khanna et al. 2024
;
Busch et al. 2025
)
. This setting requires the agent not only to interpret queries from different modalities, but also to continually explore the environment and reuse knowledge accumulated across subtasks
(
Niu et al. 2026
;
Hu et al. 2026
)
.
Scene graphs provide a natural representation for lifelong navigation by organizing observed objects and their semantic relations into a graph structure
(
Gu et al. 2024
;
Wu et al. 2021
;
Yin et al. 2024
)
. Recent methods further incorporate multimodal observations and persistent memory into scene graphs to support open-vocabulary reasoning and long-horizon navigation
(
Ge et al. 2026
;
Huang et al. 2026b
)
. However, existing scene graphs are primarily
state-centric
and exhibit three major limitations: (1) they describe the objects currently present in the environment but do not explicitly distinguish among individual instances; (2) they fail to represent how the agent reached its current state or the potential spatial information associated with target states; and (3) they cannot effectively use prior decision experience to improve subsequent navigation. In contrast, multimodal lifelong navigation is inherently
event-driven
, as each navigation decision changes both the agent’s spatial knowledge and the historical experience available for future navigation.
To address these limitations, we propose
S
patio-
T
emporal
E
vent
G
raph
N
avigation (
STEGNav
), a training-free framework for multimodal lifelong navigation. STEGNav extends a conventional scene graph along complementary spatial and temporal axes, transforming it into a
spatio-temporal event graph
. As illustrated in Fig.
1
, the spatial axis constructs a query-conditioned, multi-layer semantic–navigational graph. Query-conditioned instance grounding associates the current query with individual scene instances, enabling the agent to distinguish different objects within the same category. Building upon this grounding, occupancy-aware frontier grounding integrates semantic objects, exploration frontiers, reachability, path costs, and exploration utility into a unified graph structure. The navigation VLM can therefore directly select either a target-instance node or an exploration-frontier node from the same structured representation.
The temporal axis introduces trajectory-aware dual-window memory to organize navigation experience at two timescales. The short-term window records recent high-level decisions, executed trajectories, traversed regions, and visited frontiers, allowing the VLM to identify repeated navigation patterns. The long-term window retains only verified outcomes from previous subtasks and reconnects them to the evolving scene graph. By combining the two windows, the navigation policy can jointly leverage query-relevant instances, the current navigation state, recent trajectories, and cross-subtask experience within a unified representation.
We evaluate STEGNav on GOAT-Bench for multimodal lifelong navigation and on HM3D for category-level ObjectNav generalization. On the GOAT-Bench Val-Unseen split, STEGNav achieves an SR of
66.3
%
66.3\%
and an SPL of
39.7
39.7
, improving SR by
3.9
3.9
percentage points over the strongest competing method. On HM3Dv1 and HM3Dv2, STEGNav achieves SR of
64.0
%
64.0\%
and
69.4
%
69.4\%
, respectively. Error analysis further shows that STEGNav reduces the total number of failures by
34.1
%
34.1\%
, including reductions of
53.8
%
53.8\%
in instance confusion and
40.0
%
40.0\%
in inefficient exploration.
Our main contributions are summarized as follows:
•
We propose STEGNav, a training-free multimodal lifelong navigation framework that transforms a state-centric scene graph into an event-driven spatio-temporal representation.
•
We develop a spatial axis that unifies query-conditioned instance grounding with occupancy-aware semantic–frontier relations, together with a temporal axis that organizes recent navigation trajectories and verified cross-subtask outcomes through dual-window memory.
•
We conduct extensive experiments on GOAT-Bench and HM3D. The results demonstrate that STEGNav improves the reliability of multimodal navigation and generalizes effectively to ObjectNav, while ablation studies and error analysis further validate the effectiveness of the proposed spatial and temporal components.

## Method

Method Overview
For the current subtask
q
k
q_{k}
, we first construct a query event
u
k
=
(
q
k
,
c
k
,
m
k
)
u_{k}=(q_{k},c_{k},m_{k})
. The spatial axis builds a query-conditioned semantic–navigational graph
𝒢
k
,
t
spa
\mathcal{G}_{k,t}^{\mathrm{spa}}
that jointly represents semantic instances, their navigation relations, and exploration gains. The temporal axis maintains recently executed decisions and their trajectories in a short-term window
ℳ
k
,
t
st
\mathcal{M}_{k,t}^{\mathrm{st}}
, while retaining verified navigation outcomes from previous subtasks in a long-term window
ℳ
k
lt
\mathcal{M}_{k}^{\mathrm{lt}}
.
Together, these components form the spatio-temporal event graph
𝒱
k
,
t
ℋ
\displaystyle\mathcal{V}_{k,t}^{\mathcal{H}}
=
𝒱
k
,
t
spa
∪
ℳ
k
,
t
st
∪
ℳ
k
lt
,
\displaystyle=\mathcal{V}_{k,t}^{\mathrm{spa}}\cup\mathcal{M}_{k,t}^{\mathrm{st}}\cup\mathcal{M}_{k}^{\mathrm{lt}},
(3)
ℰ
k
,
t
ℋ
\displaystyle\mathcal{E}_{k,t}^{\mathcal{H}}
=
ℰ
k
,
t
spa
∪
ℰ
k
,
t
st
∪
ℰ
k
,
t
lt
,
\displaystyle=\mathcal{E}_{k,t}^{\mathrm{spa}}\cup\mathcal{E}_{k,t}^{\mathrm{st}}\cup\mathcal{E}_{k,t}^{\mathrm{lt}},
ℋ
k
,
t
\displaystyle\mathcal{H}_{k,t}
=
(
𝒱
k
,
t
ℋ
,
ℰ
k
,
t
ℋ
)
.
\displaystyle=\left(\mathcal{V}_{k,t}^{\mathcal{H}},\mathcal{E}_{k,t}^{\mathcal{H}}\right).
The resulting graph provides a unified representation of target semantics, traversability, exploration utility, recent navigation trajectories, and verified navigation history. The framework is illustrated in Fig.
2
.
Spatial Axis: Multi-Layer Semantic–Navigational Graph
Query-Conditioned Instance Grounding.
We first apply the category prefilter
P
P
to preserve all scene nodes semantically related to the target category. A VLM-based instance grounding module
Φ
inst
\Phi_{\mathrm{inst}}
then evaluates each retained node using the current query, its visual representation, and its spatial context:
(
r
k
t
​
(
i
)
,
d
k
t
​
(
i
)
)
=
Φ
inst
​
(
q
k
,
v
i
t
)
,
v
i
t
∈
𝒱
k
,
t
pre
,
\left(r_{k}^{t}(i),d_{k}^{t}(i)\right)=\Phi_{\mathrm{inst}}\left(q_{k},v_{i}^{t}\right),\qquad v_{i}^{t}\in\mathcal{V}_{k,t}^{\mathrm{pre}},
(4)
where
r
k
t
​
(
i
)
r_{k}^{t}(i)
denotes the query–instance relevance and
d
k
t
​
(
i
)
d_{k}^{t}(i)
denotes a query-conditioned language description of instance
i
i
.
For an image query, the grounding module evaluates the visual correspondence between the reference image and the stored appearance
I
i
t
I_{i}^{t}
of each instance. For a language query, it grounds the target attributes to the appearance, room, and spatial context of each instance. For a category-level object query, no instance-level pruning is performed. For image and language queries, we retain the top-
N
N
most relevant instances and construct query–instance edges carrying
(
r
k
t
​
(
i
)
,
d
k
t
​
(
i
)
,
I
i
t
)
\left(r_{k}^{t}(i),d_{k}^{t}(i),I_{i}^{t}\right)
(5)
as their attributes. The complete object nodes remain persistently stored in
𝒢
t
\mathcal{G}_{t}
, while only compact query-relevant information is exposed to the navigation VLM.
Occupancy-Aware Frontier Grounding.
We augment the spatial representation of semantic instances with navigation information derived from the occupancy map. Adjacent frontier cells are first grouped into frontier regions, with each region represented by a frontier node
g
r
t
g_{r}^{t}
. Each frontier node stores its spatial center, reachable path distance, estimated exploration gain, and recent visitation state.
Each reachable frontier is connected to nearby semantic nodes located within the same traversable region. The resulting frontier–semantic edges describe the local semantic context into which the frontier leads. The occupancy map further establishes navigation edges from the current agent node to both object and frontier nodes. Each navigation edge records the reachability and geodesic path cost of the corresponding target. Consequently, a semantic object node represents not only category- and instance-level information, but also its current navigation status.
Let
𝒱
k
,
t
sem
\mathcal{V}_{k,t}^{\mathrm{sem}}
contain the currently grounded target instances, the instances recalled along the temporal axis, and the compact semantic anchors required to contextualize the exploration frontiers. The resulting spatial graph is defined as
𝒢
k
,
t
spa
\displaystyle\mathcal{G}_{k,t}^{\mathrm{spa}}
=
(
𝒱
k
,
t
spa
,
ℰ
k
,
t
spa
)
,
\displaystyle=\left(\mathcal{V}_{k,t}^{\mathrm{spa}},\mathcal{E}_{k,t}^{\mathrm{spa}}\right),
(6)
𝒱
k
,
t
spa
\displaystyle\mathcal{V}_{k,t}^{\mathrm{spa}}
=
{
u
k
,
v
t
agent
}
∪
𝒱
k
,
t
sem
∪
𝒱
t
fr
,
\displaystyle=\{u_{k},v_{t}^{\mathrm{agent}}\}\cup\mathcal{V}_{k,t}^{\mathrm{sem}}\cup\mathcal{V}_{t}^{\mathrm{fr}},
ℰ
k
,
t
spa
\displaystyle\mathcal{E}_{k,t}^{\mathrm{spa}}
=
ℰ
k
,
t
sem
∪
ℰ
k
,
t
qry
∪
ℰ
k
,
t
nav
.
\displaystyle=\mathcal{E}_{k,t}^{\mathrm{sem}}\cup\mathcal{E}_{k,t}^{\mathrm{qry}}\cup\mathcal{E}_{k,t}^{\mathrm{nav}}.
Here,
ℰ
k
,
t
sem
\mathcal{E}_{k,t}^{\mathrm{sem}}
contains the semantic and spatial relations inherited from the scene graph,
ℰ
k
,
t
qry
\mathcal{E}_{k,t}^{\mathrm{qry}}
connects the query event to the grounded target instances, and
ℰ
k
,
t
nav
\mathcal{E}_{k,t}^{\mathrm{nav}}
represents occupancy-derived reachability, path costs, and frontier connections. Candidate objects and exploration frontiers are thus represented within the same graph structure rather than being provided to the VLM as separate inputs.
Temporal Axis: Trajectory-Aware Dual-Window Memory
The temporal axis jointly maintains the recent navigation process within the current subtask and navigation outcomes retained across subtasks.
Short-Term Decision-Trajectory Window.
After each high-level decision is executed, we append a short-term event containing the selected object or frontier node, the executed trajectory segment, the traversed semantic regions, the path length, and the execution outcome. Object-directed decisions reference persistent scene-node identifiers, whereas frontier-directed decisions retain their corresponding semantic anchors and spatial regions.
Rather than storing the complete sequence of low-level poses, each trajectory segment is compactly represented by its start and end states, traversed graph nodes, and occupancy coverage. Consecutive events are connected by temporal edges, and each event is linked to the object or frontier node that triggered the corresponding trajectory. The stored trajectories are subsequently projected onto the current spatial graph to update frontier visitation states and identify previously traversed regions. This representation explicitly exposes repeated paths and explored frontiers to the VLM without imposing a hard exploration constraint.
The short-term window retains the latest
W
st
W_{\mathrm{st}}
executed high-level decisions together with their corresponding trajectories. Repeated decisions involving the same object or spatial region remain as distinct events, thereby preserving the actual navigation sequence. The short-term window is cleared when the current subtask terminates.
Long-Term Task-Event Window.
The long-term window stores outcomes that receive positive VLM verification. After navigating toward instance
i
k
∗
i_{k}^{*}
, the outcome is verified by
w
k
=
[
i
k
term
=
i
k
∗
∧
o
k
=
+
∧
d
k
≤
δ
]
,
w_{k}=\mathbf{1}\!\left[i_{k}^{\mathrm{term}}=i_{k}^{*}\land o_{k}=+\land d_{k}\leq\delta\right],
(7)
where
i
k
term
i_{k}^{\mathrm{term}}
denotes the instance associated with the terminal observation,
o
k
∈
{
+
,
−
}
o_{k}\in\{+,-\}
is the VLM judgment based on the query and terminal visual evidence, and
d
k
d_{k}
is the distance from the terminal agent pose to the selected node. No simulator ground truth is used during verification.
When
w
k
=
1
w_{k}=1
, the outcome is stored as an event anchor
a
k
a_{k}
, containing the reached instance identifier, target category, query modality, historical query, terminal appearance feature, and room label, without fixed coordinates. We set
W
lt
=
8
W_{\mathrm{lt}}=8
. These anchors serve only as recall cues and are re-associated with the current scene graph rather than treated as ground-truth targets.
Short-term object events are reconnected through persistent scene-node identifiers. For a long-term anchor
a
a
, an exact identifier match is accepted directly. If the identifier is unavailable because of graph merging or node re-instantiation, we compute
ρ
t
​
(
i
,
a
)
=
⟨
𝒇
¯
i
t
,
𝒇
¯
a
⟩
.
\rho_{t}(i,a)=\left\langle\bar{\bm{f}}_{i}^{t},\bar{\bm{f}}_{a}\right\rangle.
(8)
The association is accepted when
ρ
t
​
(
i
,
a
)
≥
γ
hi
\rho_{t}(i,a)\geq\gamma_{\mathrm{hi}}
and the available room labels are consistent, and rejected when
ρ
t
​
(
i
,
a
)
≤
γ
lo
\rho_{t}(i,a)\leq\gamma_{\mathrm{lo}}
. Ambiguous cases are resolved by a lightweight VLM verifier.
Spatio-Temporal Event-Graph Navigation
At each decision step, the currently grounded instances are combined with the scene nodes referenced by the two temporal windows. Temporally recalled nodes are re-grounded using the latest scene graph and occupancy map, ensuring that their appearance, position, and traversability reflect the current state. Short-term trajectory events are then connected to the current semantic and frontier nodes through persistent identifiers, semantic anchors, and spatial overlap, producing the current trajectory context
𝒵
t
\mathcal{Z}_{t}
.
After these connections are established, the updated event graph is serialized as
𝒉
k
,
t
evt
\displaystyle\bm{h}_{k,t}^{\mathrm{evt}}
=
Ser
⁡
(
ℋ
~
k
,
t
)
,
\displaystyle=\operatorname{Ser}\!\left(\widetilde{\mathcal{H}}_{k,t}\right),
(9)
y
k
,
t
\displaystyle y_{k,t}
=
π
VLM
​
(
q
k
,
𝒉
k
,
t
evt
)
.
\displaystyle=\pi_{\mathrm{VLM}}\!\left(q_{k},\bm{h}_{k,t}^{\mathrm{evt}}\right).
Unlike the baseline in Eq. (
2
), exploration frontiers are directly incorporated into
ℋ
~
k
,
t
\widetilde{\mathcal{H}}_{k,t}
rather than being provided as an independent list. The serialized graph exposes query-conditioned instance descriptions, relevance scores, current reachability, frontier exploration utility, recent decision trajectories, and verified historical outcomes to the VLM.
The navigation VLM directly selects either a target-instance node or an exploration-frontier node. When an object node is selected, the agent navigates toward its current center. When a frontier node is selected, the agent follows the corresponding occupancy-derived path. After either decision, the executed trajectory and its outcome are appended to the short-term window. A verified object-navigation success additionally produces a long-term event anchor.
Algorithm
1
summarizes the complete navigation policy.
Algorithm 1
Trajectory-Aware Spatio-Temporal Event-Graph Navigation
1:
Query
q
k
q_{k}
, scene graph
𝒢
t
\mathcal{G}_{t}
,
occupancy map
𝐎
t
occ
\mathbf{O}_{t}^{\mathrm{occ}}
,
long-term memory
ℳ
k
lt
\mathcal{M}_{k}^{\mathrm{lt}}
2:
Updated long-term memory
ℳ
k
+
1
lt
\mathcal{M}_{k+1}^{\mathrm{lt}}
3:
u
k
←
(
q
k
,
c
k
,
m
k
)
u_{k}\leftarrow(q_{k},c_{k},m_{k})
4:
ℳ
st
←
∅
\mathcal{M}^{\mathrm{st}}\leftarrow\varnothing
5:
ℳ
k
+
1
lt
←
ℳ
k
lt
\mathcal{M}_{k+1}^{\mathrm{lt}}\leftarrow\mathcal{M}_{k}^{\mathrm{lt}}
6:
while
q
k
q_{k}
is active and the step budget remains
do
7:
𝒱
pre
←
P
⁡
(
c
k
,
𝒢
t
)
\mathcal{V}^{\mathrm{pre}}\leftarrow P(c_{k},\mathcal{G}_{t})
8:
(
ℛ
st
,
ℛ
lt
,
𝒵
t
)
←
TemporalLink
⁡
(
ℳ
st
,
ℳ
k
lt
,
𝒢
t
)
(\mathcal{R}^{\mathrm{st}},\mathcal{R}^{\mathrm{lt}},\mathcal{Z}_{t})\leftarrow\operatorname{TemporalLink}(\mathcal{M}^{\mathrm{st}},\mathcal{M}_{k}^{\mathrm{lt}},\mathcal{G}_{t})
9:
𝒱
tar
←
InstanceGround
⁡
(
q
k
,
𝒱
pre
,
ℛ
st
,
ℛ
lt
)
\mathcal{V}^{\mathrm{tar}}\leftarrow\operatorname{InstanceGround}(q_{k},\mathcal{V}^{\mathrm{pre}},\mathcal{R}^{\mathrm{st}},\mathcal{R}^{\mathrm{lt}})
10:
ℱ
t
←
Frontier
⁡
(
𝐎
t
occ
)
\mathcal{F}_{t}\leftarrow\operatorname{Frontier}(\mathbf{O}_{t}^{\mathrm{occ}})
11:
𝒢
spa
←
SpatialGraph
⁡
(
u
k
,
𝒱
tar
,
𝒢
t
,
ℱ
t
,
𝐎
t
occ
,
𝒵
t
)
\mathcal{G}^{\mathrm{spa}}\leftarrow\operatorname{SpatialGraph}(u_{k},\mathcal{V}^{\mathrm{tar}},\mathcal{G}_{t},\mathcal{F}_{t},\mathbf{O}_{t}^{\mathrm{occ}},\mathcal{Z}_{t})
12:
ℋ
~
←
EventGraph
⁡
(
𝒢
spa
,
ℳ
st
,
ℳ
k
lt
)
\widetilde{\mathcal{H}}\leftarrow\operatorname{EventGraph}(\mathcal{G}^{\mathrm{spa}},\mathcal{M}^{\mathrm{st}},\mathcal{M}_{k}^{\mathrm{lt}})
13:
y
←
VLMSelect
⁡
(
q
k
,
ℋ
~
)
y\leftarrow\operatorname{VLMSelect}(q_{k},\widetilde{\mathcal{H}})
14:
if
y
y
is an object node
then
15:
i
k
∗
←
NodeID
⁡
(
y
)
i_{k}^{*}\leftarrow\operatorname{NodeID}(y)
16:
(
o
k
,
d
k
,
i
k
term
,
ξ
t
)
←
Navigate
⁡
(
𝒑
i
k
∗
t
)
(o_{k},d_{k},i_{k}^{\mathrm{term}},\xi_{t})\leftarrow\operatorname{Navigate}(\bm{p}_{i_{k}^{*}}^{t})
17:
Update
𝒢
t
\mathcal{G}_{t}
and
𝐎
t
occ
\mathbf{O}_{t}^{\mathrm{occ}}
18:
Compute
w
k
w_{k}
using
Eq. (
7
)
19:
else
20:
(
o
k
,
ξ
t
)
←
Explore
⁡
(
y
)
(o_{k},\xi_{t})\leftarrow\operatorname{Explore}(y)
21:
Update
𝒢
t
\mathcal{G}_{t}
and
𝐎
t
occ
\mathbf{O}_{t}^{\mathrm{occ}}
22:
w
k
←
0
w_{k}\leftarrow 0
23:
end
if
24:
e
t
st
←
DecisionEvent
⁡
(
y
,
ξ
t
,
o
k
,
𝒢
spa
)
e_{t}^{\mathrm{st}}\leftarrow\operatorname{DecisionEvent}(y,\xi_{t},o_{k},\mathcal{G}^{\mathrm{spa}})
25:
ℳ
st
←
AppendShort
⁡
(
ℳ
st
,
e
t
st
)
\mathcal{M}^{\mathrm{st}}\leftarrow\operatorname{AppendShort}(\mathcal{M}^{\mathrm{st}},e_{t}^{\mathrm{st}})
26:
if
w
k
=
1
w_{k}=1
then
27:
Construct the long-term event anchor
a
k
a_{k}
28:
ℳ
k
+
1
lt
←
UpdateLong
⁡
(
ℳ
k
lt
,
a
k
)
\mathcal{M}_{k+1}^{\mathrm{lt}}\leftarrow\operatorname{UpdateLong}(\mathcal{M}_{k}^{\mathrm{lt}},a_{k})
29:
break
30:
end
if
31:
end
while
32:
Clear
ℳ
st
\mathcal{M}^{\mathrm{st}}
