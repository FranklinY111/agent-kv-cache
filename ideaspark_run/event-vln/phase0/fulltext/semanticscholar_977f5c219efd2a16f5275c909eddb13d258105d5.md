# Mem-X: A Memory-Dependent Cross-Episode Benchmark for Vision-and-Language Navigation

paper_id: semanticscholar:977f5c219efd2a16f5275c909eddb13d258105d5
tier: T2
source_used: html_arxiv
warning: none

## Intro

Embodied agents that operate in real environments over long horizons need to
retain and use observations and experience from past tasks
[
1
,
2
]
.
When an agent continuously executes tasks in the same scene, different tasks
usually share the same locations, and historical memory from preceding
episodes can often assist later tasks
[
1
]
.
Cross-episode memory is therefore necessary.
Traditional VLN
benchmarks
[
3
,
4
,
5
,
6
,
7
,
8
]
usually evaluate each episode independently, and an
agent’s historical information is used only within the current task, making it
difficult to exploit the associations across tasks.
Existing cross-episode VLN
benchmarks
[
1
,
9
]
and lifelong navigation
benchmarks already allow agents to retain and use historical information.
However, these benchmarks usually do not make historical memory necessary for
completing later tasks.
Relying only on the spatial relations and actions suggested by the current
instruction, exploration can achieve the same effect.
We therefore consider this task design not tightly coupled with the memory
mechanism, and it cannot truly evaluate an algorithm’s cross-episode memory
ability.
TABLE I:
Comparison with related benchmarks.
Benchmark
Cross-Episode
Memory
Memory-
Dependent
Self-
Localization
R2R
×
\times
×
\times
×
\times
GOAT-Bench
×
\times
×
\times
×
\times
IVLN
✓
\checkmark
×
\times
×
\times
GSA-R2R
✓
\checkmark
×
\times
×
\times
LMEE-Bench
×
\times
✓
\checkmark
×
\times
FindingDory
✓
\checkmark
✓
\checkmark
×
\times
Ours
✓
\boldsymbol{\checkmark}
✓
\boldsymbol{\checkmark}
✓
\boldsymbol{\checkmark}
To address this issue, we construct Mem-X, a cross-episode VLN benchmark for
memory-dependent tasks, as shown in Figure
1
.
Its three levels of increasing difficulty are detailed in
Section
III-A
.
Unlike existing work, we design Mem-X for tightly coupled memory
evaluation.
Through memory recall, in-memory and off-memory localization, episode
indexing, and historical-path reproduction, it forces the agent to use memory
to complete the related tasks.
Table
I
compares Mem-X with existing related
benchmarks.
To provide a reference baseline for Mem-X, we introduce MemBridge, a modular approach that combines semantic scene memory, cross-episode localization, and coarse-to-fine retrieval. MemBridge connects historical observations to current navigation tasks and can be integrated with different VLN agents, providing a practical starting point for studying memory-dependent navigation.
Fig. 1:
Overview of the Mem-X benchmark.
(a) Three memory-dependent levels: In-Trajectory Memory Recall,
In-Memory Localization and Episodic Indexing, and Off-Memory
Relocalization and Route Re-entry.
(b) Mem-X requires historical memory, unlike prior VLN benchmarks;
MemBridge is evaluated with memory-aware metrics.
(c) Memory-task results of four VLN agents with and without MemBridge.
The contributions of this paper are summarized as follows:
•
We introduce Mem-X, a benchmark that makes historical experience an explicit part of VLN task specification through references to previously encountered objects and traversed routes. It comprises 2,071 episodes organized into 710 sessions across 34 scenes, including 1,204 memory-dependent episodes.
•
We establish an evaluation protocol that controls access to cross-episode coordinates and assesses both memory-related capabilities and task completion, revealing navigation failures that endpoint-based metrics alone overlook.
•
We provide MemBridge, a modular reference baseline that enables existing VLN agents to use historical memory across episodes. Experiments with four representative agents demonstrate its effectiveness while highlighting substantial room for improvement on Mem-X.

## Method

III-A
Task Design
Mem-X groups navigation episodes into sessions. Agents accumulate experience during initial tasks and use it in subsequent tasks, whose instructions refer to previously encountered objects or traversed routes.
We design three levels that progressively extend historical-object recall to cross-episode localization and historical-route reproduction. All levels provide drift-free poses derived from simulator ground truth. Level 1 uses a shared coordinate frame across episodes to isolate historical-object recall from cross-episode localization. Levels 2 and 3 instead express poses in episode-local frames obtained by resetting the simulator pose. Transformations between episode frames are withheld, requiring agents to establish spatial correspondence with historical observations.
Level 1: In-Trajectory Memory Recall.
Each session consists of a base episode, Episode 0, followed by 1–4 memory-dependent tasks. These tasks start at the endpoint of the trajectory actually executed in Episode 0 or at a point sampled from its 75%–90% interval. The agent must identify and return to an object referenced through the preceding experience. By placing the start on the historical trajectory and providing a shared coordinate frame, this level focuses on memory construction and target recall while reducing the need for unexplored-region navigation.
Level 2: In-Memory Localization and Episodic Indexing.
Each session contains three episodes with separate local coordinate frames. Episode 0 provides the initial experience. Episode 1 starts 1.0–1.5 m from the start of the Episode 0 reference trajectory and requires the agent to revisit a target from Episode 0 before following a new navigation instruction. Episode 2 starts at the same position as Episode 1 and refers to a target encountered in Episode 1 but not Episode 0. The agent must relate its current observations to the visited region and retrieve the target associated with the relevant episode.
Level 3: Off-Memory Relocalization and Route Re-entry.
Each session contains two base episodes whose reference trajectories share a continuous segment, followed by a memory-dependent episode. All three episodes use separate local coordinate frames. The final episode starts outside historical observation coverage, requiring the agent to explore and establish correspondence with a previously visited region. It must then identify and reproduce a specified sub-path of the shared historical segment before completing the remaining instruction. Specifying a sub-path requires selecting the relevant portion of the historical route, beyond simply returning to a familiar region. This level evaluates off-memory relocalization and ordered historical-route reproduction.
Memory-related instructions refer to past experience without directly describing how to reach the target. Agents must visit the specified targets or follow the required historical routes, but may use any memory representation or navigation method.
III-B
Manual Trajectory Collection
We collect reference trajectories and their corresponding navigation instructions in HM3DSem scenes
[
32
]
using the Habitat simulator
[
33
]
. Collection is organized at the session level so that later tasks can refer to objects and routes encountered in earlier episodes. Collectors first familiarize themselves with the scene, then design the instructions and reference paths according to the level-specific requirements in
Section
III-A
. They manually control the agent to execute each planned route, producing paired instructions and trajectories.
The agent’s forward step size is
0.25
​
m
0.25\,\mathrm{m}
, and each turn is
15
∘
15^{\circ}
.
The agent and the RGB-D sensor are both
1.2
​
m
1.2\,\mathrm{m}
high.
The image resolution is
960
×
720
960\times 720
, with a
90
∘
90^{\circ}
horizontal field
of view.
During collection, we record the complete action sequence, 3D position,
orientation, task start and end points, and the reference path.
These recordings are used for data generation and cleaning in
Section
III-C
.
III-C
Data Generation and Cleaning
Level 1:
For each collected trajectory, we manually annotate visible
and distinctive anchor objects along the route and use them as memory recall
targets for subsequent episodes.
Level 2:
To prevent the agent from directly discovering a target in
the initial observation and bypassing self-localization and memory fusion, the
respective recall targets of Episode 1 and Episode 2 are not visible at their
starting points, and their shortest geodesic distances from the corresponding
starting point are no less than 3.25 m.
Level 3:
We keep Episode 0–1 pairs whose overlapping sub-paths have
bidirectional coverage of at least
95
%
95\%
and bidirectional P95 and ordered
discrete Fréchet distances of at most
1.2
​
m
1.2\,\mathrm{m}
; the
0.6
​
m
0.6\,\mathrm{m}
neighborhoods of this overlap define the shared route.
Episode 2 must follow that route:
95
%
95\%
of its points lie within
0.8
​
m
0.8\,\mathrm{m}
of either memory trajectory, the P95 distance is at most
0.8
​
m
0.8\,\mathrm{m}
, and the maximum deviation is at most
1.2
​
m
1.2\,\mathrm{m}
.
It starts at least
1.0
​
m
1.0\,\mathrm{m}
geodesic from both.
RGB-D replay of the first two episodes further removes starts observed in any
historical frame.
Finally, we manually review all samples and remove those that do not satisfy the
task constraints or contain annotation errors to ensure the accuracy and
reliability of the dataset.
III-D
Data Statistics
As shown in Table
II
, we construct a total of 710
sessions, among which Level 1, Level 2, and Level 3 contain 315, 238, and 157
sessions, respectively. The dataset contains 2,071 VLN trajectories in total,
of which 1,204 are memory-dependent episodes, covering 34 scenes and 110 classes
of memory recall targets.
TABLE II:
Statistics of Mem-X by level.
Level
Episodes
Memory-Dependent Episodes
Avg. path length
Avg. steps
L1
886
571
9.86
±
4.99
9.86\pm 4.99
m
60
L2
714
476
16.52
±
6.00
16.52\pm 6.00
m
99
L3
471
157
20.50
±
5.66
20.50\pm 5.66
m
106
All
2,071
1,204
14.58
±
7.01
14.58\pm 7.01
m
84
III-E
Evaluation Protocol
We establish an evaluation protocol to systematically assess Mem-X.
The protocol controls access to cross-episode coordinates
(Section
III-A
): Level 1 shares a global frame, while
Levels 2 and 3 provide only episode-local poses and withhold inter-episode
transforms, so later tasks cannot be solved from a shared pose.
Following common VLN settings
[
3
,
11
]
, we
report Success Rate (SR) and Success weighted by Path Length (SPL) to measure
task completion.
Because these endpoint-based metrics cannot tell whether the agent used
historical memory, we further propose metrics for memory-related
capabilities, covering target recall, cross-episode localization, constrained
completion, and historical-route reproduction.
Because we cannot accurately measure whether the agent truly found the target
object, we use Memory Recall Rate (MRR) as a coarse measure of memory-target
recall accuracy.
A memory task is recalled if any actual state is within
1
​
m
1\,\mathrm{m}
geodesic of the query target
g
i
g_{i}
:
MRR
=
1
N
​
∑
i
=
1
N
𝕀
⁡
(
min
t
⁡
d
geo
​
(
s
t
,
g
i
)
≤
1
​
m
)
.
\mathrm{MRR}=\frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\!\left(\min_{t}d_{\mathrm{geo}}(s_{t},g_{i})\leq 1\,\mathrm{m}\right).
(1)
For cross-episode localization at Level 2 and Level 3, we use Localization
Success Rate (Loc-SR).
The evaluated set includes Level 2 memory tasks and, at Level 3, both
Episode 1 and the memory episode.
Although Episode 1 is a base task, it still requires localization to align
the current observation with historical memory.
Let the pose estimate of the
i
i
-th evaluated task be
𝐓
i
=
(
𝐩
i
,
θ
i
)
\mathbf{T}_{i}=(\mathbf{p}_{i},\theta_{i})
with Habitat ground-plane
𝐩
=
(
x
,
z
)
\mathbf{p}=(x,z)
in meters.
The translation and heading errors are
E
trans
(
i
)
\displaystyle E_{\mathrm{trans}}^{(i)}
=
(
x
i
−
x
i
gt
)
2
+
(
z
i
−
z
i
gt
)
2
,
\displaystyle=\sqrt{(x_{i}-x_{i}^{\mathrm{gt}})^{2}+(z_{i}-z_{i}^{\mathrm{gt}})^{2}},
(2)
E
rot
(
i
)
\displaystyle E_{\mathrm{rot}}^{(i)}
=
|
wrap
⁡
(
θ
i
−
θ
i
gt
)
|
,
\displaystyle=\bigl|\operatorname{wrap}(\theta_{i}-\theta_{i}^{\mathrm{gt}})\bigr|,
where
wrap
⁡
(
Δ
​
θ
)
=
(
(
Δ
​
θ
+
π
)
mod
2
​
π
)
−
π
\operatorname{wrap}(\Delta\theta)=\bigl((\Delta\theta+\pi)\bmod 2\pi\bigr)-\pi
and
E
rot
∈
[
0
,
π
]
E_{\mathrm{rot}}\in[0,\pi]
, i.e.,
[
0
∘
,
180
∘
]
[0^{\circ},180^{\circ}]
.
Tasks without a pose estimate are treated as localization failures.
With threshold
0.25
​
m
0.25\,\mathrm{m}
/
10
∘
10^{\circ}
,
Loc
​
-
​
SR
=
1
N
​
∑
i
=
1
N
𝕀
⁡
(
E
trans
(
i
)
≤
0.25
​
m
∧
E
rot
(
i
)
≤
10
∘
)
.
\mathrm{Loc\text{-}SR}=\frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\!\left(E_{\mathrm{trans}}^{(i)}\leq 0.25\,\mathrm{m}\wedge E_{\mathrm{rot}}^{(i)}\leq 10^{\circ}\right).
(3)
Mean errors are computed only on tasks that produce a pose estimate,
ℒ
\mathcal{L}
:
E
¯
trans
=
1
|
ℒ
|
​
∑
i
∈
ℒ
E
trans
(
i
)
\bar{E}_{\mathrm{trans}}=\frac{1}{|\mathcal{L}|}\sum_{i\in\mathcal{L}}E_{\mathrm{trans}}^{(i)}
and
E
¯
rot
=
1
|
ℒ
|
​
∑
i
∈
ℒ
E
rot
(
i
)
\bar{E}_{\mathrm{rot}}=\frac{1}{|\mathcal{L}|}\sum_{i\in\mathcal{L}}E_{\mathrm{rot}}^{(i)}
.
Memory tasks at Level 2 and Level 3 require the agent to first recall the
specified memory and then reach the final goal.
We therefore define Constrained Success Rate (C-SR) and Constrained SPL
(C-SPL):
C
​
-
​
SR
=
1
N
​
∑
i
=
1
N
C
i
,
C
​
-
​
SPL
=
1
N
​
∑
i
=
1
N
C
i
​
L
i
C
max
⁡
(
L
i
C
,
P
i
)
.
\mathrm{C\text{-}SR}=\frac{1}{N}\sum_{i=1}^{N}C_{i},\qquad\mathrm{C\text{-}SPL}=\frac{1}{N}\sum_{i=1}^{N}C_{i}\frac{L_{i}^{C}}{\max(L_{i}^{C},P_{i})}.
(4)
Here
C
i
=
1
C_{i}=1
if the agent reaches the specified memory anchors in order and
finally completes the task, and
0
0
otherwise;
P
i
P_{i}
is the actual path length,
and
L
i
C
L_{i}^{C}
is the shortest path length that satisfies the constraint.
Level 3 further requires the agent to reproduce a historical overlapping
route, not only to reach the referenced region.
Following the standard nDTW definition
[
34
]
,
nDTW
⁡
(
τ
,
τ
∗
)
\displaystyle\mathrm{nDTW}(\tau,\tau^{*})
=
exp
⁡
(
−
DTW
⁡
(
τ
,
τ
∗
)
|
τ
∗
|
​
d
th
)
,
\displaystyle=\exp\!\left(-\frac{\mathrm{DTW}(\tau,\tau^{*})}{|\tau^{*}|\,d_{\mathrm{th}}}\right),
(5)
ST
​
-
​
nDTW
\displaystyle\mathrm{ST\text{-}nDTW}
=
1
N
​
∑
i
=
1
N
max
k
⁡
nDTW
⁡
(
τ
i
rev
,
τ
i
,
k
ov
)
,
\displaystyle=\frac{1}{N}\sum_{i=1}^{N}\max_{k}\mathrm{nDTW}\!\left(\tau_{i}^{\mathrm{rev}},\tau_{i,k}^{\mathrm{ov}}\right),
where
τ
\tau
is the query path,
τ
∗
\tau^{*}
is the reference path,
DTW
\mathrm{DTW}
is the dynamic time warping distance, and
d
th
d_{\mathrm{th}}
is
the success-distance threshold.
ST-nDTW is the mean, over Level 3 memory tasks, of the maximum nDTW between
the revisit segment
τ
i
rev
\tau_{i}^{\mathrm{rev}}
and the GT overlapping
sub-trajectories
τ
i
,
k
ov
\tau_{i,k}^{\mathrm{ov}}
of the preceding base episodes.
It measures whether the agent completes the revisit along at least one
historically overlapping route.
