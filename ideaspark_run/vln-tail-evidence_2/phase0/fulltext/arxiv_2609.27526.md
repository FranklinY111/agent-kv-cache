# NavProbe: Evidence-Grounded Reasoning with Active Memory Retrieval for Zero-Shot Navigation

paper_id: arxiv:2609.27526
tier: H
source_used: html_arxiv
warning: none

## Intro

Pretrained vision-language models enable zero-shot navigation from route
instructions or object goals
[
1
,
2
,
3
,
4
]
.
Beyond selecting executable movements
[
5
]
, an agent must continually
assess which intermediate objectives remain relevant and what has already
been accomplished.
In vision-and-language navigation (VLN), a turn made before the intended
landmark may be incorrectly marked complete.
In object-goal navigation (ObjectNav), a misidentified room may lead the agent
to pursue an unproductive search.
Correcting either decision requires a revisable task state and evidence that
may no longer be visible.
Access to navigation history presents a fundamental challenge for VLM reasoning. Retaining the full visual history preserves potentially useful evidence, but causes the context to accumulate redundant, stale, and currently irrelevant observations. Such extraneous information can interfere with multimodal reasoning,
as VLMs remain susceptible to contextual distractions and may incorporate
irrelevant visual cues as evidence
[
6
]
.
Compact memories reduce this burden, but may discard visual details
needed by later decisions or preserve earlier interpretations in place
of the underlying evidence
[
7
]
. Retrieval provides a middle ground by selectively exposing historical observations when they become relevant, as explored by ReMEmbR
[
8
]
and AgenticNav
[
9
]
. We focus on using such retrieved evidence to reconsider which objectives should be pursued, revised, or resolved during navigation.
We introduce NavProbe, a hierarchical VLM agent that couples a dynamic subgoal agenda with graph-structured episodic memory. Instruction clauses initialize the agenda in VLN, while intermediate search objectives are constructed online in ObjectNav. The episodic memory stores visual and geometric records of visited places, transitions, and landmarks. Compact entity summaries index these records, providing routine context and access to original evidence when needed.
NavProbe follows a
formulate–probe–verify–act
cycle.
A task executive assesses the dynamic agenda using the current observation, task state,
and memory index.
Unresolved questions trigger targeted retrieval, whose conclusions can generate
new subgoals, revise priorities, or reopen previously resolved objectives.
Reusable conclusions are fed back to update entity knowledge.
A skill policy combines the revised task state and retrieval conclusions with
the current observation to select a parameterized navigation action.
Execution extends episodic memory for subsequent decisions.
Our contributions are:
•
We introduce evidence-grounded task-state reasoning that uses active retrieval to generate, revise, and resolve navigation subgoals.
•
We develop graph-structured episodic memory with a compact index of entity knowledge linked to retrievable visual and geometric records, together with consolidation of reusable retrieval-derived conclusions for subsequent decisions.
•
We evaluate NavProbe on R2R-CE and RxR-CE, where it achieves the highest SR among the compared zero-shot methods. Ablations and retrieval analysis examine the contributions of task-state memory, active retrieval, and knowledge consolidation, while ObjectNav and real-robot experiments assess the framework beyond the main VLN setting.

## Method

Fig. 1:
NavProbe’s formulate–probe–verify–act cycle.
The task executive maintains a dynamic subgoal agenda using the current
observation, task-state memory, and compact episodic-memory index.
It retrieves historical evidence when needed to generate, revise, or resolve
subgoals, and consolidates reusable conclusions into entity knowledge.
The skill policy combines the updated task state and retrieval conclusions
with the current observation to select a parameterized navigation action.
Geometric routines execute the action, producing observations and trajectories
for subsequent decisions.
III-A
NavProbe Overview
Given a task goal
g
g
, expressed as a navigation instruction or an object
target, NavProbe maintains intermediate objectives and selects actions until
termination.
A hierarchical VLM agent operates through two role-specialized modules:
a
task executive
for subgoal management and evidence retrieval, and a
skill policy
for action selection.
The modules use separate prompts and contexts.
Memory queries and task-state updates operate within a decision step;
navigation actions connect the agent to the environment.
The decision cycle follows
formulate–probe–verify–act
.
At step
t
t
, the executive reads the current observation
O
t
O_{t}
, dynamic task
state
𝒯
t
\mathcal{T}_{t}
, and compressed memory index
ℐ
t
\mathcal{I}_{t}
.
It formulates relevant subgoals, assesses progress toward existing ones, and
identifies questions that need further evidence.
When needed, it queries historical records, interprets them and uses the conclusion to revise the agenda, repeating this reasoning loop without moving the robot.
When no further retrieval is requested or the budget is exhausted, it passes
the updated task state and evidence conclusions to the skill policy.
The policy selects a navigation action using this output and the current
observation.
Execution extends episodic memory with new observations and trajectories,
while consolidation preserves reusable evidence conclusions in the index.
III-B
Hierarchical Navigation Memory
NavProbe distinguishes three roles for memory: the dynamic state of the task,
persistent episodic records of navigation, and compact entity knowledge that
indexes those records.
The executive routinely reads the task state and index; historical images
enter its context only when explicitly retrieved.
III-B
1
Task State and Dynamic Subgoal Management
Task-state memory represents the agent’s current intermediate objectives and
the outcomes of earlier decisions:
𝒯
t
=
(
𝒜
t
,
ℋ
t
)
,
𝒜
t
=
[
g
1
,
t
,
…
,
g
K
t
,
t
]
,
\mathcal{T}_{t}=(\mathcal{A}_{t},\mathcal{H}_{t}),\qquad\mathcal{A}_{t}=[g_{1,t},\ldots,g_{K_{t},t}],
(1)
where
𝒜
t
\mathcal{A}_{t}
is the subgoal agenda and
ℋ
t
\mathcal{H}_{t}
is execution
history.
Both the content and size
K
t
K_{t}
of the agenda can change during navigation.
Each entry
g
i
,
t
g_{i,t}
contains a natural-language objective, its execution
status, and a set of verification predicates
C
i
,
t
C_{i,t}
.
The executive can introduce new subgoals, refine their descriptions,
reprioritize their pursuit, or remove objectives that are satisfied or no
longer useful.
Agenda updates remain grounded in the original task goal and any ordering
constraints specified by the instruction.
For VLN, explicit instruction clauses provide initial subgoals that can be
refined as the environment is observed.
For ObjectNav, the target specifies the task goal, while the executive
constructs intermediate search objectives online, such as exploring a likely
room, inspecting a candidate region, or revisiting an earlier observation.
Thus, a search objective can be completed without the overall task being
complete: inspecting a countertop may establish that the target is absent
and motivate searching elsewhere.
A verification predicate pairs an evidence-checkable proposition with a
confirmed
or
unconfirmed
status.
Predicates capture observations and relations relevant to pursuing or resolving
a subgoal, such as whether the referenced landmark has been identified.
These predicate sets are initially empty and can be extended or revised as evidence
accumulates.
Subgoal resolution is assessed against the full objective and available evidence.
History records previously pursued subgoals and their outcomes, including
completion or abandonment, with execution summaries and spatial references
such as the start and end topological nodes.
It supports reconsideration of earlier decisions: contradictory evidence can
return a previously resolved objective to the agenda.
III-B
2
Graph-Structured Episodic Records
A topological graph
𝒢
t
=
(
V
t
P
,
E
t
)
\mathcal{G}_{t}=(V_{t}^{P},E_{t})
organizes visited places and
executed transitions, with task-relevant landmark entities
V
t
L
V_{t}^{L}
associated
with the navigation history.
Place nodes store panoramic observations; transition edges record executed
trajectories; and landmark records contain detections and estimated locations.
These visual and geometric records preserve the evidence behind earlier
observations and actions.
A separate occupancy map
M
t
M_{t}
records free, occupied, and unexplored regions
for spatial reasoning and waypoint generation.
III-B
3
Entity Knowledge and the Compressed Index
Each place, transition, or landmark entity
e
e
has compact textual knowledge
𝒦
e
E
\mathcal{K}_{e}^{E}
linked to its episodic records.
This semantic layer is initialized from place observations, the reasoning
accompanying executed transitions, or landmark detections, respectively.
It is subsequently revised through evidence consolidation.
The summaries and available evidence fields form the index
ℐ
t
=
{
(
e
,
𝒦
e
E
,
𝒜
e
)
∣
e
∈
V
t
P
∪
E
t
∪
V
t
L
}
,
\mathcal{I}_{t}=\left\{(e,\mathcal{K}_{e}^{E},\mathcal{A}_{e})\mid e\in V_{t}^{P}\cup E_{t}\cup V_{t}^{L}\right\},
(2)
where
𝒜
e
\mathcal{A}_{e}
identifies the retrievable fields and their record
references.
The index provides the executive with a compact interpretation of navigation
history and pointers to the evidence needed to check that interpretation.
Task state and entity knowledge serve complementary purposes:
𝒯
t
\mathcal{T}_{t}
records the current agenda and its execution history, while
entity summaries retain reusable knowledge about places, transitions, and
landmarks.
III-C
Evidence-Grounded Task-State Updates
III-C
1
Formulating Subgoals and Probing Memory
The task executive begins with
(
O
t
,
𝒯
t
,
ℐ
t
)
(O_{t},\mathcal{T}_{t},\mathcal{I}_{t})
and
considers which objectives to pursue, revise, or resolve.
If a task-state decision requires further evidence, it formulates a query
q
t
r
q_{t}^{r}
in reasoning round
r
r
.
Queries may concern whether a subgoal has been satisfied, whether a proposed
search region remains relevant, or whether an earlier observation supports
introducing a new objective.
For example, the executive may check whether a turn occurred after the required
landmark or whether a previously visited room warrants another inspection.
The executive uses the index to select the relevant entities and evidence
fields, then invokes the memory retrieval tool:
R
t
r
\displaystyle R_{t}^{r}
=
{
(
e
j
,
ℱ
j
)
}
j
=
1
m
r
,
\displaystyle=\{(e_{j},\mathcal{F}_{j})\}_{j=1}^{m_{r}},
(3)
D
t
r
\displaystyle D_{t}^{r}
=
Retrieve
⁡
(
R
t
r
)
,
\displaystyle=\operatorname{Retrieve}(R_{t}^{r}),
where
m
r
m_{r}
is the number of entity-field pairs selected in reasoning round
r
r
,
e
j
∈
V
t
P
∪
E
t
∪
V
t
L
e_{j}\in V_{t}^{P}\cup E_{t}\cup V_{t}^{L}
and
ℱ
j
⊆
𝒜
e
j
\mathcal{F}_{j}\subseteq\mathcal{A}_{e_{j}}
.
The query determines what to inspect and how to interpret it; the selected
entity–field references specify the records returned by the tool.
The batch
D
t
r
D_{t}^{r}
contains the requested historical images and geometric records.
Retrieval is triggered by an unresolved task-state question.
When the initial context is sufficient, the executive updates the agenda and
proceeds to action selection without retrieving historical records.
III-C
2
Evidence Verification and Task-State Revision
The executive inspects
D
t
r
D_{t}^{r}
and produces a textual conclusion
c
t
r
c_{t}^{r}
that states whether and how the evidence supports or contradicts
q
t
r
q_{t}^{r}
.
The conclusion informs the generation, revision, or resolution of subgoals,
updates to their verification predicates and execution history, and any further
evidence request.
For VLN, evidence that a turn preceded the required landmark can reopen the
corresponding objective.
For ObjectNav, a retrieved panorama showing kitchen fixtures near an overlooked
doorway may support a new subgoal to revisit and inspect that region.
Retrieval can therefore change which objectives the agent pursues as well as
its assessment of progress toward them.
Within each decision step, a temporary workspace retains the queries,
selected record references, and evidence conclusions.
Raw retrieved records remain in the active context only during inspection;
subsequent rounds use their conclusions and references, while the originals
remain available in episodic memory.
A cumulative bird’s-eye-view (BEV) representation preserves the spatial context
of the inspected entities and trajectories for reasoning and action selection.
The loop ends when the executive requests no further evidence or reaches the
per-step budget
R
max
R_{\max}
.
At the budget limit, the final batch is interpreted before the task-state
updates are finalized, even if some questions remain unresolved.
The executive’s output consists of the updated state
𝒯
^
t
\widehat{\mathcal{T}}_{t}
,
a task-state assessment, retrieval conclusions, and cumulative BEV when available.
The assessment explains which objectives remain relevant and how the evidence
informs their pursuit.
The revised task state is retained for subsequent navigation decisions.
III-C
3
Memory Consolidation
After retrieval, reusable evidence conclusions are consolidated into the
corresponding entity summaries.
This operation, implemented by the Entity Knowledge Manager (EKM), takes the
textual query–reference–conclusion records and existing entity knowledge as
input.
The record references associate each conclusion with its source evidence and
the entities to update.
Consolidation adds new information, revises existing entries, or removes claims
contradicted by the inspected evidence, without reopening the retrieved images.
The updated summaries enter
ℐ
t
\mathcal{I}_{t}
at subsequent decisions, allowing
the executive to reuse established conclusions when managing the agenda.
III-D
Act: Skill Selection and Geometric Execution
The skill policy maps the current observation and the executive’s output
Y
t
Y_{t}
to a parameterized action:
a
t
=
(
d
t
,
θ
t
)
=
π
skill
​
(
O
t
,
Y
t
)
.
a_{t}=(d_{t},\theta_{t})=\pi_{\mathrm{skill}}(O_{t},Y_{t}).
(4)
Here,
Y
t
Y_{t}
contains
𝒯
^
t
\widehat{\mathcal{T}}_{t}
, the task-state assessment,
evidence conclusions, and available spatial context described above.
The updated agenda specifies the objectives currently under consideration,
while execution history informs the choice of what to pursue next.
The action type
d
t
d_{t}
is
GoToWaypoint
,
VerticalMove
,
Backtrack
, or the terminal action
Stop
;
θ
t
\theta_{t}
contains
its arguments, such as a waypoint label or a visited node.
The policy receives textual conclusions from retrieved evidence
together with the current observation.
Geometric routines translate the selected action into low-level motion.
III-D
1
Waypoint Grounding
For
GoToWaypoint
and
VerticalMove
, we follow HSGM’s visual
waypoint formulation
[
3
]
and extend waypoint generation with
Frontier–Skeleton Sampling (FSS).
Given
M
t
M_{t}
, FSS samples frontier anchors along explored–unexplored boundaries
and skeleton anchors on the medial axis of navigable free space.
A collision-free path is computed toward each anchor, and a visible waypoint
is selected along it subject to distance and occlusion constraints.
Candidates receive consistent labels in the current RGB observation and BEV.
The skill policy selects a label using the executive’s task state and evidence
conclusions, and the corresponding geometric waypoint is passed to the
low-level navigation controller.
For
VerticalMove
, the detected stair region is temporarily treated
as traversable before applying FSS.
III-D
2
Recovery, Termination, and Memory Updates
For
Backtrack
, the policy selects a visited place node for route
recovery and subsequent replanning.
For
Stop
, the robot retains its pose or performs final local
positioning toward the expected destination before terminating.
Executed movements contribute new observations and trajectories to episodic
memory.
These records, their entity summaries, and the retained task state provide
the context for the next formulate–probe–verify–act cycle.
TABLE I:
Main results on R2R-CE and RxR-CE val-unseen.
Bold and underlined values denote the best and second-best results,
respectively, within the zero-shot block.
†
denotes our rerun of Uni-LaViRA using GPT-5.5
on the R2R-CE subset.
Method
VLN-CE R2R Val-Unseen
VLN-CE RxR Val-Unseen
NE
↓
\downarrow
OSR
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
nDTW
↑
\uparrow
Supervised Learning (Training Method)
StreamVLN
[
21
]
4.98
64.2
56.9
51.9
6.22
52.9
46.0
61.9
NavFoM
[
22
]
5.01
64.9
56.2
51.2
5.51
57.4
49.4
60.2
OmniNav
[
23
]
3.74
74.6
69.5
66.1
3.77
73.6
62.0
–
InternVLA-N1
[
24
]
4.83
63.3
58.2
54.0
5.91
53.5
46.1
65.3
ABot-N0
[
25
]
3.78
70.8
66.4
63.9
3.83
69.3
60.0
–
Zero-Shot (Training-Free)
InstructNav
[
4
]
6.89
47.0
31.0
24.0
–
–
–
–
Open-Nav
[
10
]
6.70
23.0
19.0
16.1
–
–
–
–
CA-Nav
[
11
]
7.58
48.0
25.3
10.8
10.4
19.0
6.0
13.5
SmartWay
[
14
]
7.01
51.0
29.0
22.5
–
–
–
–
GC-VLN
[
12
]
7.30
41.8
33.6
16.3
8.80
33.8
13.8
–
HiMemVLN
[
26
]
6.65
36.0
30.0
26.9
–
–
–
–
Three-Step Nav
[
27
]
5.87
39.0
34.0
29.1
9.21
22.0
16.1
45.7
Uni-LaViRA
[
15
]
3.66
73.7
60.7
47.7
6.48
51.3
34.0
53.7
Uni-LaViRA (GPT-5.5)
†
4.02
73.3
61.7
45.0
–
–
–
–
NavProbe (Ours)
3.45
78.0
71.7
55.8
5.39
55.3
38.6
53.9
