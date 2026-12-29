# RiverVLN: Phase-Grounded Temporal Vision-Language Navigation for Unmanned Surface Vehicles

paper_id: semanticscholar:317cc5d3104107098bae7cd5bf69eb12953240b9
tier: T2
source_used: html_arxiv
warning: none

## Intro

Unmanned surface vehicles (USVs) are increasingly deployed for environmental monitoring, waterway inspection, and infrastructure-related operations
[
1
,
2
]
.
As riverine applications expand, natural-language instructions provide an intuitive interface for specifying navigation tasks without requiring operators to define low-level waypoints or control commands.
Such tasks often require considerably more than reaching a destination: a vessel may be instructed to follow a channel, select one bridge opening among visually similar alternatives, pass semantic landmarks in a specified order, turn relative to a directional cue, and finally stop near a designated target. Successfully executing these instructions therefore requires reasoning about temporal order, object attributes, spatial relations, and terminal conditions, rather than simply navigating toward a fixed goal.
Vision–Language Navigation (VLN) studies how an embodied agent grounds natural-language instructions in first-person visual observations and translates them into navigation decisions. It has been extensively studied in indoor and terrestrial embodied environments
[
3
,
4
,
5
,
6
]
and has also been extended to aerial platforms
[
7
]
. Recent embodied vision–language models have further improved instruction following through richer multimodal representations
[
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
. These advances provide a strong foundation for language-conditioned navigation, but they do not directly address how semantic instruction progress interacts with the continuous dynamics of a surface vessel.
Extending VLN to river navigation, however, introduces challenges arising from both the characteristics of river environments and the dynamics of USVs.
First, river environments often contain sparse semantic landmarks and repetitive visual structure, making visually similar targets difficult to distinguish and a single observation insufficient to determine whether an instruction-relevant landmark is still being approached or has already been passed.
Navigation therefore requires temporal evidence to infer and maintain the current semantic progress of the instruction.
Second, USVs exhibit strongly non-instantaneous motion dynamics, including pronounced inertia, lateral drift, delayed stopping, and a finite turning radius. Consequently, an incorrect semantic transition cannot always be corrected by an immediate change of action. For example, prematurely switching from an approach phase to a pass phase, or initiating a terminal maneuver too late, may already place the vessel on an undesirable trajectory.
Riverine VLN therefore requires semantic progress estimation and continuous motion prediction to be considered jointly, rather than treating instruction grounding and short-horizon control as largely independent problems.
Studying these coupled challenges requires a benchmark that jointly captures long-horizon language instructions, temporally evolving semantic progress, visual observations, and continuous vessel motion.
To this end, we introduce RiverVLN, a Unity–ROS benchmark for long-horizon VLN in continuous river environments. RiverVLN aligns natural-language instructions with visual–motion observations, metric trajectories, phase-level task progress, and instruction-relevant maritime grounding annotations. To our knowledge, it is the first benchmark designed for long-horizon USV VLN under continuous riverine motion.
Building on RiverVLN, we propose
PGT-NAV
, a
P
hase-
G
rounded
T
emporal
Nav
igation framework. Rather than predicting motion directly from the current observation and the full instruction, PGT-NAV maintains an explicit estimate of the active semantic phase, grounds the phase-relevant target in the current observation, and jointly reasons over visual–motion history to predict a short-horizon metric trajectory.
Our contributions are summarized as follows:
•
We introduce RiverVLN, a continuous-river VLN benchmark for USVs that pairs long-horizon navigation instructions with visual–motion observations, metric trajectories, phase-level task progress, and phase-aligned maritime grounding annotations.
•
We propose PGT-NAV, a phase-grounded temporal framework that jointly models visual–motion history, explicit semantic progress, and phase-specific grounding to predict short-horizon metric trajectories for continuous USV navigation.
•
We evaluate PGT-NAV through offline trajectory prediction, Unity–ROS closed-loop navigation, and real-world USV experiments, demonstrating improved closed-loop performance in simulation and the feasibility of deploying the proposed framework on a real USV.
The dataset, code, and evaluation tools will be publicly released at
https://anonymous.4open.science/r/PGT-NAV-D349
.

## Method

Fig. 2:
Overview of the RiverVLN benchmark.
(a) Unity river environments and global layouts.
(b) Language-grounded trajectories aligned with long-horizon instructions.
(c) Phase-aligned visual grounding annotations.
(d) Representative tasks including landmark search, bridge selection, and
directional navigation.
Fig. 3:
Overview of PGT-NAV.
(a) Long-horizon instructions are decomposed into ordered semantic phases and associated with visually grounded targets.
(b) Visual–motion history, language, the current phase, and phase-specific grounding cues are fused by a Transformer to predict six local
SE
⁡
(
2
)
\mathrm{SE}(2)
waypoints.
(c) The controller executes toward
W
3
W_{3}
, re-observes the environment, updates phase and grounding, and replans in a receding-horizon loop.
Given a natural-language navigation instruction
I
I
, the USV must produce an executable continuous trajectory while respecting the instruction’s semantic order, spatial constraints, and stopping condition. We formulate this as phase-conditioned short-horizon trajectory prediction rather than direct discrete action generation. The overall framework is shown in Fig.
3
.
III-A
RiverVLN Dataset and Task Formulation
Constructing a VLN benchmark for USVs requires addressing
three data-level challenges. First, sparse maritime landmarks
and language-specified spatial relations make it difficult
to associate navigation instructions with the intended
visual targets. We address the lack of explicit
language-to-target supervision by annotating object
identities, bounding boxes, and spatial relations, thereby
linking each instruction to its corresponding maritime
landmarks. Second, vessel inertia and limited maneuverability
require navigation decisions to account for continuous
motion rather than isolated observations or discrete
actions. We address the lack of motion-aware supervision
by recording continuous pose histories under constrained
vessel control and deriving metric displacement, heading,
and future waypoint labels. Third, long-horizon instructions
contain ordered sub-tasks and stopping conditions that
cannot be represented by a terminal goal alone. We address
the lack of explicit semantic-progress supervision by
aligning instructions with ordered phase labels, active
targets, and corresponding trajectory segments, including
terminal stopping phases.
As shown in Fig.
2
, RiverVLN is constructed
in Unity–ROS and covers river routes containing bridges
with multiple openings, directional signs, colored light
gates, shoreline landmarks, and obstacles. Object identities,
grounding boxes, and spatial-relation annotations establish
the correspondence between language-specified targets and
visual observations, including individual bridge openings.
A forward-facing RGB camera captures
1280
×
720
1280\times 720
images
with a
60
∘
60^{\circ}
vertical and approximately
91.5
∘
91.5^{\circ}
horizontal field of view; images are resized to
512
×
288
512\times 288
for network input. To retain metric motion
information, navigation samples are recorded at approximately
1
​
m
1\,\mathrm{m}
intervals of accumulated travel rather than
at fixed time intervals. Reference trajectories are collected
using a
20
​
Hz
20\,\mathrm{Hz}
ROS controller with a maximum
commanded speed of
2.0
​
m
/
s
2.0\,\mathrm{m/s}
, a maximum commanded
yaw rate of
1.0
​
rad
/
s
1.0\,\mathrm{rad/s}
, and a
2.0
​
m
2.0\,\mathrm{m}
minimum turning-radius constraint during normal forward
tracking. Synchronized RGB and pose records preserve the
vessel’s motion history and yield body-frame displacement
and heading increments, providing continuous
SE
⁡
(
2
)
\mathrm{SE}(2)
trajectory supervision. Each route is
further paired with natural-language instructions and
ordered phase plans. Phase labels, active targets, grounding
boxes, spatial relations, and trajectory segments are aligned
along the route, identifying the objective of each segment
and explicitly representing terminal stopping behavior.
A navigation episode is represented as
𝒟
(
n
)
=
(
I
(
n
)
,
𝒵
(
n
)
,
{
o
t
,
p
t
,
m
t
,
z
t
,
G
t
}
t
=
1
T
n
)
,
\mathcal{D}^{(n)}=\left(I^{(n)},\mathcal{Z}^{(n)},\{o_{t},p_{t},m_{t},z_{t},G_{t}\}_{t=1}^{T_{n}}\right),
(1)
where
I
(
n
)
I^{(n)}
and
𝒵
(
n
)
\mathcal{Z}^{(n)}
denote the instruction
and ordered phase plan, while
o
t
o_{t}
,
p
t
p_{t}
,
m
t
m_{t}
,
z
t
z_{t}
,
and
G
t
G_{t}
represent the RGB observation, vessel pose,
body-frame motion increment, phase label, and phase-specific
grounding, respectively. At each decision step, the dataset
constructs the PGT-NAV input
𝒳
t
=
(
𝒪
t
,
ℳ
t
,
I
,
z
t
,
G
t
)
,
\mathcal{X}_{t}=(\mathcal{O}_{t},\mathcal{M}_{t},I,z_{t},G_{t}),
(2)
where
𝒪
t
\mathcal{O}_{t}
and
ℳ
t
\mathcal{M}_{t}
contain the latest
H
=
20
H=20
visual and motion observations, with missing history
masked. Six future local
SE
⁡
(
2
)
\mathrm{SE}(2)
waypoint increments
are derived from reference poses as prediction targets.
Consequently, each sample jointly provides language-grounded
visual targets, continuous motion context, and phase-aligned
trajectory supervision, enabling PGT-NAV to learn local
navigation behavior conditioned on the current semantic
objective. Table
I
summarizes the
Train, Val, and Test-Unseen splits, comprising 260 routes,
1,040 instructions, 108,336 samples, 6,134 phase instances,
and 103,472 grounding boxes.
TABLE I:
Statistics of the RiverVLN benchmark
†
†
nicematrix-placeholder:
NiceTabular* (nicematrix)
Annotation Statistics
Dataset Statistics
Split
Routes
Samples
RGB
Instr.
Len.
Phases
Train
201
88,388
22,016
804
108.43
5.94
Val
36
13,172
3,277
144
89.97
5.38
Test-Unseen
23
6,776
1,688
92
72.22
6.35
Total
260
108,336
26,981
1,040
102.67
5.90
III-B
Semantic Phase Grounding
Long-horizon river navigation requires the USV to track
which sub-task is currently active rather than treating
the instruction as a static destination. At the beginning
of each episode, Qwen2.5-7B-Instruct is invoked once to
decompose instruction
I
I
into an ordered phase plan.
Its output is restricted to seven phases:
search
,
approach
,
maneuver
,
pass
,
stop
,
stop-before-target
,
and
stop-near-target
. The decomposition preserves
directional, color, landmark, and stopping constraints
without introducing new targets. For example, “pass
through the left bridge opening” yields
search
→
\rightarrow
approach
→
\rightarrow
pass
for the specified opening.
The active phase provides a local semantic objective,
preventing intermediate targets from being confused
with the terminal destination.
During execution, detections are associated with the
active target using object class and language-specified attributes, and only phase-relevant detections form
G
t
G_{t}
.
Rather than switching phases according to a fixed
schedule or a single image, a deterministic state
machine evaluates recent visual and motion evidence
ℰ
t
\mathcal{E}_{t}
, including target visibility,
normalized box area, horizontal image position,
and vessel motion:
z
t
+
1
=
{
next
⁡
(
z
t
)
,
C
z
t
​
(
ℰ
t
)
=
1
,
z
t
,
otherwise
,
z_{t+1}=\begin{cases}\operatorname{next}(z_{t}),&C_{z_{t}}(\mathcal{E}_{t})=1,\\
z_{t},&\text{otherwise},\end{cases}
(3)
where
C
z
t
C_{z_{t}}
is a phase-specific transition
predicate. In particular, target disappearance alone
cannot confirm passage because it may result from
viewpoint changes or detection failures. Passage
completion therefore also requires traveled-distance
evidence, while directional maneuvers incorporate
accumulated heading change.
Search-to-approach transitions use persistent target visibility and scale, whereas approach-to-pass transitions additionally consider image position and vessel motion.
To suppress detection noise, ordinary transitions
require at least five positive observations among
the latest eight and a minimum phase age of 15
observations. Ordering guards prevent future targets
from advancing the current phase prematurely.
The manager thus updates semantic progress online
without repeated LLM calls. Ground-truth phase labels
are used for training supervision and evaluation
metrics only, never for online phase selection.
III-C
Phase-Grounded Temporal Trajectory Prediction
Due to vessel inertia and limited maneuverability,
identical visual observations may require different
trajectories depending on recent motion. Inspired by
ViNT
[
27
]
, we condition local trajectory
prediction on visual and motion histories, instruction
I
I
, active phase
z
t
z_{t}
, and phase-specific grounding
G
t
G_{t}
. The phase specifies the immediate objective,
grounding identifies its visual target, and motion
history captures recent translation and rotation.
These modalities are fused by a Transformer:
X
t
=
\displaystyle X_{t}={}
[
E
v
​
(
𝒪
t
)
,
E
m
​
(
ℳ
t
)
,
E
l
​
(
I
)
,
E
s
​
(
z
t
)
,
E
g
​
(
G
t
)
]
,
\displaystyle[E_{v}(\mathcal{O}_{t}),E_{m}(\mathcal{M}_{t}),E_{l}(I),E_{s}(z_{t}),E_{g}(G_{t})],
(4)
F
t
=
\displaystyle F_{t}={}
Transformer
⁡
(
X
t
)
,
\displaystyle\mathrm{Transformer}(X_{t}),
where the encoders produce modality-specific tokens
and
𝒪
t
,
ℳ
t
\mathcal{O}_{t},\mathcal{M}_{t}
contain the latest
H
=
20
H=20
observations. This temporal conditioning
allows the policy to account for ongoing vessel
motion instead of relying on a single image.
The trajectory head predicts six body-frame
SE
⁡
(
2
)
\mathrm{SE}(2)
increments:
Δ
​
P
^
t
=
f
traj
​
(
F
t
)
=
{
(
Δ
​
x
k
,
Δ
​
y
k
,
Δ
​
ψ
k
)
}
k
=
1
6
,
\hat{\Delta P}_{t}=f_{\mathrm{traj}}(F_{t})=\{(\Delta x_{k},\Delta y_{k},\Delta\psi_{k})\}_{k=1}^{6},
(5)
with approximately
1
​
m
1\,\mathrm{m}
of progress per
step. The increments represent a local trajectory independent of global-map coordinates,
while their accumulated waypoints describe the
short-horizon turning pattern. Unlike predicting
isolated positions or discrete steering actions,
this representation provides a sequence of
displacement and heading changes for subsequent
execution. Map-based obstacle handling remains
the responsibility of the downstream safety planner.
Training jointly supervises the predicted increments,
their accumulated waypoints, and the execution anchor
W
3
W_{3}
. Position errors use Smooth-L1 (
β
=
1
\beta=1
),
and heading errors use the circular distance
e
ψ
=
|
atan2
⁡
(
sin
⁡
(
ψ
^
−
ψ
)
,
cos
⁡
(
ψ
^
−
ψ
)
)
|
e_{\psi}=|\operatorname{atan2}(\sin(\hat{\psi}-\psi),\cos(\hat{\psi}-\psi))|
.
The three terms use component weights
(
1
,
3
,
12
)
(1,3,12)
,
(
1
,
3
,
8
)
(1,3,8)
, and
(
1
,
4
,
16
)
(1,4,16)
, respectively. The
overall objective is
ℒ
=
\displaystyle\mathcal{L}={}
ℒ
Δ
+
0.5
​
ℒ
W
+
2
​
ℒ
exec
\displaystyle\mathcal{L}_{\Delta}+0.5\mathcal{L}_{W}+2\mathcal{L}_{\mathrm{exec}}
(6)
+
ℒ
straight
+
0.25
​
ℒ
relation
+
ℒ
stop
,
\displaystyle+\mathcal{L}_{\mathrm{straight}}+0.25\mathcal{L}_{\mathrm{relation}}+\mathcal{L}_{\mathrm{stop}},
where the auxiliary terms regularize near-straight
motion, target alignment, and stopping behavior.
The execution-anchor loss emphasizes
W
3
W_{3}
, which
defines the execution target, aligning
training with the receding-horizon strategy.
III-D
Receding-Horizon Closed-Loop Execution
Executing the full predicted trajectory open loop
can accumulate motion errors before the USV receives
new observations. We therefore execute only part
of each prediction and replan from the updated
vessel state, allowing the trajectory to adapt
to both motion deviations and changes in the
active semantic objective.
At each decision step, the six predicted
SE
⁡
(
2
)
\mathrm{SE}(2)
increments are converted into
local waypoints spanning approximately
6
​
m
6\,\mathrm{m}
.
The third waypoint
W
3
W_{3}
, approximately
3
​
m
3\,\mathrm{m}
ahead, serves as the execution
anchor. The predicted corridor and known map
are passed to a safety planner
[
13
,
16
]
,
whose path is tracked by the low-level controller.
The policy thus provides language-conditioned
motion intentions, while planning and control
handle map-based obstacles and path tracking.
After approximately
3
​
m
3\,\mathrm{m}
of execution,
the USV acquires new visual and motion observations,
updates its phase and target grounding, and predicts
a trajectory. The unexecuted waypoints from
the previous prediction are discarded. As shown
in Fig.
3
, this forms a
predict 6 m
→
\rightarrow
execute 3 m
→
\rightarrow
re-observe
→
\rightarrow
replan
loop, continuously revising the trajectory
according to updated motion and semantic progress.
