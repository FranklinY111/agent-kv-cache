# AgenticJevNav: Agentic Object Search and Navigation via Event-Driven Verification

paper_id: arxiv:2611.19912
tier: H
source_used: html_arxiv
warning: none

## Intro

Research on embodied navigation spans instruction following and grounding
[
1
,
2
]
, semantic exploration
[
3
,
4
]
, language-model planning
[
5
,
6
,
7
]
, and learned navigation
[
8
,
9
]
. Vision-language models ground natural-language goals in visual observations, while large language models generate structured navigation plans from task descriptions. Learned policies integrate these capabilities into end-to-end systems that map observations to actions. However, these capabilities leave a coordination problem: how should a robot maintain its goal, respond to a lack of progress, and apply delayed decisions as execution and instructions change? When perception is uncertain, when should the system trigger additional verification rather than proceeding with the Agent’s initial judgment? How can the system ensure that decisions produced by remote inference remain valid and authorized when the goal has been revised or execution context has changed?
We study when verification is warranted, whether responses remain valid, and how motion can stop before remote inference returns. AgenticJevNav addresses these questions through a
versioned evidence interface
. The Agent owns the goal and replans from feedback; Jev reviews only authorized actions. A shared consumer checks versions, authorization, freshness, and once-only consumption before execution. An independent RGB reflex can stop forward motion without remote inference. Here,
agentic
denotes this feedback-driven planning and delegation loop within one robot. Jev has no independent goal authority.
We make three contributions to agentic navigation through coordinated planning, verification, and execution:
1.
Feedback-driven planning with authorized verification.
Feedback-driven planners use environmental feedback to correct actions
[
10
,
11
]
. We further specify when to trigger Jev and which authorized actions it may select. Jev reviews only after blocked or failed execution, or two consecutive low-progress segments, choosing from the Agent’s authorized set. This reduces review overhead while preserving goal ownership.
2.
Versioned memory and decision-making for online goal revision.
Interactive planning
[
10
,
6
]
and latency mitigation
[
12
]
address feedback and action continuity, respectively, while semantic-map reasoning
[
13
]
and instance-oriented navigation in dynamic environments
[
14
]
organize semantic information for acting. We address the complementary issue of temporal validity after online goal corrections. We bind evidence to mission, revision, skill, and snapshot, and revoke stale requests upon correction. This isolates obsolete responses and maintains authorization consistency with the current task context.
3.
Execution that separates remote semantic decisions from local motion constraints.
Inference latency affects action continuity
[
12
]
. We integrate RGB veto checks, skill leases, command time-to-live (TTL), and task versions within a single executor. This enables stop/veto actions without waiting for remote responses, and limits the application of invalid commands through revocation and expiry.

## Method

Figure
2
illustrates the system architecture. We formulate the task, define versioned evidence and Agent/Jev coordination, and describe local execution below.
Fig. 2:
AgenticJevNav architecture. (a) Scene context and RGB examples from separate episodes. (b) Versioned evidence with uncertainty, timestamps, and capture poses. (c) Agent planning from RGB, odometry, memory, and feedback. (d) Direct proposal adoption or anomaly-triggered Jev review. (e) Shared version, pose, age, authorization, and once-only checks. (f) Independent CPU NanoDet-based RGB stop/veto. (g) Bounded execution with leases, command TTL, and feedback. Arrival claims use direct stop. The policy receives no maps, depth, LiDAR, or target coordinates. The navmesh supports only simulated constraints and scoring.
III-A
Problem Formulation
Task:
Given a natural-language goal
g
g
, budget
T
T
, and operational boundaries, the robot searches for the instructed instance, reaches it, and stops. In a timed search-report task, it reports
not found within scope and budget
if no target is found.
Inputs:
The policy observes
o
t
=
(
I
t
,
x
^
t
,
f
t
−
1
,
z
t
)
o_{t}=(I_{t},\hat{x}_{t},f_{t-1},z_{t})
: RGB, odometry, previous-segment feedback, and local veto status. Simulation uses ideal pose-derived odometry. Hardware uses onboard odometry (Sec.
V
). Depth, LiDAR, semantic ground truth, target coordinates, and the navigation mesh are unavailable to the policy. A goal correction increments revision
r
r
.
III-B
Perception and Versioned Evidence
The shared state is
E
t
=
(
g
,
r
,
𝒞
t
,
x
^
t
,
ℋ
t
,
f
k
,
z
t
,
q
t
)
,
E_{t}=(g,r,\mathcal{C}_{t},\hat{x}_{t},\mathcal{H}_{t},f_{k},z_{t},q_{t}),
(1)
where
𝒞
t
\mathcal{C}_{t}
is candidate memory,
ℋ
t
\mathcal{H}_{t}
is bounded decision/execution history,
f
k
f_{k}
is execution feedback,
z
t
z_{t}
is local veto status, and
q
t
q_{t}
records provenance and freshness. Each candidate has the form
c
=
(
id
,
attrs
,
rels
,
frame
,
τ
seen
,
vis
,
src
,
δ
)
.
c=(\mathrm{id},\mathrm{attrs},\mathrm{rels},\mathrm{frame},\tau_{\mathrm{seen}},\mathrm{vis},\mathrm{src},\delta).
(2)
Here, attributes, relations, and uncertainty
δ
\delta
are uncalibrated RGB-model outputs. Provenance binds the source frame, timestamp, and request. Memory associates hypotheses only under small pose changes and unique box overlap. Larger viewpoint changes create unconfirmed candidates. History guides search but cannot authorize motion or arrival, which require fresh evidence. Pixel boxes are not converted to world coordinates. The Agent receives bounded memory summaries. Jev sees current semantics, proposal, odometry, and local history.
III-C
Agent Module: Search and Route Intent
The Agent outputs current-image semantics, a primary skill, and an authorized set
𝒜
k
\mathcal{A}_{k}
, including that skill, stop, and replan. Skills are forward motion (
≤
2.4
\leq 2.4
m), in-place left/right turns (
≤
90
∘
\leq 90^{\circ}
), stop, and replan. Reverse/lateral motion is disabled. Before forward motion, the target or passage-reference box center must lie in normalized horizontal interval
[
0.38
,
0.62
]
[0.38,0.62]
; otherwise the robot turns and observes again. Schema/numerical validation allows one same-observation correction before rejecting an invalid output.
Each action is replanned from a fresh image. An arrival claim requires a visible, centered target, a primary stop skill, an authorized set
{
stop
,
escalate
}
\{\mathrm{stop},\mathrm{escalate}\}
, and zero translation and yaw commands. It revokes motion and submits the claim directly, bypassing Jev. Independent scoring determines success. Simulator settings are frozen within each cohort. Hardware arrival-policy changes are disclosed in Sec.
V
.
III-D
Jev Module: Bounded Judgments
After an anomaly, Jev receives structured local evidence, without raw images, and returns five typed judgments: skill routing, success verification, failure detection, recovery routing, and task progress. The program validates their fields and confidence scores and combines routing, failure, and required recovery judgments. Success/progress are retained but do not certify completion. Formally,
d
=
Jev
⁡
(
E
t
|
local
,
𝒜
k
)
=
{
(
c
i
,
p
i
)
}
i
∈
𝒬
,
d=\mathrm{Jev}(E_{t}|_{\mathrm{local}},\mathcal{A}_{k})=\{(c_{i},p_{i})\}_{i\in\mathcal{Q}},
(3)
where
𝒬
=
{
skill
,
success
,
failure
,
recovery
,
progress
}
\mathcal{Q}=\{\mathrm{skill},\mathrm{success},\mathrm{failure},\mathrm{recovery},\mathrm{progress}\}
,
c
i
c_{i}
is a typed choice, and
p
i
p_{i}
is the confidence assigned to that choice. Skill admission requires
c
skill
∈
𝒜
k
∧
p
skill
≥
τ
skill
.
c_{\mathrm{skill}}\in\mathcal{A}_{k}\;\land\;p_{\mathrm{skill}}\geq\tau_{\mathrm{skill}}.
(4)
Low confidence, replanning, or an invalid critical field rejects the proposal. If a definite failure is detected (label other than none/unknown, confidence
≥
0.85
\geq 0.85
), recovery confidence must also be at least 0.8; otherwise, the proposal is rejected. Stop/reobserve maps to stop; other recovery choices return control to the Agent. Jev cannot invent unauthorized skills or goals.
A result
d
d
is bound to mission
m
m
, revision
r
r
, skill
k
k
, and snapshot
s
s
, and remains usable only if
V
⁡
(
d
)
=
[
m
d
=
m
t
]
∧
[
r
d
=
r
t
]
∧
[
k
d
=
k
t
]
∧
[
s
d
=
s
t
]
∧
PoseValid
(
s
d
,
x
^
t
)
∧
[
Δ
t
request
≤
8
s
]
.
\begin{split}V(d)={}&[m_{d}=m_{t}]\land[r_{d}=r_{t}]\land[k_{d}=k_{t}]\\
&\land[s_{d}=s_{t}]\land\operatorname{PoseValid}(s_{d},\hat{x}_{t})\\
&\land[\Delta t_{\mathrm{request}}\leq 8\,\mathrm{s}].\end{split}
(5)
Snapshot identity must match the consumption slot.
PoseValid
\operatorname{PoseValid}
allows at most 0.8 m translation and
35
∘
35^{\circ}
yaw from capture. The 8 s age starts at coordinator-request creation, not response arrival or Agent-inference start. With version tuple
ν
=
(
m
,
r
,
k
,
s
)
\nu=(m,r,k,s)
and attempted-consumption references
𝒰
\mathcal{U}
, admission further requires
K
⁡
(
d
)
=
[
status
d
=
accepted
]
∧
V
(
d
)
∧
[
id
d
∉
𝒰
]
∧
[
a
d
∈
𝒜
k
]
.
\begin{split}K(d)={}&[\mathrm{status}_{d}=\mathrm{accepted}]\land V(d)\\
&\land[\mathrm{id}_{d}\notin\mathcal{U}]\land[a_{d}\in\mathcal{A}_{k}].\end{split}
(6)
Accepted status means response, timestamp, and candidate-legality checks passed.
K
⁡
(
⊥
)
=
0
K(\bot)=0
. The consumer records the reference in
𝒰
\mathcal{U}
before handling and rechecks versions/execution boundaries on mutation. References cannot be reused even after handler failure. A receipt records controller-state change, not physical completion. Confidence cannot override validity or veto checks.
III-E
Execution Module: Bounded Motion and Feedback
A single executor carries mission/revision identifiers, a 12 s skill lease, and 250 ms command TTL. Version mismatch or budget exhaustion revokes motion. At nominal 20 Hz it generates commands from odometric error:
v
\displaystyle v
=
clip
⁡
(
k
p
​
(
d
∗
−
d
^
)
,
−
v
max
,
v
max
)
,
\displaystyle=\mathrm{clip}\!\bigl(k_{p}\,(d^{*}-\hat{d}),-v_{\max},v_{\max}\bigr),
(7)
ω
\displaystyle\omega
=
clip
⁡
(
k
θ
​
(
Δ
​
θ
∗
−
Δ
​
θ
^
)
,
−
ω
max
,
ω
max
)
.
\displaystyle=\mathrm{clip}\!\bigl(k_{\theta}\,(\Delta\theta^{*}-\widehat{\Delta\theta}),-\omega_{\max},\omega_{\max}\bigr).
Here,
d
∗
,
Δ
​
θ
∗
d^{*},\Delta\theta^{*}
are skill-relative targets, and
d
^
,
Δ
​
θ
^
\hat{d},\widehat{\Delta\theta}
are measured progress. We use
k
p
=
0.8
k_{p}=0.8
,
k
θ
=
1.2
k_{\theta}=1.2
,
v
max
=
0.3
v_{\max}=0.3
m/s, and
ω
max
=
0.6
\omega_{\max}=0.6
rad/s. Turns set
v
=
0
v=0
. Local skill completion requires forward progress
≥
d
∗
−
0.06
\geq d^{*}-0.06
m or yaw error within
4
∘
4^{\circ}
, not task success. The executor permits only forward motion/in-place turns under navmesh constraints. Forward commands recheck RGB veto. Stop, revision, or lease expiry interrupts execution, and network waiting never renews the lease.
III-F
Local RGB Reflex Layer
An independent CPU thread runs the OpenCV Zoo NanoDet ONNX model (OpenCV DNN, COCO classes) at nominal 6 Hz. It checks a forward corridor
ℛ
fwd
\mathcal{R}_{\mathrm{fwd}}
and lower image band. A box satisfying
h
(
b
)
=
[
p
b
≥
p
min
∧
y
b
(
2
)
≥
y
thr
∧
overlap
(
b
,
ℛ
fwd
)
>
0
]
h(b)=\mathbf{1}\!\bigl[\,p_{b}\geq p_{\min}\;\land\;y_{b}^{(2)}\geq y_{\mathrm{thr}}\;\land\;\mathrm{overlap}(b,\mathcal{R}_{\mathrm{fwd}})>0\,\bigr]
(8)
is a hazard candidate. Same-class IoU tracking requires two-frame confirmation by default:
ℬ
t
=
{
b
:
count
⁡
(
b
)
≥
n
confirm
}
\mathcal{B}_{t}=\{\,b:\mathrm{count}(b)\geq n_{\mathrm{confirm}}\,\}
(9)
Confirmed hazards trigger forward stop/veto and feedback at the next decision boundary. The implementation also checks lateral overlap/lower-band geometry and briefly retains hazards. Missing or stale detection results veto forward motion. Turning does not require forward clearance. These image heuristics neither estimate metric distance nor guarantee whole-body collision avoidance. Nominal 6 Hz is not stopping latency.
III-G
AgenticJevNav Algorithm Flow
Each iteration captures an observation, validates the Agent proposal, and applies the anomaly gate. Jev review is triggered by blocked or failed execution, or by two consecutive low-progress segments. Other valid proposals proceed through the shared admission checks. Goal corrections update the current version and revoke obsolete requests and motion. Algorithm
1
details the full loop.
Algorithm 1
Agentic Planning, Review, and Execution
0:
g
g
, operational boundaries
ℬ
\mathcal{B}
, budget
T
T
1:
(
m
,
r
)
←
(
m
0
,
0
)
(m,r)\leftarrow(m_{0},0)
,
𝒞
,
ℋ
,
𝒰
←
∅
\mathcal{C},\mathcal{H},\mathcal{U}\leftarrow\varnothing
,
η
←
η
0
\eta\leftarrow\eta_{0}
2:
while
t
<
T
∧
¬
Terminal
t<T\ \land\ \neg\mathrm{Terminal}
do
3:
AwaitMotionEnd
⁡
(
)
\mathrm{AwaitMotionEnd}()
,
o
t
←
Capture
⁡
(
)
o_{t}\leftarrow\mathrm{Capture}()
4:
ν
req
←
ν
current
←
(
m
,
r
,
k
new
,
s
t
)
\nu_{\mathrm{req}}\leftarrow\nu_{\mathrm{current}}\leftarrow(m,r,k_{\mathrm{new}},s_{t})
,
p
t
←
Validate
⁡
(
Agent
⁡
(
g
,
o
t
,
𝒞
,
ℋ
)
)
p_{t}\leftarrow\mathrm{Validate}(\mathrm{Agent}(g,o_{t},\mathcal{C},\mathcal{H}))
5:
if
p
t
=
⊥
∨
ν
req
≠
ν
current
∨
¬
PoseValid
(
s
t
,
x
^
t
)
p_{t}=\bot\ \lor\ \nu_{\mathrm{req}}\neq\nu_{\mathrm{current}}\ \lor\ \neg\mathrm{PoseValid}(s_{t},\hat{x}_{t})
then
6:
continue
7:
end
if
8:
(
E
t
,
𝒞
)
←
UpdateEvidence
⁡
(
p
t
,
o
t
,
𝒞
)
(E_{t},\mathcal{C})\leftarrow\mathrm{UpdateEvidence}(p_{t},o_{t},\mathcal{C})
9:
if
ArrivalValid
⁡
(
p
t
)
∧
¬
SearchReportTask
\mathrm{ArrivalValid}(p_{t})\ \land\ \neg\mathrm{SearchReportTask}
then
10:
SubmitClaim
⁡
(
p
t
)
\mathrm{SubmitClaim}(p_{t})
,
Terminal
←
true
\mathrm{Terminal}\leftarrow\mathrm{true}
11:
else
12:
(
b
t
,
η
)
←
Gate
⁡
(
f
t
−
1
,
η
,
m
,
r
)
(b_{t},\eta)\leftarrow\mathrm{Gate}(f_{t-1},\eta;m,r)
13:
F
t
←
b
t
=
1
​
?
​
λ
​
(
)
.
Admit
⁡
(
Jev
⁡
(
E
t
|
local
,
𝒜
k
)
)
:
F_{t}\leftarrow b_{t}{=}1\,?\,\lambda().\mathrm{Admit}(\mathrm{Jev}(E_{t}|_{\mathrm{local}},\mathcal{A}_{k}))\,:
λ
(
)
.
Direct
(
p
t
.
a
,
𝒜
k
)
\,\lambda().\mathrm{Direct}(p_{t}.a,\mathcal{A}_{k})
14:
d
←
AwaitCoord
⁡
(
ν
req
,
F
t
)
d\leftarrow\mathrm{AwaitCoord}(\nu_{\mathrm{req}},F_{t})
15:
if
K
⁡
(
d
)
K(d)
then
16:
𝒰
←
𝒰
∪
{
id
d
}
\mathcal{U}\leftarrow\mathcal{U}\cup\{\mathrm{id}_{d}\}
,
ρ
←
Consume
⁡
(
d
,
ν
current
,
ℬ
,
T
)
\rho\leftarrow\mathrm{Consume}(d;\nu_{\mathrm{current}},\mathcal{B},T)
17:
ℋ
←
Append
⁡
(
ℋ
,
d
,
ρ
)
\mathcal{H}\leftarrow\mathrm{Append}(\mathcal{H},d,\rho)
18:
end
if
19:
end
if
20:
end
while
21:
CancelMotion
⁡
(
)
\mathrm{CancelMotion}()
,
Persist
⁡
(
ℋ
,
trajectory
,
claims
)
\mathrm{Persist}(\mathcal{H},\mathrm{trajectory},\mathrm{claims})
22:
return
Raw trajectories, claims, and decision/execution receipts
TABLE I:
Six-task simulator comparison: 60 trials per method, ten per task. Metrics and scoring subsets are defined in the text.
Method
Venue
SR
(%)
↑
\uparrow
NE
(m)
↓
\downarrow
Path
(m)
↓
\downarrow
Time
(s)
↓
\downarrow
Wait
(%)
↓
\downarrow
Calls
↓
\downarrow
Navmesh
constraint (%)
↓
\downarrow
SPL
↑
\uparrow
Agent controls
A0: Agent-only
—
51.67
0.61
12.9
%
\mathbf{0.61}_{12.9\%}
2.49
120.40
69.19
9.20
30.00
0.469
A1: Agent + rule events
—
40.00
0.84
2.24
106.85
67.95
8.78
18.33
0.474
A2: AgenticJevNav (ours)
Ours
73.33
41.9
%
\mathbf{73.33}_{41.9\%}
0.72
3.18
140.55
79.40
12.42
15.00
0.0
%
\mathbf{15.00}_{0.0\%}
0.591
24.7
%
\mathbf{0.591}_{24.7\%}
Adapted navigation methods
VLFM
[
3
]
ICRA’24
0.00
2.35
5.16
N/A
78.74
71.52
43.33
0.000
NaVid
[
8
]
RSS’24
23.33
0.85
2.99
62.88
32.86
60.85
20.00
0.289
ApexNav
[
27
]
RA-L’25
40.00
2.11
1.81
19.2
%
\mathbf{1.81}_{19.2\%}
91.19
31.02
54.08
50.00
0.160
OmniNav
[
28
]
ICLR’26
26.67
2.81
5.53
84.96
52.46
47.30
100.00
0.114
JanusVLN
[
29
]
ICLR’26
33.33
0.82
4.77
77.93
78.23
64.50
15.00
0.0
%
\mathbf{15.00}_{0.0\%}
0.403
StreamVLN
[
16
]
ICRA’26
21.67
0.79
4.38
23.74
58.1
%
\mathbf{23.74}_{58.1\%}
24.31
21.6
%
\mathbf{24.31}_{21.6\%}
67.78
30.00
0.232
AwareVLN
[
17
]
CVPR’26
13.33
0.97
8.05
56.68
43.02
74.13
38.33
0.084
NavJev
[
15
]
arXiv’26
31.67
0.70
5.42
72.34
73.33
5.65
35.6
%
\mathbf{5.65}_{35.6\%}
36.67
0.269
Metrics:
Bold: column best; subscripts: relative improvement over the runner-up (0.0% for ties). SR weights tasks equally. Success requires a final pose within 1.6 m of the target axis-aligned bounding box and heading error
≤
60
∘
\leq 60^{\circ}
; T6 requires true absence and a valid not-found report within budget. Time averages successful trials only. NE is final geodesic distance to a valid stopping region over T1–T5. SPL covers static T1–T4
[
30
]
. Path accumulates translation through termination.
