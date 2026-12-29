# HoloNav-0: Specialist Foundation Models as Tools for Generalist Navigation

paper_id: semanticscholar:8e2ca05f0ca3fcd599ef0ee85ed4c1037b6747ac
tier: T2
source_used: html_arxiv
warning: none

## Intro

Generalist embodied navigation aims to support vision-and-language and
object-goal navigation across sensing conditions within a shared
system
(
Anderson et al., 2018
;
Batra et al., 2020
;
Yokoyama et al., 2024b
)
.
It requires understanding the surroundings, anticipating what a move may
reveal, and recognizing goal completion despite differences in camera
coverage and depth availability. Recent generalist models learn these
capabilities within unified perception-to-action policies trained across
tasks, enabling knowledge sharing and broader task
coverage
(
Zhang et al., 2025
;
Xue et al., 2026
;
Chu et al., 2026
;
Zhang et al., 2026b
)
.
However, learning individual capabilities within the navigation policy
means that adding or improving them can require further training of the
navigation model (Figure
1
a).
Figure 1:
Method and performance comparisons.
(a) End-to-end navigation.
(b) HoloNav-0 combines a shared navigation decision model with external
tools, allowing compatible tools to change while keeping decision
weights fixed.
(c) Success rates for selected systems. The VLN panels use panoramic or multi-view input, and the HM3D ObjectNav panel uses v2.
The extended mind thesis proposes that cognitive processes can extend
beyond an individual through reliable interactions with external
resources
(
Clark and Chalmers, 1998
)
. Inspired by this view, we argue that a
navigation decision model need not master every capability itself; it can
instead use independently pretrained specialist models as external tools
to expand navigation capabilities without retraining the decision model.
We present HoloNav-0, a loosely coupled framework
that pairs a shared navigation decision model trained across tasks with
specialist foundation models as external tools
(Figure
1
b). Perception, foresight, and verification
tools provide complementary information for navigation. Perception tools recover
missing depth and reconstruct panoramic context, providing compatible
observations across sensing conditions. Foresight tools generate future
observations conditioned on candidate moves, allowing the decision model
to compare their anticipated outcomes before execution. The decision
model uses the goal, observation history, and available perceptual and
predictive information to select a movement or propose stopping.
Verification tools then ground the target to validate stopping proposals
before navigation terminates.
By maintaining consistent interfaces, HoloNav-0 allows compatible tool
backends to be replaced or upgraded without updating the navigation
decision model, providing a route to benefiting from independent
advances in specialist models. Perception tools further adapt
observations across panoramic and forward-facing RGB and RGB-D
configurations, enabling the same checkpoint to operate without
sensor-specific fine-tuning.
We evaluate HoloNav-0 on vision-and-language navigation using R2R-CE and
RxR-CE
(
Krantz et al., 2020
;
Ku et al., 2020
)
, closed-vocabulary object-goal
navigation using MP3D and HM3D
(
Chang et al., 2017
;
Yadav et al., 2023
)
,
and open-vocabulary object-goal navigation using
HM3D-OVON
(
Yokoyama et al., 2024b
)
. With one shared checkpoint and no
benchmark-specific fine-tuning, HoloNav-0 achieves competitive performance
across these task families (Figure
1
c).
Tool ablations on R2R-CE and evaluations across sensor configurations
further characterize how external tools support the shared navigator.
Our contributions are threefold:
•
First, inspired by the extended mind thesis, we propose
separating navigation decision-making from the acquisition of
specialist capabilities, allowing generalist navigation capabilities
to be jointly realized by a shared decision model and independently
pretrained external tools.
•
Second, we develop HoloNav-0, a loosely coupled framework that
connects perception, foresight, and verification tools with a shared
navigation decision model through compatible interfaces, supporting
independent tool replacement and adaptation to different sensor
configurations.
•
Last, we demonstrate competitive performance across
vision-and-language and closed- and open-vocabulary object-goal
navigation with one checkpoint, together with adaptation across
panoramic and forward-facing RGB and RGB-D configurations without
sensor-specific fine-tuning.

## Method

Figure 2:
Overview of HoloNav-0.
Perception tools adapt sensor inputs
into RGB-D observations. A fixed waypoint proposer supplies feasible
candidates, while foresight generates candidate-conditioned future views.
The shared decision model combines RGB observations, candidate identifiers,
the goal, history, and foresight evidence to propose a move or
Stop
.
Verification grounds targets to validate stopping proposals. After training, compatible tools can change
while decision weights remain fixed.
3.1
Framework and Shared Navigation Decision Model
HoloNav-0 formulates embodied navigation as hierarchical decision making over a shared waypoint interface. At timestep
t
t
, the agent uses an egocentric observation
O
t
O_{t}
, a language goal
L
L
, and history
H
t
H_{t}
to choose a locally reachable waypoint or
Stop
. Figure
2
summarizes the shared decision model and its external tools. HoloNav-0 expresses heterogeneous navigation goals through language. For VLN,
L
L
is a route instruction. For ObjectNav and OVON, it specifies a target category. These tasks share one prompt structure and waypoint output interface and differ primarily in the instruction text. The navigation harness first converts the raw sensor stream into a heading-indexed spatial observation
O
~
t
=
{
(
I
~
t
k
,
D
~
t
k
,
C
t
k
)
}
k
=
0
N
−
1
,
α
k
=
2
​
π
​
k
N
,
\widetilde{O}_{t}=\left\{\left(\widetilde{I}_{t}^{k},\widetilde{D}_{t}^{k},C_{t}^{k}\right)\right\}_{k=0}^{N-1},\qquad\alpha_{k}=\frac{2\pi k}{N},
(1)
where
N
=
12
N=12
, view
0
0
is aligned with the agent heading,
α
k
\alpha_{k}
is the relative yaw of view
k
k
, and
C
t
k
C_{t}^{k}
optionally records view validity.
A fixed waypoint proposer predicts a polar traversability map from
O
~
t
\widetilde{O}_{t}
and extracts feasible candidates using circular non-maximum suppression:
𝒲
t
=
{
w
t
i
}
i
=
1
M
t
,
w
t
i
=
(
ϕ
t
i
,
d
t
i
)
.
\mathcal{W}_{t}=\{w_{t}^{i}\}_{i=1}^{M_{t}},\qquad w_{t}^{i}=(\phi_{t}^{i},d_{t}^{i}).
(2)
Here,
ϕ
t
i
\phi_{t}^{i}
and
d
t
i
d_{t}^{i}
denote the bearing and distance of candidate
i
i
. Candidate locations are projected onto four cardinal RGB views and marked with identifiers such as
A
,
B
, and
C
. These identifiers link the visual prompt and action interface to explicit spatial targets.
Rather than exposing model-specific APIs, HoloNav-0 organizes foundation capabilities through a small set of shared tool interfaces:
𝒯
per
\displaystyle\mathcal{T}_{\mathrm{per}}
=
{
complete_panorama
,
recover_depth
}
,
\displaystyle=\{\texttt{complete\_panorama},\texttt{recover\_depth}\},
(3)
𝒯
fore
\displaystyle\mathcal{T}_{\mathrm{fore}}
=
{
imagine
​
(
i
)
}
,
\displaystyle=\{\texttt{imagine}(i)\},
(4)
𝒯
ver
\displaystyle\mathcal{T}_{\mathrm{ver}}
=
{
verify
​
(
L
)
}
,
\displaystyle=\{\texttt{verify}(L)\},
(5)
𝒯
act
\displaystyle\mathcal{T}_{\mathrm{act}}
=
{
move_to
​
(
i
)
,
stop
​
(
)
}
.
\displaystyle=\{\texttt{move\_to}(i),\texttt{stop}()\}.
(6)
Perception tools normalize observations, foresight imagines candidate outcomes, verification provides target evidence, and action tools execute moves or terminate the episode. Perception is routed by the sensor configuration, and foresight can be enabled to inform waypoint selection. Compatible tool backends can be replaced through these interfaces while navigation decision weights remain unchanged.
Shared decision model.
We instantiate
𝒮
θ
\mathcal{S}_{\theta}
with Qwen3-VL
(
Bai et al., 2025
)
:
u
t
=
𝒮
θ
​
(
L
,
H
t
,
O
~
t
RGB
,
𝒲
t
,
E
t
fore
)
∈
𝒲
t
∪
{
Stop
}
.
u_{t}=\mathcal{S}_{\theta}\left(L,H_{t},\widetilde{O}_{t}^{\mathrm{RGB}},\mathcal{W}_{t},E_{t}^{\mathrm{fore}}\right)\in\mathcal{W}_{t}\cup\{\textsc{Stop}\}.
(7)
Here,
O
~
t
RGB
\widetilde{O}_{t}^{\mathrm{RGB}}
denotes the annotated cardinal RGB views. Depth supports waypoint proposal and local control. The benchmark stop check uses RGB grounding. The history
H
t
H_{t}
contains observations from previous waypoint boundaries, and
E
t
fore
E_{t}^{\mathrm{fore}}
pairs queried candidate identifiers with imagined future views when foresight is enabled and is empty otherwise. The model outputs a candidate identifier or
Stop
, rather than an open-ended plan. One checkpoint is trained with token-level supervision on mixed navigation tasks and reused across supported tasks, sensor configurations, and tool settings.
Action execution and stopping.
If
u
t
=
w
t
i
u_{t}=w_{t}^{i}
, the harness invokes
move_to
(
i
)
→
a
t
:
t
+
τ
=
π
local
(
O
t
,
w
t
i
)
.
\texttt{move\_to}(i)\rightarrow a_{t:t+\tau}=\pi_{\mathrm{local}}(O_{t},w_{t}^{i}).
(8)
The local controller turns toward the waypoint and advances until it is reached or replanning is required, with
τ
\tau
denoting the execution duration. If
u
t
=
Stop
u_{t}=\textsc{Stop}
and verification is enabled, the harness invokes
verify
(L): acceptance invokes
stop
() and ends the episode, while rejection executes the highest-scoring non-
Stop
waypoint from the same decision output. When verification is disabled,
Stop
directly ends the episode.
3.2
Perception Tools
In practice, robots differ in their sensing capabilities. Perception tools enable HoloNav-0 to reuse the same navigation weights across these configurations without retraining. Panorama reconstruction provides panoramic context from limited-field-of-view observations, while depth recovery estimates missing depth. For a forward-facing RGB camera, estimated depth supplies the geometry for panorama reconstruction. Native panoramic RGB-D observations are used directly to form
O
~
t
\widetilde{O}_{t}
. Otherwise, the harness invokes only the required perception tools.
Panorama reconstruction.
This tool reconstructs panoramic RGB-D observations from a single forward-facing RGB-D camera. HoloNav-0 fuses posed RGB-D observations into a colored point cloud and renders
N
=
12
N=12
heading-indexed views at the current position, retaining the current front view. Geometric rendering supplies RGB, nearest-surface depth, and validity masks
C
t
k
C_{t}^{k}
. When coverage is insufficient, an in-place active scan captures additional views, which are fused before rendering again. SEVA
(
Zhou et al., 2025
)
can complete residual RGB gaps using its pretrained generative prior, without changing the validity of unobserved geometry.
Depth recovery.
For panoramic RGB input without measured depth, HoloNav-0 uses DA3
(
Lin et al., 2026a
)
to jointly predict relative depth maps
{
D
^
t
k
}
k
=
0
N
−
1
\{\widehat{D}_{t}^{k}\}_{k=0}^{N-1}
from the
N
N
panoramic RGB views in a single forward pass. A shared scale derived from the median valid depth across the panorama avoids independent normalization across headings. The normalized maps replace the depth inputs to the frozen waypoint predictor, while the selector retains the original RGB observations.
3.3
Foresight Tool
The foresight tool imagines the front RGB view at a candidate waypoint before execution. We instantiate
ℱ
\mathcal{F}
with OmniRoam
(
Liu et al., 2026b
)
, a pretrained camera-controlled panoramic video model. Let
𝒱
t
\mathcal{V}_{t}
denote the observed RGB frames used for conditioning. For candidate
w
t
i
w_{t}^{i}
, the harness derives a camera trajectory
Γ
t
i
\Gamma_{t}^{i}
from the current camera pose and waypoint. OmniRoam conditions generation on
𝒱
t
\mathcal{V}_{t}
and the trajectory’s motion directions and displacement scale. The interface returns
imagine
​
(
i
)
→
I
^
t
+
1
i
=
Π
front
i
​
[
ℱ
⁡
(
𝒱
t
,
Γ
t
i
)
]
,
\texttt{imagine}(i)\rightarrow\widehat{I}_{t+1}^{\,i}=\Pi_{\mathrm{front}}^{\,i}\left[\mathcal{F}(\mathcal{V}_{t},\Gamma_{t}^{i})\right],
(9)
where
Π
front
i
\Pi_{\mathrm{front}}^{\,i}
extracts a perspective view from the generated panorama at the trajectory endpoint, aligned with the expected arrival heading. For queried candidates
ℐ
t
\mathcal{I}_{t}
, the evidence
E
t
fore
=
{
(
i
,
I
^
t
+
1
i
)
}
i
∈
ℐ
t
E_{t}^{\mathrm{fore}}=\{(i,\widehat{I}_{t+1}^{\,i})\}_{i\in\mathcal{I}_{t}}
pairs each imagined view with its waypoint index. These views provide semantic evidence for comparing candidate moves.
3.4
Verification Tool
The verification tool converts the instruction into a grounding query and localizes the target in the current observation through the following interface:
verify
​
(
L
)
→
E
t
ver
=
Ground
⁡
(
O
~
t
RGB
,
TargetParser
⁡
(
L
)
)
.
\texttt{verify}(L)\rightarrow E_{t}^{\mathrm{ver}}=\mathrm{Ground}\left(\widetilde{O}_{t}^{\mathrm{RGB}},\mathrm{TargetParser}(L)\right).
(10)
A Qwen3-based parser
(
Yang et al., 2025
)
extracts the target object and its descriptive constraints from
L
L
. LocateAnything
(
Wang et al., 2026b
)
then grounds the query in the current cardinal views and returns a target location and confidence.
A valid grounding confirms the proposed
Stop
.
If grounding fails, the agent select the highest-scoring waypoint to navigate to.
3.5
Data Collection and Training
Data Collection.
We collect navigation records from R2R-CE
(
Krantz et al., 2020
)
, RxR-CE
(
Ku et al., 2020
)
, ScaleVLN
(
Wang et al., 2023
)
, ObjectNav (HM3D/MP3D)
(
Yadav et al., 2023
;
Chang et al., 2017
)
, and OVON
(
Yokoyama et al., 2024b
)
. Native panoramic RGB-D inputs provide canonical observations for the fixed waypoint proposer during decision-model training. The simulator renders the arrival view at each queried candidate pose for Stage 1 and DAgger collection. Stage 2 uses these stored views. During closed-loop evaluation, the selected backend produces these views online using only observations available before the move and the proposed camera motion. Perception and verification tools are integrated afterward without further training of the decision model. The target is a teacher-selected candidate identifier or
Stop
, determined from the reference path or navigation goal.
Training Scheme.
We train the Qwen3-VL navigation decision model
𝒮
θ
\mathcal{S}_{\theta}
in two stages, both using token-level supervision of the target action on eight NVIDIA H20 GPUs.
Stage 1
fine-tunes the pretrained model on 1.1M standard training samples for 26 hours. Based on this model, we employ the DAgger
(
Ross et al., 2011
)
algorithm to collect 1.7M additional training samples.
Stage 2
jointly trains on the combined 2.8M standard and DAgger training samples for 60 hours. This stage restarts from the original pretrained Qwen3-VL checkpoint rather than continuing from the Stage 1 weights. Supplementary Section D.2 reports the results for each training mixture.
