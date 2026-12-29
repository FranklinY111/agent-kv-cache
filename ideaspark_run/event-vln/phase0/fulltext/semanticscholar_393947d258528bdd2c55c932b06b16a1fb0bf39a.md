# MaRSNav: Context-Aware Spatial Memory Retrieval and Revisable Task State for Continuous Vision-and-Language Navigation

paper_id: semanticscholar:393947d258528bdd2c55c932b06b16a1fb0bf39a
tier: T2
source_used: html_arxiv
warning: none

## Intro

Vision-and-language navigation (VLN) requires an embodied agent to follow a natural-language instruction through a previously unseen environment using only its visual observations
[
4
,
20
,
21
]
. Early VLN approaches developed task-specific policies for instruction following and navigation history encoding
[
12
,
15
,
10
]
. Recently, these tasks have advanced rapidly since pretrained vision-language models (VLMs) were adopted as navigation policies. The VLMs now enable agents to leverage rich semantic knowledge to act on free-form natural-language instructions directly from egocentric visual observations
[
47
,
46
,
11
,
37
]
.
Despite these advances, significant gap persists in long-horizon tasks where navigation decisions may depend on landmarks and spatial relationships encountered earlier but no longer visible in the current observations.
Existing approaches preserve historical information through compressed visual tokens
[
47
,
46
]
or geometry-aware visual representations
[
33
,
43
]
.
Incorporating historical observations into the VLM’s input sequence increases its length and the associated self-attention cost. In addition, the relevance of historical information depends on navigation instruction, current observations, and progress of the task. These considerations motivate an external memory mechanism that enables context-dependent retrieval of historical spatial information without expanding the VLM’s input sequence with past observations.
While spatial memory preserves information about previously observed regions, following a multi-stage instruction also requires tracking which subtasks have been completed. Existing studies generally fall into two categories. One approaches infer task progress from observation history or estimate it through an auxiliary prediction objective
[
25
]
. The other introduces Chain-of-Thought (CoT)
[
41
,
17
,
50
]
, forcing the model to reason and generalize based on information to determine task progress. An explicit task state can maintain a record of completed and remaining subtasks across navigation decisions. However, as this state relies on the model’s own predictions, incorrect completion estimates may persist and affect subsequent decisions. Effective task-state tracking therefore requires not only maintaining progress information but also revising previous estimates when new visual evidence indicates an error.
To address these challenges, we propose
MaRSNav
, a continuous vision-and-language navigation framework that integrates external spatial memory with persistent and revisable task-state tracking.
A frozen geometry encoder extracts spatial features from recent multi-view observations
[
30
]
, which the VLM accesses through decoder-level cross-attention
[
1
]
, conditioned on the navigation instruction, current observations, and previously maintained task state.
This design enables the VLM to retrieve historical spatial information without incorporating past image tokens into its input sequence.
Meanwhile, the VLM maintains an ordered subtask plan, updating the completion status at each decision and carrying the revised state forward.
To prevent inaccurate progress estimates from propagating, we perturb the input task state during training while supervising the correct state, encouraging the model to revise earlier predictions based on visual evidence.
The resulting spatial and task context also guides navigation planning, where specialised prediction heads jointly generate an image-space waypoint
[
37
]
and a local path.
An auxiliary future-feature prediction objective, supervised by a frozen V-JEPA 2 encoder
[
5
]
, further supports representation learning during training.
During execution, a controller follows the predicted path, while the VLM periodically replans using updated observations and task state.
Without additional navigation training data beyond R2R-CE and RxR-CE demonstrations
[
20
,
21
]
, MaRSNav achieves success rates of
65.4
%
65.4\%
and
66.5
%
66.5\%
on their respective val-unseen splits.
In summary, the main contributions of this paper include:
•
A context-aware spatial memory retrieval scheme that constructs external spatial memory from multi-view history using a frozen geometry encoder and enables the VLM to retrieve relevant historical spatial information through decoder-level cross-attention, without adding historical image tokens to its input sequence.
•
A task progress tracking mechanism that maintains a record of completed and remaining subtasks across navigation decisions, with state perturbation during training to encourage correction of inaccurate progress estimates using visual evidence.
•
A joint prediction and supervision design that integrates task-progress updating, waypoint localisation, and local trajectory prediction within a unified VLM architecture, supported by auxiliary future-latent supervision.

## Method

Figure 1
:
MaRSNav.
(a)
Historical multi-view observations form an external
spatial memory, while the VLM processes the instruction, the subtask
state, and the current views. Injected decoder layers read the memory
before self-attention. 4D RoPE rotates the memory keys only.
Future (
F
F
), waypoint (
W
W
), and action (
A
A
) queries serve the
auxiliary future-feature loss, waypoint grounding, and local
trajectory regression. The waypoint and trajectory are read out in
one forward pass over the prompt. The structured answer is then
decoded autoregressively. The Future Head and the frozen V-JEPA 2
encoder (ViT) are used only during training.
ℒ
wp
\mathcal{L}_{\rm wp}
sums a view classification loss (CE) and a
squared pixel error (L2). In
ℒ
act
\mathcal{L}_{\rm act}
, L1 supervises
normalized increments and L2 denotes unsquared path and endpoint
distances.
(b)
The role-aware mask controls information flow among
the input context, the role queries, and the answer tokens.
3.1
Overview
MaRSNav pairs a VLM that reasons over the current views with a frozen
VGGT
[
30
]
geometry model that remembers the past. The overview model architecture is shown in
Fig.
1
(a).
At a decision made at environment step
t
t
, it receives the instruction
ℐ
\mathcal{I}
, the current left, center, and right RGB views
O
t
O_{t}
, the
subtask state
s
t
s_{t}
, and a sampled observation history
ℋ
t
\mathcal{H}_{t}
.
Qwen3-VL-4B
[
6
]
processes
ℐ
\mathcal{I}
,
s
t
s_{t}
, and
O
t
O_{t}
, while
ℋ
t
\mathcal{H}_{t}
enters only through the spatial memory
(
Sec.
3.2
).
Learnable role queries appended to the prompt are read out as an
image-space waypoint and a local trajectory in a single forward pass
over the prompt (
Sec.
3.4
). The language head then
decodes a structured answer that updates
the subtask state from the same key-value cache, which is shown in
Sec.
3.3
.
3.2
Spatial Memory
Construction.
We sample eight timepoints at a stride of four environment steps, each
with left, center, and right views and including the current
observation. Missing early observations repeat the initial frame.
A frozen VGGT-
Ω
\Omega
[
30
]
encodes these views
jointly.
From layers
ℛ
=
{
4
,
11
,
17
,
23
}
\mathcal{R}=\{4,11,17,23\}
we take its features
G
t
(
r
)
G_{t}^{(r)}
, drop the camera tokens, and keep the register and patch
tokens of every view.
The
Ω
\Omega
Layer Fusion normalizes and projects each layer
independently and concatenates them along channels:
M
t
=
Flatten
n
,
p
⁡
[
Concat
r
∈
ℛ
P
r
​
(
LN
r
⁡
(
G
t
(
r
)
)
)
]
M_{t}=\operatorname{Flatten}_{n,p}\!\left[\mathop{\operatorname{Concat}}_{r\in\mathcal{R}}P_{r}\!\left(\operatorname{LN}_{r}(G_{t}^{(r)})\right)\right]
(1)
where
n
n
indexes views,
p
p
indexes tokens, and
P
r
P_{r}
is a learned
linear projection.
View- and time-aware keys.
Each decoder layer
ℓ
\ell
that reads the memory normalizes the
i
i
-th
memory token,
m
i
ℓ
=
LN
M
ℓ
⁡
(
M
t
,
i
)
m_{i}^{\ell}=\operatorname{LN}_{M}^{\ell}(M_{t,i})
, and projects
it with learned matrices
W
K
ℓ
W_{K}^{\ell}
and
W
V
ℓ
W_{V}^{\ell}
to a key and a value:
K
i
ℓ
=
RoPE
ρ
i
⁡
(
m
i
ℓ
​
W
K
ℓ
)
,
V
i
ℓ
=
m
i
ℓ
​
W
V
ℓ
.
K_{i}^{\ell}=\operatorname{RoPE}_{\rho_{i}}(m_{i}^{\ell}W_{K}^{\ell}),\qquad V_{i}^{\ell}=m_{i}^{\ell}W_{V}^{\ell}.
(2)
Here
ρ
i
=
(
v
i
,
τ
i
,
h
i
,
w
i
)
\rho_{i}=(v_{i},\tau_{i},h_{i},w_{i})
is the view, timepoint, patch row,
and patch column of token
i
i
(
ρ
i
=
𝟎
\rho_{i}=\mathbf{0}
for VGGT’s register tokens),
and
RoPE
ρ
i
\operatorname{RoPE}_{\rho_{i}}
is a four-axis rotary position
encoding (4D RoPE) that rotates pairs of key channels by angles
proportional to these coordinates, one group of channels per axis.
Queries and values are not rotated, as the querying tokens have no
position in this grid.
We insert cross-attention to
(
K
ℓ
,
V
ℓ
)
(K^{\ell},V^{\ell})
in decoder layers 3–20
of 36 (zero-based), after Qwen3-VL’s initial DeepStack visual
integrations
[
6
]
.
Each injected layer first reads the memory and then applies
self-attention (both choices are ablated in our experiments), so retrieved evidence is exchanged among tokens within
the layer and conditions the retrieval of the next.
Every position
j
j
, whether text, image, or role query, queries the
memory with its own normalized hidden state
h
¯
j
ℓ
\bar{h}_{j}^{\ell}
:
h
j
ℓ
←
h
j
ℓ
+
Attn
⁡
(
h
¯
j
ℓ
​
W
Q
ℓ
,
K
ℓ
,
V
ℓ
)
​
W
O
ℓ
,
h_{j}^{\ell}\leftarrow h_{j}^{\ell}+\operatorname{Attn}\bigl(\bar{h}_{j}^{\ell}W_{Q}^{\ell},\,K^{\ell},\,V^{\ell}\bigr)W_{O}^{\ell},
(3)
where
Attn
\operatorname{Attn}
is scaled dot-product attention and
W
O
ℓ
W_{O}^{\ell}
is initialized to zero, so the residual is inactive at the
start of training without a gate.
The query has no position of its own. What it retrieves depends on
h
j
ℓ
h_{j}^{\ell}
, which by layer 3 has already attended to the tokens before
it: the instruction and the subtask state for image tokens, and
additionally the current views for role queries.
Retrieval is context-aware in this sense.
3.3
Subtask State
State and answer format.
The subtask state
s
t
s_{t}
is a short text: an ordered plan of subtasks,
each marked finished or unfinished.
At every decision the model receives
s
t
s_{t}
and outputs a structured
answer with three fields:
progress
(the indices of finished and unfinished subtasks),
action
(a movement sequence, look-down, or stop), and
direction
(the target view and pixel coordinates, when available).
The first answer additionally writes the plan, and the plan with the
updated progress is carried to the next decision.
The answer is trained with next-token cross-entropy
ℒ
text
\mathcal{L}_{\rm text}
on answer tokens only.
All supervision is derived from the R2R-CE and RxR-CE training episodes.
No additional trajectories are collected.
Qwen3.7
Plus and Max
splits each
instruction into an ordered list of subtasks and marks the frame of the
expert trajectory at which each subtask is completed. We treat this
boundary as a window of
±
3
\pm 3
frames.
At step
t
t
, the subtasks completed before
t
t
are marked finished,
which gives
s
t
s_{t}
and the progress target.
The waypoint target is the expert-path position
projected into the current views with
the simulator’s camera model, and its view label is the view in which it
falls.
The label is
no-goal
when the projection lies outside all views
or during a turning maneuver such as turning around, and
down
follows the look-down rule of DualVLN
[
37
]
.
The policy itself never receives depth or camera parameters.
During training, the carried state is the ground-truth state of the
previous decision. At inference it is the model’s own earlier output, so
an error in it would be fed back unchanged.
We therefore draw each training sample under one of four prompt
variants.
One asks the model to write the plan itself, as it must at the first
decision.
The other three provide the plan with a clean state, a lightly perturbed
state, or a heavily perturbed state
, while the observations, the action targets,
and the target state stay unchanged.
Under perturbation the model must recover the correct state from the
instruction, the current views, and the spatial memory, which makes its
progress output depend on what it observes rather than copy what it
carries.
3.4
Role Queries and Readout
Learnable future (
F
F
), waypoint (
W
W
), and action (
A
A
) queries are
placed after the prompt and before the answer tokens (
T
T
).
The attention mask is shown in
Fig.
1
(b), where
I
I
is the
text prefix and
O
O
the current observation context (image tokens and
interleaved view text). It is the same in training and inference.
Role queries cannot read answer tokens, so teacher-forced answers never
leak into them.
Future queries read the context and one another but not
W
W
or
A
A
.
Waypoint queries additionally read
F
F
, and action queries read
F
F
and
W
W
, with causal attention inside the
W
W
and
A
A
blocks.
Like all positions, role queries also read the spatial memory directly.
Following DualVLN’s pixel-goal grounding
[
37
]
, the local
target is an image-space waypoint.
An attention-pooling readout over the normalized final waypoint states
H
t
W
H_{t}^{W}
, followed by an MLP, predicts view logits
y
^
t
\hat{y}_{t}
over
{left, center, right, down, no-goal, stop} and normalized pixel
coordinates
u
^
t
\hat{u}_{t}
.
ℒ
wp
=
CE
⁡
(
y
^
t
,
y
t
∗
)
⏟
ℒ
view
+
MSE
valid
⁡
(
u
^
t
,
u
t
∗
)
⏟
ℒ
uv
,
\mathcal{L}_{\rm wp}=\underbrace{\operatorname{CE}(\hat{y}_{t},y_{t}^{*})}_{\mathcal{L}_{\rm view}}+\underbrace{\operatorname{MSE}_{\rm valid}(\hat{u}_{t},u_{t}^{*})}_{\mathcal{L}_{\rm uv}},
(4)
where no-goal and stop targets are excluded from
ℒ
uv
\mathcal{L}_{\rm uv}
.
As in DualVLN
[
37
]
, when the answer requests a look-down, a downward view
replaces the center image and waypoint grounding is rerun. The spatial
memory keeps its horizontal views.
The Action Head is a three-layer transformer decoder that attends to the
concatenated states
[
H
t
W
;
H
t
A
]
[H_{t}^{W};H_{t}^{A}]
and regresses, in one pass,
N
=
15
N=15
increments
a
i
=
(
Δ
​
x
i
,
Δ
​
y
i
,
Δ
​
ψ
i
)
a_{i}=(\Delta x_{i},\Delta y_{i},\Delta\psi_{i})
in the agent frame
at prediction time (
x
x
forward,
y
y
left).
Targets follow the expert path toward the waypoint, resampled at about
0.2
0.2
m up to
3
3
m and padded with zero increments after arrival.
Because the waypoint already fixes the local goal, the remaining motion
is short-range, and we regress it deterministically without iterative
sampling.
With
a
~
i
\tilde{a}_{i}
the per-component normalized increments and
p
^
i
=
∑
j
≤
i
a
^
j
,
x
​
y
\hat{p}_{i}=\sum_{j\leq i}\hat{a}_{j,xy}
the accumulated positions,
ℒ
Δ
\displaystyle\mathcal{L}_{\Delta}
=
1
3
​
N
​
∑
i
=
1
N
‖
a
~
^
i
−
a
~
i
∗
‖
1
,
\displaystyle=\tfrac{1}{3N}\textstyle\sum_{i=1}^{N}\|\hat{\tilde{a}}_{i}-\tilde{a}^{*}_{i}\|_{1},
(5)
ℒ
path
\displaystyle\mathcal{L}_{\rm path}
=
1
N
​
∑
i
=
1
N
‖
p
^
i
−
p
i
∗
‖
2
,
\displaystyle=\tfrac{1}{N}\textstyle\sum_{i=1}^{N}\|\hat{p}_{i}-p^{*}_{i}\|_{2},
ℒ
end
\displaystyle\mathcal{L}_{\rm end}
=
‖
p
^
N
−
p
N
∗
‖
2
,
\displaystyle=\|\hat{p}_{N}-p^{*}_{N}\|_{2},
ℒ
act
\displaystyle\mathcal{L}_{\rm act}
=
2
​
ℒ
Δ
+
2
​
ℒ
path
+
0.5
​
ℒ
end
\displaystyle=2\mathcal{L}_{\Delta}+2\mathcal{L}_{\rm path}+0.5\mathcal{L}_{\rm end}
averaged over the batch. The path and endpoint terms are unsquared
distances in meters.
These gradients reach the waypoint states, the decoder, and the spatial
memory cross-attention.
Auxiliary future-latent loss.
The waypoint and trajectory targets supervise only a few numbers per
decision.
To give the memory read a denser signal, the future queries predict the
features of an upcoming view: what the agent will see after it advances
depends on the layout ahead more than on the appearance of the current
views, and the spatial memory is where layout is encoded explicitly.
A shared MLP maps the normalized states
H
t
F
H_{t}^{F}
to a
16
×
16
16{\times}16
feature grid
Z
^
t
\hat{Z}_{t}
, and a frozen V-JEPA 2 encoder
E
E
[
5
]
provides the target from the center view
o
c
o^{\rm c}
,
k
k
steps ahead:
ℒ
fut
=
MAE
valid
⁡
(
Z
^
t
,
sg
⁡
[
E
⁡
(
o
t
+
k
c
)
]
)
\mathcal{L}_{\rm fut}=\operatorname{MAE}_{\rm valid}\!\bigl(\hat{Z}_{t},\,\operatorname{sg}[E(o^{\rm c}_{t+k})]\bigr)
(6)
where
sg
\operatorname{sg}
stops gradients.
The offset
k
k
is the frame associated with the waypoint when available
and three steps otherwise. Stop samples use the current frame, and
missing targets are masked.
The loss acts in latent space and is purely auxiliary: nothing is
decoded to pixels, the Future Head is discarded at inference, and only
the future queries remain, whose states the waypoint and action queries
read through the role-aware mask.
3.5
Training and Execution
The full objective is
ℒ
=
1.5
​
ℒ
text
+
2
​
ℒ
wp
+
0.5
​
ℒ
fut
+
ℒ
act
,
\mathcal{L}=1.5\,\mathcal{L}_{\rm text}+2\,\mathcal{L}_{\rm wp}+0.5\,\mathcal{L}_{\rm fut}+\mathcal{L}_{\rm act},
(7)
with each term averaged over its valid targets.
Training has two stages: the first omits the action branch and uses
ℒ
text
\mathcal{L}_{\rm text}
,
ℒ
wp
\mathcal{L}_{\rm wp}
, and
ℒ
fut
\mathcal{L}_{\rm fut}
. The second adds the action queries and the
Action Head and optimizes all terms.
VGGT-
Ω
\Omega
, the VLM vision backbone, and the V-JEPA 2 encoder stay
frozen. The decoder, the visual merger, and the added modules are
trained. In inference, a controller follows the predicted XY path using measured poses, the history is updated after each action, and the model is
queried again after at most three environment actions.
Structured outputs handle the initial discrete movement, the no-goal
fallback, look-down refinement, and stopping.
Table 1
:
Comparison on VLN-CE val-unseen.
Pano.
: panoramic or multi-camera input.
S.RGB
: a single RGB camera.
External data
: training samples beyond the R2R-CE and RxR-CE training splits
(
e.g
.
, ScaleVLN, DAgger rollouts, question answering), listed for RGB-only methods
following
[
43
,
48
]
. n/r: not reported.
Best results are in
blue bold
, second best in
bold
.
Observation
R2R-CE Val-Unseen
RxR-CE Val-Unseen
External
Method
Pano.
Odo.
Depth
S.RGB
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
data
HPN+DN
[
18
]
✓
✓
✓
6.31
40.0
36.0
34.0
–
–
–
–
CMA
[
14
]
✓
✓
✓
6.20
52.0
41.0
36.0
8.76
26.5
22.1
–
VLN
↻
\circlearrowright
BERT
[
14
]
✓
✓
✓
5.74
53.0
44.0
39.0
8.98
27.0
22.6
–
Sim2Sim
[
19
]
✓
✓
✓
6.07
52.0
43.0
36.0
–
–
–
–
GridMM
[
35
]
✓
✓
✓
5.11
61.0
49.0
41.0
–
–
–
–
DreamWalker
[
28
]
✓
✓
✓
5.53
59.0
49.0
44.0
–
–
–
–
Reborn
[
3
]
✓
✓
✓
5.40
57.0
50.0
46.0
5.98
48.6
42.0
–
ETPNav
[
2
]
✓
✓
✓
4.71
65.0
57.0
49.0
5.64
54.7
44.8
–
ScaleVLN
[
36
]
✓
✓
✓
4.80
–
55.0
51.0
–
–
–
–
HNR
[
34
]
✓
✓
✓
4.42
67.0
61.0
51.0
5.50
56.3
46.7
–
AG-CMTP
[
8
]
✓
✓
✓
7.90
39.0
23.0
19.0
–
–
–
–
R2R-CMTP
[
8
]
✓
✓
✓
7.90
38.0
26.4
22.7
–
–
–
–
InstructNav
[
24
]
✓
✓
✓
6.89
–
31.0
24.0
–
–
–
–
AO-Planner
[
7
]
✓
✓
5.55
59.0
47.0
33.0
7.06
43.3
30.5
–
Seq2Seq
[
20
]
✓
✓
7.77
37.0
25.0
22.0
12.10
13.9
11.9
–
CMA
[
20
]
✓
✓
7.37
40.0
32.0
30.0
–
–
–
–
LAW
[
27
]
✓
✓
✓
6.83
44.0
35.0
31.0
10.90
8.0
8.0
–
CM2
[
13
]
✓
✓
✓
7.02
41.5
34.3
27.6
–
–
–
–
WS-MGMap
[
9
]
✓
✓
✓
6.28
47.6
38.9
34.3
–
–
–
–
Dynam3D
[
33
]
✓
✓
✓
5.34
62.1
52.9
45.7
–
–
–
–
D3D-VLP
[
32
]
✓
✓
✓
4.73
67.2
61.3
56.1
–
–
–
–
NaVid
[
47
]
✓
5.47
49.1
37.4
35.9
–
–
–
953K
Uni-NaVid
[
46
]
✓
5.58
53.3
47.0
42.7
6.24
48.7
40.9
3577K
NaVILA
[
11
]
✓
5.22
62.5
54.0
49.0
6.77
49.3
44.0
13132K
DecoVLN
[
40
]
✓
5.01
63.5
56.3
50.5
5.73
54.2
46.3
>
>
180K
StreamVLN
[
38
]
✓
4.98
64.2
56.9
51.9
6.22
52.9
46.0
∼
\sim
26330K
NavFoM (single view)
[
45
]
✓
5.01
64.9
56.2
51.2
5.51
57.4
49.4
∼
\sim
10480K
JanusVLN (0K)
[
43
]
✓
5.17
58.0
52.8
49.2
6.46
51.4
44.3
0K
JanusVLN
[
43
]
✓
4.78
65.2
60.5
56.8
6.06
56.2
47.5
10692K
DualVLN
[
37
]
✓
4.05
70.7
64.3
58.5
4.58
61.4
51.8
∼
\sim
11000K
CorrectNav
[
42
]
✓
4.24
67.5
65.1
62.3
4.09
69.3
63.3
>
>
240K
NavFoM
[
45
]
✓
4.61
72.1
61.7
55.3
4.74
64.4
56.2
∼
\sim
10480K
OmniNav
[
41
]
✓
3.74
74.6
69.5
66.1
3.77
73.6
62.0
∼
\sim
11400K
Ours
✓
4.35
71.4
65.4
60.7
4.69
66.5
55.7
0K
