# GlanceNav: Efficient Vision-and-Language Navigation with Streaming Memory and Counterfactual Rewind

paper_id: semanticscholar:e46d97a638b7831a7220bd848f737edfecd1d99d
tier: T2
source_used: html_arxiv
warning: none

## Intro

Vision-and-language navigation in continuous environments (VLN-CE)
[
3
,
18
,
20
]
asks an agent to follow a natural-language instruction through an unseen building, using only its egocentric observations.
Multimodal large language models (MLLMs) now power most strong VLN-CE agents
[
50
,
49
,
5
,
40
,
48
]
.
Many of them treat navigation as video question answering (
Fig.
1
a): at every step, they sample a fixed number of past frames, typically eight, and encode them again together with the current view.
This design has two problems.
The first is the memory: each frame is processed once for every later decision that samples it, the policy cannot see what falls outside the sample, and every decision is trained as a separate sample.
Streaming navigators avoid re-encoding by caching the key-value (KV) states of past observations
[
40
,
56
]
.
A full cache, however, grows linearly with the episode, so these methods bound it with sliding windows and pruned or compressed memories.
Bounding the cache fixes the cost but not the memory: eviction is final, and whatever leaves the cache is invisible to every later decision.
The second problem is how the agent learns from its own mistakes.
Beyond DAgger
[
27
]
, recent navigators are fine-tuned with outcome-based reinforcement learning (RL) such as GRPO
[
30
,
55
]
, which gives one scalar to all of the roughly one hundred decisions of a rollout and learns mostly from instructions on which some rollouts succeed and others fail, which become rarer as the policy improves.
We therefore ask:
can a navigator encode each frame only once, at a constant cost per step, and still remember what matters and learn efficiently from its own mistakes?
Hybrid MLLMs
[
45
,
11
,
26
]
remove the need to choose between cost and memory.
Most of their layers are Gated DeltaNet (GDN) layers, which fold every token into a fixed-size recurrent state, and only a few are softmax attention.
The whole episode is therefore always summarized in the state. The summary is lossy, so the few attention layers still need exact tokens, but only as a complement.
The memory question thus changes from which part of the history to keep to which few frames should
also
be kept exactly.
GlanceNav (
Fig.
1
b) answers this question with the state itself.
Its attention layers see a window of the most recent observations and a small bank of older
keyframes
, selected by a
state-change score
: the relative change that a frame causes in the recurrent state of the GDN layer below. A frame that the state already predicts changes it little, whereas a frame with new content, such as a new room, changes it more and is kept.
The score has no parameters.
Two properties follow.
The memory has a constant size: each frame is encoded once, and a step costs the same throughout an episode.
It is also causal: keyframes are selected from the past only, so the memory of every step can be built inside one forward pass over an episode, and GlanceNav is trained on whole episodes with its test-time memory instead of on isolated decisions.
The constant size also addresses the second problem: a snapshot of the agent’s entire memory takes 136 MiB and 1.4 ms to copy, at any step, so a rollout can be rewound to any earlier decision.
Our Counterfactual Rewind (CoRe) detects when a rollout starts to move away from the goal, restores the simulator and the agent’s memory at the rollout’s closest approach to the goal, lets a shortest-path expert redo a few actions, and lets the policy finish.
The difference in outcome between this branch and the original rollout then credits the policy’s continuation, and the expert’s actions only when the branch did better.
A drifting rollout thus yields a contrast between two outcomes from the same state, instead of one scalar for the whole episode.
We train GlanceNav in three stages, using only the R2R-CE and RxR-CE training splits: episode-level supervised fine-tuning (SFT), DAgger, and CoRe on 1,000 instructions.
With a 4B backbone, GlanceNav reaches 71.9% success rate (SR) on R2R-CE val-unseen and 73.6% on RxR-CE (
Fig.
1
c,
Tab.
1
).
On R2R-CE, this is 9.1 points above the best previous single-RGB method trained without external data, and among all single-RGB methods that we compare with, only an 8B model trained with additional data scores higher.
GlanceNav runs at 104 ms per step, less than half the step time of a step-wise navigator with a backbone of the same size (
Tab.
3
).
Our contributions are:
•
We propose a constant-size streaming memory for hybrid MLLM navigators, which keeps keyframes selected by a parameter-free state-change score, and an episode-level training scheme that matches deployment and encodes
8.6
×
8.6\times
fewer frames than step-wise training.
•
We propose Counterfactual Rewind, an RL method that branches from a rollout’s closest approach to the goal using an
𝒪
⁡
(
1
)
\mathcal{O}(1)
memory snapshot, and credits the expert’s corrections and the policy’s continuation by their counterfactual outcome. One pass over 1,000 instructions adds 8.2 SR to the DAgger-trained policy, against 3.1 for GRPO on the same instructions (
Sec.
4.4
).
•
With a 4B backbone and no external training data, GlanceNav reaches 71.9% and 73.6% SR on R2R-CE and RxR-CE val-unseen at a constant 104 ms per step.

## Method

3.1  Preliminaries
Task Formulation.
Given a natural-language instruction
I
I
, the agent navigates using egocentric RGB observations
o
t
o_{t}
received at each time step
t
t
. It selects an action
a
t
a_{t}
from
𝒜
=
{
FORWARD
,
LEFT
,
RIGHT
,
STOP
}
\mathcal{A}=\{\texttt{FORWARD},\texttt{LEFT},\texttt{RIGHT},\texttt{STOP}\}
according to a policy
π
θ
(
a
t
∣
I
,
o
1
:
t
,
a
1
:
t
−
1
)
\pi_{\theta}(a_{t}\mid I,o_{1:t},a_{1:t-1})
. Navigation succeeds when the agent issues
STOP
within a predefined radius of the goal. We consider an RGB-only setting without access to depth, odometry, or panoramic observations.
Figure 2:
Overview of GlanceNav.
(a)
Each frame is encoded once. GDN layers update recurrent states, while attention retains the instruction prefix
𝒫
\mathcal{P}
, recent steps, and selected keyframes within a fixed memory budget.
(b)
Frames are scored once by their relative recurrent-state change
δ
s
\delta_{s}
(
Eq.
2
). On leaving the recent window, they compete for a layer-specific top-
F
F
bank.
(c)
CoRe (training only). After the main rollout ends, CoRe restores the pose and full memory at
k
⋆
k^{\star}
, the closest checkpoint before the first drift trigger
t
†
t^{\dagger}
. An expert supplies at most
H
H
corrective actions before the policy resumes. The branch–main return difference,
R
b
−
R
m
R_{b}-R_{m}
, determines positive-only expert credit and signed policy credit.
Backbone.
We build on a hybrid MLLM
[
26
]
. A frozen vision encoder maps each frame to
N
v
N_{v}
visual tokens. The language model stacks
N
N
blocks, each made of several GDN layers
[
45
]
followed by one softmax-attention layer, so every attention layer sits directly above a GDN layer.
Each GDN head keeps a matrix state
S
∈
ℝ
d
k
×
d
v
S\in\mathbb{R}^{d_{k}\times d_{v}}
and updates it at every token
i
i
with the gated delta rule
S
i
=
α
i
​
S
i
−
1
+
β
i
​
k
i
​
e
i
⊤
,
e
i
=
v
i
−
α
i
​
S
i
−
1
⊤
​
k
i
,
S_{i}=\alpha_{i}S_{i-1}+\beta_{i}\,k_{i}e_{i}^{\top},\qquad e_{i}=v_{i}-\alpha_{i}S_{i-1}^{\top}k_{i},
(1)
where
α
i
∈
(
0
,
1
)
\alpha_{i}\in(0,1)
is a data-dependent decay,
β
i
∈
(
0
,
1
)
\beta_{i}\in(0,1)
a write strength,
k
i
k_{i}
a normalized key, and
e
i
e_{i}
the part of the value
v
i
v_{i}
that the decayed state does not predict.
Token stream.
An episode is one token stream
x
=
[
𝒫
;
𝒢
1
;
𝒢
2
;
…
]
x=[\mathcal{P};\mathcal{G}_{1};\mathcal{G}_{2};\dots]
.
The prefix
𝒫
\mathcal{P}
holds the system prompt and the instruction.
The step group
𝒢
t
\mathcal{G}_{t}
holds the visual tokens of
o
t
o_{t}
and the response
r
t
r_{t}
,
i.e
.
the action as text.
At test time,
r
t
r_{t}
is decoded greedily and appended to the stream, so the agent sees its own past actions.
3.2  Streaming memory
At step
t
t
, only the tokens of
𝒢
t
\mathcal{G}_{t}
pass through the model.
What they can see is defined by a memory with three parts (
Fig.
2
a).
Recurrent state.
The GDN states are carried through the whole episode and are never evicted. They summarize every observation in a fixed-size state, whatever the episode length.
Recent window.
Each attention layer keeps the exact KV rows of
𝒫
\mathcal{P}
and of the
W
W
most recent groups, with their visual and action tokens.
Keyframe bank.
When a group leaves the window, its action tokens are dropped and its
N
v
N_{v}
visual rows become a candidate for the bank
ℬ
(
ℓ
)
\mathcal{B}^{(\ell)}
of each attention layer
ℓ
\ell
, which holds at most
F
F
frames.
We rank frames by how much they changed the recurrent state of the GDN layer directly below
ℓ
\ell
(
Fig.
2
b).
Let
[
b
s
,
e
s
]
[b_{s},e_{s}]
be the token span of observation
s
s
and
S
i
S_{i}
the state of that GDN layer (all heads) after token
i
i
. The
state-change score
of frame
s
s
is
δ
s
(
ℓ
)
=
‖
S
e
s
−
S
b
s
−
1
‖
F
max
⁡
(
‖
S
b
s
−
1
‖
F
,
ε
ℓ
)
,
\delta^{(\ell)}_{s}=\frac{\left\lVert S_{e_{s}}-S_{b_{s}-1}\right\rVert_{F}}{\max\big(\left\lVert S_{b_{s}-1}\right\rVert_{F},\ \varepsilon_{\ell}\big)},
(2)
where
ε
ℓ
\varepsilon_{\ell}
is a small constant that only matters for the first frames, when the state is still small.
The score is computed once, when the frame is encoded.
The bank keeps the
F
F
frames of
ℬ
(
ℓ
)
∪
{
s
}
\mathcal{B}^{(\ell)}\cup\{s\}
with the highest scores, and the other frame is deleted.
Kept rows retain their original positions, so nothing is re-encoded.
A query of step
t
t
in attention layer
ℓ
\ell
attends to
𝒱
t
(
ℓ
)
=
𝒫
∪
ℬ
t
(
ℓ
)
∪
𝒢
t
−
W
+
1
∪
⋯
∪
𝒢
t
,
\mathcal{V}^{(\ell)}_{t}=\mathcal{P}\,\cup\,\mathcal{B}^{(\ell)}_{t}\,\cup\,\mathcal{G}_{t-W+1}\cup\dots\cup\mathcal{G}_{t},
(3)
causally within
𝒢
t
\mathcal{G}_{t}
. Each attention layer has its own bank, because useful frames may differ across depth.
What the score measures.
Unrolling
Eq.
1
over a frame gives, for each head,
S
e
−
S
b
−
1
=
(
A
−
1
)
​
S
b
−
1
⏟
forgetting
+
∑
i
=
b
e
α
¯
i
​
β
i
​
k
i
​
e
i
⊤
⏟
new writes
,
S_{e}-S_{b-1}=\underbrace{(A-1)\,S_{b-1}}_{\text{forgetting}}+\underbrace{\textstyle\sum_{i=b}^{e}\bar{\alpha}_{i}\,\beta_{i}\,k_{i}e_{i}^{\top}}_{\text{new writes}},
(4)
with
A
=
∏
i
=
b
e
α
i
A=\prod_{i=b}^{e}\alpha_{i}
and
α
¯
i
=
∏
j
=
i
+
1
e
α
j
\bar{\alpha}_{i}=\prod_{j=i+1}^{e}\alpha_{j}
.
A frame scores high if the state could not predict it (large residuals
e
i
e_{i}
are written) or if it makes the state forget, as at a room transition. A frame that the state already explains scores low.
The score measures the net effect of both terms, a heuristic for how much new content a frame carries.
Constant cost.
Each step processes only the tokens of one group. Attention reads at most
|
𝒫
|
+
F
​
N
v
+
W
​
g
max
|\mathcal{P}|+FN_{v}+W\,g_{\max}
rows per layer, where
g
max
g_{\max}
is the size of the largest group, and the GDN state has a fixed size.
The cost per step therefore does not grow with
t
t
(
Tab.
3
).
Inference.
Algorithm
1
summarizes one decision of GlanceNav.
δ
s
\delta_{s}
𝒫
\mathcal{P}
1
2
3
4
5
6
7
8
9
t
=
1
t{=}1
t
=
2
t{=}2
t
=
3
t{=}3
t
=
4
t{=}4
t
=
5
t{=}5
t
=
6
t{=}6
t
=
7
t{=}7
t
=
8
t{=}8
t
=
9
t{=}9
key step
prefix
𝒫
\mathcal{P}
keyframe bank (top-
F
F
by
δ
\delta
)
recent window
current step (causal)
not visible
Figure 3:
Attention mask of episode-level training
for one attention layer (schematic,
W
=
3
W{=}3
,
F
=
2
F{=}2
). Row
t
t
shows the groups that step
t
t
attends to. A group that leaves the window competes for the bank with its state-change score
δ
s
\delta_{s}
(top), so every row is known before the layer runs, and one forward pass trains all steps of the episode with the memory used at test time.
Algorithm 1
One GlanceNav decision at step
t
t
1:
GDN states, per-layer KV rows of
𝒫
\mathcal{P}
,
ℬ
(
ℓ
)
\mathcal{B}^{(\ell)}
and
𝒢
t
−
W
:
t
−
1
\mathcal{G}_{t-W:t-1}
; image
o
t
o_{t}
2:
if
t
>
W
t>W
then
⊳
\triangleright
step
s
=
t
−
W
s=t{-}W
leaves the window
3:
for
each attention layer
ℓ
\ell
do
4:
ℬ
(
ℓ
)
←
TopF
δ
(
ℓ
)
​
(
ℬ
(
ℓ
)
∪
{
visual rows of
​
𝒢
s
}
)
\mathcal{B}^{(\ell)}\leftarrow\mathrm{TopF}_{\delta^{(\ell)}}\big(\mathcal{B}^{(\ell)}\cup\{\text{visual rows of }\mathcal{G}_{s}\}\big)
5:
delete the action rows of
𝒢
s
\mathcal{G}_{s}
and the rejected frame
6:
end
for
7:
end
if
8:
encode
o
t
o_{t}
with the vision encoder
⊳
\triangleright
once
9:
append the observation tokens through all layers; GDN states update, attention reads
𝒱
t
(
ℓ
)
\mathcal{V}^{(\ell)}_{t}
(
Eq.
3
)
10:
store
δ
t
(
ℓ
)
\delta^{(\ell)}_{t}
for all attention layers (
Eq.
2
)
11:
decode
r
t
r_{t}
greedily, append it,
return
a
t
=
parse
⁡
(
r
t
)
a_{t}=\mathrm{parse}(r_{t})
3.3  Training
Episode-level training.
The scores of a frame depend only on tokens up to that frame, and the bank is a deterministic function of past scores.
The visible sets
𝒱
t
(
ℓ
)
\mathcal{V}^{(\ell)}_{t}
of all steps can therefore be computed before attention layer
ℓ
\ell
runs.
We serialize a full expert episode with teacher-forced responses
r
t
⋆
r_{t}^{\star}
and run a single forward pass.
A detached side pass computes the scores and the bank of every step, and each attention layer applies the block-sparse mask
M
i
​
j
=
𝟏
[
j
∈
𝒱
t
⁡
(
i
)
(
ℓ
)
∧
j
≤
i
]
M_{ij}=\mathbf{1}[j\in\mathcal{V}^{(\ell)}_{t(i)}\wedge j\leq i]
, where
t
⁡
(
i
)
t(i)
is the step of token
i
i
(
).
The loss averages the cross-entropy of the
T
T
responses:
ℒ
SFT
=
−
1
T
∑
t
=
1
T
1
|
r
t
⋆
|
∑
j
=
1
|
r
t
⋆
|
log
π
θ
(
r
t
,
j
⋆
∣
x
<
(
t
,
j
)
;
M
)
.
\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{T}\sum_{t=1}^{T}\frac{1}{|r^{\star}_{t}|}\sum_{j=1}^{|r^{\star}_{t}|}\log\pi_{\theta}\big(r^{\star}_{t,j}\mid x_{<(t,j)};M\big).
(5)
Gradients flow through every GDN recurrence and through attention over the selected rows. Only the discrete selection is not differentiated.
Unlike step-wise training, which builds one sample per decision and re-encodes its sampled history, one forward pass supervises every decision of an episode and encodes each frame once (
Tab.
3
).
DAgger.
To expose the policy to its own mistakes, we follow common practice
[
40
,
48
]
and collect on-policy data with the Stage-1 policy. A shortest-path expert takes over after clear failures.
We keep the executed actions in the input stream, so that the memory is that of the rollout, but label every visited state with the expert’s action and train on these episodes together with the expert demonstrations (
Sec.
4.3
).
3.4  Counterfactual Rewind
Base algorithm.
We follow the multi-turn GRPO recipe of ActiveVLN
[
55
]
.
For each instruction, the policy samples
G
G
main
rollouts
τ
1
:
G
\tau^{1:G}
. Rollout
τ
g
\tau^{g}
receives a terminal reward
R
g
R^{g}
, which is zero unless the agent stops within the success radius and otherwise decreases linearly with its final distance to the goal. All its decisions share the advantage
A
^
g
=
(
R
g
−
mean
​
R
)
/
(
std
​
R
+
ϵ
)
\hat{A}^{g}=(R^{g}-\mathrm{mean}\,R)/(\mathrm{std}\,R+\epsilon)
within the group.
In navigation, this signal is coarse, since one scalar covers every decision of a long episode. It also vanishes when all rollouts of a group fail, and merely ranks their stop distances when all succeed; such groups become common as the policy improves (
Sec.
4.4
).
Closest approach.
Let
d
k
d_{k}
be the geodesic distance to the goal before decision
k
k
, which the simulator provides, as for the reward.
A main rollout is
triggered
at the first decision at which it is a margin
η
\eta
farther from the goal than its best so far (
Fig.
2
c):
t
†
\displaystyle t^{\dagger}
=
min
⁡
{
t
:
d
t
≥
min
k
<
t
⁡
d
k
+
η
}
,
\displaystyle=\min\{t:\ d_{t}\geq\min_{k<t}d_{k}+\eta\},
(6)
k
⋆
\displaystyle k^{\star}
=
arg
​
min
k
<
t
†
⁡
d
k
.
\displaystyle=\argmin_{k<t^{\dagger}}d_{k}.
Decision
k
⋆
k^{\star}
is the rollout’s closest approach to the goal.
Counterfactual branch.
While a main rollout runs, we copy the agent’s memory whenever
d
k
d_{k}
reaches a new minimum, until the rollout is triggered. Because the memory has a constant size, a copy is cheap and costs the same at every step.
If the rollout is triggered, we restore the simulator pose and the memory at
k
⋆
k^{\star}
after it ends.
A shortest-path expert then takes at most
H
H
actions, which are written into the agent’s own memory as its responses, and the policy continues with fresh samples for as many decisions as the main rollout had left at
k
⋆
k^{\star}
.
Let
R
b
R_{b}
be the return of branch
b
b
and
R
m
R_{m}
that of its main rollout.
Counterfactual credit.
The branch is scored against its main rollout,
Δ
b
=
(
R
b
−
R
m
)
/
s
\Delta_{b}=(R_{b}-R_{m})/s
, where
s
=
max
⁡
(
σ
R
,
s
min
)
s=\max(\sigma_{R},s_{\min})
,
σ
R
\sigma_{R}
is the standard deviation of the main returns in the batch, and the floor
s
min
s_{\min}
prevents division by a vanishing spread.
Each response token
(
t
,
j
)
(t,j)
then receives a weight
w
t
,
j
w_{t,j}
. Tokens of a main rollout
τ
g
\tau^{g}
keep its advantage
A
^
g
\hat{A}^{g}
. In a branch, the policy’s continuation receives
Δ
b
\Delta_{b}
, and the expert’s actions receive
[
Δ
b
]
+
=
max
⁡
(
0
,
Δ
b
)
[\Delta_{b}]_{+}=\max(0,\Delta_{b})
, so a correction is imitated only if its branch obtained a higher return than the main rollout, a counterfactual Q-filter
[
24
]
. The prefix that the branch shares with its main rollout receives
w
t
,
j
=
0
w_{t,j}=0
.
Δ
b
\Delta_{b}
contrasts two outcomes from the same state: it credits the correction and the continuation as a whole, not each action.
The objective is
ℒ
CoRe
=
−
1
Z
∑
(
t
,
j
)
w
t
,
j
log
π
θ
(
y
t
,
j
∣
x
<
(
t
,
j
)
)
,
\mathcal{L}_{\mathrm{CoRe}}=-\frac{1}{Z}\sum_{(t,j)}w_{t,j}\,\log\pi_{\theta}\big(y_{t,j}\mid x_{<(t,j)}\big),
(7)
where
y
t
,
j
y_{t,j}
is response token
j
j
at decision
t
t
, conditioned on the full stream
x
<
(
t
,
j
)
x_{<(t,j)}
before it, and
Z
Z
is the number of response tokens of the main rollouts, as in the baseline.
We optimize it with the clipped surrogate of the GRPO baseline and one on-policy update per batch, so that the importance ratio is one and the gradient equals that of
Eq.
7
.
Equation
7
thus combines a policy gradient on sampled tokens with outcome-filtered imitation of the expert’s. Each triggered rollout has one branch. If no rollout is triggered,
Eq.
7
is the GRPO objective, so CoRe changes training only where a rollout drifts.
Algorithm
2
summarizes one CoRe update.
Algorithm 2
One CoRe update
1:
policy
π
θ
\pi_{\theta}
, instructions
{
I
n
}
\{I_{n}\}
, group size
G
G
2:
for
each
I
n
I_{n}
and
g
=
1
,
…
,
G
g=1,\dots,G
do
3:
roll out
τ
g
∼
π
θ
\tau^{g}\sim\pi_{\theta}
; until the trigger, copy memory and pose at each new minimum of
d
k
d_{k}
⊳
\triangleright
𝒪
⁡
(
1
)
\mathcal{O}(1)
4:
compute
R
g
R^{g}
; if triggered (
Eq.
6
), the last copy is the one at
k
⋆
k^{\star}
5:
end
for
6:
re-roll all-fail groups, then compute
A
^
g
\hat{A}^{g}
7:
for
each triggered main rollout
m
m
do
8:
restore pose and memory at
k
⋆
k^{\star}
9:
expert acts for at most
H
H
actions, written into memory
10:
policy continues;
Δ
b
←
(
R
b
−
R
m
)
/
s
\Delta_{b}\leftarrow(R_{b}-R_{m})/s
11:
end
for
12:
one update on
Eq.
7
: mains
A
^
\hat{A}
, expert
[
Δ
b
]
+
[\Delta_{b}]_{+}
, continuation
Δ
b
\Delta_{b}
Validity of the credit.
The return of the main rollout does not depend on the actions sampled in the branch, so
R
m
R_{m}
is a valid baseline for the policy’s continuation.
The expert’s tokens are not samples of the policy, so their term is imitation, weighted by the outcome of the branch. The weight
[
Δ
b
]
+
[\Delta_{b}]_{+}
is shared by the whole correction: a helpful correction is not credited if the continuation fails by chance, and each of its actions is credited when the branch as a whole does better.
Why the closest approach?
At the trigger
t
†
t^{\dagger}
, the agent is already lost, and most expert actions there are turns toward a goal that the agent cannot see. At
k
⋆
k^{\star}
, the expert instead redoes the moves with which the agent left its best position (
Sec.
4.4
).
Distances and expert actions are used only during training; the policy needs neither at test time.
