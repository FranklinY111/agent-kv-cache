# RevolveVLN: Evolving Egocentric Memory towards Spatial Intelligence in Vision-Language Navigation

paper_id: semanticscholar:52c0b02d6707b0ef299458a3bc523ee8d3ad81f3
tier: T2
source_used: html_arxiv
warning: none

## Intro

Vision-Language Navigation in Continuous Environments (VLN-CE) requires an agent to follow natural-language instructions through unseen scenes
Krantz et al. [2020]
. At every step, the agent decides where to go next from its current position and heading. Such decisions require a memory that records not only what the agent has seen, but also where each observation currently lies relative to the agent. For example, given the instruction “Return to the first doorway you passed.” the agent must know that the door is now behind it on the left, not straight ahead as it once was. Human navigation research calls this spatial updating
Rieser et al. [1982]
: as people move, they continuously update the direction and distance of surrounding objects relative to themselves
Wang and Spelke [2000]
. In essence, navigation memory should evolve as the agent moves and remain anchored to its current pose.
Map-based methods once followed this principle explicitly. Egocentric maps are transformed by the agent’s motion and fused with new observations in its current frame
Gupta et al. [2017]
;
Beeching et al. [2021]
. Topological graphs encode node directions and distances relative to the agent
Chen et al. [2022]
;
An et al. [2025]
. Recently, pretrained vision-language models (VLMs) have brought stronger instruction and open-world visual understanding, shifting VLN toward VLM-based approaches. Some of these approaches still use depth and pose to build bird’s-eye-view (BEV), semantic, or 3D maps
Yang et al. [2026b]
;
Zhang et al. [2025b]
;
Wang et al. [2025c]
. Video-based methods instead feed frames directly into the VLM without mapping
Zhang et al. [2024]
;
Zhang et al. [2025a]
;
Cheng et al. [2025]
;
Wei et al. [2026]
. Memory becomes a chronological sequence of snapshots, without explicitly reinterpreting the past with new observations or relating it to the current view. Spatial intelligence thus remains a weakness of these methods
Yang et al. [2025]
;
Wu et al. [2025a]
;
Yang et al. [2026a]
.
Figure 1:
Evolving Egocentric Memory in RevolveVLN.
At waypoint 5, following
“Return to the first doorway you passed”
, the agent recognizes
D1
in RGB 2 but must locate it relative to its current view. Prior methods treat history as static records frozen at past views (
Static Historical Memory
), leaving
D1
’s current relative position unresolved (
"Where?"
). In contrast,
RevolveVLN
introduces
Evolving Egocentric Memory
that
Refreshes
past frames with accumulated geometry,
Reinforces
the current observation, and
Relates
history to the current view to locate
D1
to the
behind-left
.
To address this weakness, navigation foundation models elicit spatial intelligence through large-scale spatial and embodied data
Wang et al. [2026a]
;
Zhang et al. [2026c]
;
Chu et al. [2026]
, but this requires tens of millions of training samples. Geometry-enhanced VLN methods instead use geometry foundation models
Wang et al. [2025a]
;
Wang et al. [2025b]
;
Wang et al. [2026d]
;
Zhuo et al. [2026]
;
Lin et al. [2026]
to inject 3D structure into per-frame visual representations
Zeng et al. [2026]
;
Liu et al. [2026b]
;
Fan et al. [2026a]
;
Zhang et al. [2026d]
;
Pham et al. [2026]
;
Wang et al. [2026c]
. Even so, historical frame representations remain fixed once formed. Their spatial relation to the present stays implicit in geometric features or absolute poses, so the VLM must infer it across viewpoints and over long horizons, precisely where VLMs struggle
Deng et al. [2026]
;
Lin et al. [2025]
;
Yang et al. [2026c]
. Memory has gained geometry, but it still does not evolve with the agent.
However, we observe that the streaming geometry foundation models behind these methods already hold what their memory lacks
Wang et al. [2025b]
;
Zhuo et al. [2026]
: a current state that aggregates past observations, along with poses and 3D points in a shared coordinate frame
Xu et al. [2026]
. Geometry can thus drive memory to evolve with the agent from monocular RGB alone, without depth or mapping. We call this memory organization
Evolving Egocentric Memory
: the content of each frame in memory is updated with the current state, and its position relative to the agent is recomputed from the current view. Such memory allows the agent to continually revise its understanding of the environment and navigate based on the spatial relations between past and present.
Accordingly, we propose RevolveVLN, a monocular VLN framework that realizes
Evolving Egocentric Memory
through three sequential stages: Refresh, Reinforce, and Relate. All three stages share a single forward pass of the streaming geometry model. First, Refresh updates each frame in memory with the current state to reinterpret earlier observations. Next, Reinforce injects multi-layer geometry into the current view as a reference. Relate then queries memory from this view and aggregates past and current content via explicit relative geometry.
Trained only on R2R-CE and RxR-CE with monocular RGB, RevolveVLN sets a new state of the art under the same training setting, outperforming several approaches with extra data or larger models
Fan et al. [2026a]
;
Xin et al. [2026]
;
Zeng et al. [2026]
. When modestly scaled with 1.10M additional samples, it further reaches 69.3% and 70.0% success rates on R2R-CE and RxR-CE, matching or surpassing large-scale navigation foundation models trained on up to
30
×
30\times
more data
Wang et al. [2026a]
;
Zhang et al. [2026c]
. On zero-shot NavSpace
Yang et al. [2026a]
, a benchmark for spatial intelligence in navigation, it outperforms all evaluated models, including GPT-6.1-sol. These results show that allowing memory to evolve with the agent effectively strengthens spatial intelligence in navigation.
In summary, our main contributions are threefold:
•
We formulate
Evolving Egocentric Memory
, a memory paradigm that overcomes static VLM histories by continually updating past frames’ content and position relative to the agent.
•
We propose RevolveVLN, a monocular framework that uses a single streaming geometry pass to Refresh past frames, Reinforce the current view, and Relate them via explicit relative geometry.
•
We achieve state-of-the-art performance on R2R-CE and RxR-CE with strong data scalability, and outperform all evaluated models on zero-shot NavSpace.

## Method

Fig.
2
illustrates RevolveVLN. We first formulate the task in Sec.
3.1
, introduce our
Evolving Egocentric Memory
in Sec.
3.2
, and detail its architecture in Sec.
3.3
.
Figure 2:
Overview of RevolveVLN.
From monocular RGB, a streaming geometry foundation model (Spatial Encoder) extracts geometric features and estimates camera poses and 3D points. Combining video tokens with this spatial context, RevolveVLN builds
Evolving Egocentric Memory
to anchor historical observations to the current view through three stages:
(1) Refresh
updates current and historical visual tokens with accumulated geometry.
(2) Reinforce
reuses Refresh’s current-view attention weights for gated geometric enhancement across early decoder layers.
(3) Relate
transforms current and historical keys and values via relative geometry to update current tokens. The VLM combines the updated visual tokens with the instruction to predict an action chunk.
3.1
Problem formulation
Given a natural-language instruction
x
x
, an agent navigates a continuous environment using monocular RGB observations
𝒪
≤
t
=
(
I
0
,
…
,
I
t
)
\mathcal{O}_{\leq t}=(I_{0},\ldots,I_{t})
, where
I
t
I_{t}
is the current view. At step
t
t
, the policy
π
θ
\pi_{\theta}
predicts a chunk of
L
t
L_{t}
low-level actions:
𝐚
^
t
=
π
θ
​
(
x
,
𝒪
≤
t
)
∈
𝒜
L
t
,
1
≤
L
t
≤
4
,
\hat{\mathbf{a}}_{t}=\pi_{\theta}(x,\mathcal{O}_{\leq t})\in\mathcal{A}^{L_{t}},\qquad 1\leq L_{t}\leq 4,
(1)
where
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
, with
0.25
​
m
0.25\,\mathrm{m}
forward steps and
15
∘
15^{\circ}
turns. The agent executes actions up to a configured horizon while receiving new observations, replanning iteratively until
STOP
is triggered.
3.2
Evolving Egocentric Memory
To keep historical observations useful for spatial decisions throughout long-horizon navigation, we introduce
Evolving Egocentric Memory
. It structures navigation memory as content representations updated with accumulated geometric context and relative geometric relations updated with the agent’s motion.
Streaming geometric context.
We adopt the streaming feed-forward 3D reconstruction model R
3
Xu et al. [2026]
as our spatial geometry encoder, which retains cross-frame spatial context in a sparse keyframe bank and processes new frames with a bounded active cache. From a single forward pass on the current observation
I
t
I_{t}
, we extract implicit geometric features at zero-based layer indices 11, 15, and 19 (shallow, middle, and deep) along with final-layer features at index 23; after grid alignment and channel projection to match the visual tokens, these are denoted as
{
G
t
(
ℓ
)
}
ℓ
=
1
3
\{G_{t}^{(\ell)}\}_{\ell=1}^{3}
and
G
t
(
∗
)
G_{t}^{(*)}
, respectively. We also obtain explicit geometric cues—its predicted camera pose and back-projected 3D points corresponding to visual tokens.
From spatial encoding to memory evolution.
Using this streaming geometric context, we construct and update each memory entry over time. At decision step
t
t
, the agent selects historical frame indices
ℋ
t
⊆
{
0
,
…
,
t
−
1
}
\mathcal{H}_{t}\subseteq\{0,\ldots,t-1\}
and combines them with the current frame to form the active view set
ℱ
t
=
ℋ
t
∪
{
t
}
\mathcal{F}_{t}=\mathcal{H}_{t}\cup\{t\}
, from which a visual encoder extracts visual tokens
V
f
V_{f}
(
f
∈
ℱ
t
f\in\mathcal{F}_{t}
). Each memory entry pairs a content representation
U
f
|
t
U_{f\mid t}
—obtained by enhancing
V
f
V_{f}
with implicit geometric features and encoding it through the large language model (LLM)—with explicit relative geometry
𝒫
f
→
t
\mathcal{P}_{f\to t}
, obtained by expressing the pose and 3D points of view
f
f
in the current camera coordinate frame. Our
Evolving Egocentric Memory
at step
t
t
is thus formulated as:
ℳ
t
=
{
(
U
f
|
t
,
𝒫
f
→
t
)
:
f
∈
ℱ
t
}
.
\mathcal{M}_{t}=\{(U_{f\mid t},\mathcal{P}_{f\to t}):f\in\mathcal{F}_{t}\}.
(2)
At each navigation step,
U
f
|
t
U_{f\mid t}
updates with the accumulated spatial context while
𝒫
f
→
t
\mathcal{P}_{f\to t}
is recomputed from the current pose. This gives the same historical observation both an updated content interpretation and updated egocentric spatial relations.
Evolving Egocentric Memory
thus provides a basis for cross-view association and spatial decision-making in long-horizon navigation within a limited visual-input budget.
3.3
RevolveVLN framework
To carry streaming spatial context through visual fusion and language decoding and realize
Evolving Egocentric Memory
, we introduce a novel evolution mechanism that connects Refresh, Reinforce, and Relate in sequence.
Refresh: Updating visual memory with current geometric context.
We design a memory refresh mechanism based on visual–geometric cross-attention. Positioned after the visual encoder and before visual tokens enter the LLM, it updates the selected views using the current streaming geometric context. The visual tokens
V
f
V_{f}
of each view supply queries, while the current final-layer geometric features
G
t
(
∗
)
G_{t}^{(*)}
provide keys and values shared across views. Let
ϕ
Q
h
\phi_{Q}^{h}
,
ϕ
K
h
\phi_{K}^{h}
, and
ϕ
Z
h
\phi_{Z}^{h}
denote the learnable query, key, and value mappings for attention head
h
h
. The visual–geometric attention weights are
A
f
←
t
h
=
𝒟
⁡
[
softmax
⁡
(
ϕ
Q
h
​
(
V
f
)
​
ϕ
K
h
​
(
G
t
(
∗
)
)
⊤
d
ref
)
]
.
A_{f\leftarrow t}^{h}=\mathcal{D}\!\left[\operatorname{softmax}\!\left(\frac{\phi_{Q}^{h}(V_{f})\,\phi_{K}^{h}(G_{t}^{(*)})^{\top}}{\sqrt{d_{\mathrm{ref}}}}\right)\right].
(3)
Here,
d
ref
d_{\mathrm{ref}}
is the dimension of each head, and
𝒟
\mathcal{D}
denotes attention dropout. We use these weights to read geometric information and integrate it through a residual connection, yielding the refreshed visual tokens:
V
~
f
|
t
=
FFN
res
⁡
(
V
f
+
Concat
h
⁡
[
A
f
←
t
h
​
ϕ
Z
h
​
(
G
t
(
∗
)
)
]
​
W
R
)
.
\widetilde{V}_{f\mid t}=\operatorname{FFN}_{\mathrm{res}}\!\bigl(V_{f}+\operatorname{Concat}_{h}\![A_{f\leftarrow t}^{h}\phi_{Z}^{h}(G_{t}^{(*)})]W_{R}\bigr).
(4)
Here,
Concat
h
\operatorname{Concat}_{h}
concatenates head outputs along the channel dimension,
W
R
W_{R}
projects the result back to the visual-token dimension, and
FFN
res
\operatorname{FFN}_{\mathrm{res}}
denotes a feed-forward module with a residual connection. The same historical memory can thus continually update with spatial context. Reinforce further reuses the current view’s attention weights
A
t
h
≡
A
t
←
t
h
A_{t}^{h}\equiv A_{t\leftarrow t}^{h}
for multilevel spatial enhancement.
Reinforce: Enhancing current understanding through shared correspondences.
The current representation supplies queries, keys, and values for Relate. Its spatial understanding determines how memory is queried and how current content participates in aggregation. We adopt geometry injection into the first three LLM decoder layers
Zhang et al. [2026a]
and design a hierarchical enhancement mechanism based on visual–geometric correspondences, reusing Refresh’s current-frame attention to enhance geometric features at different levels.
We partition the channels of
G
t
(
ℓ
)
G_{t}^{(\ell)}
according to the attention heads in Refresh and denote the
h
h
-th group by
G
t
(
ℓ
,
h
)
G_{t}^{(\ell,h)}
. At each level
ℓ
∈
{
1
,
2
,
3
}
\ell\in\{1,2,3\}
, the enhanced geometric features
J
t
(
ℓ
)
J_{t}^{(\ell)}
combine geometry at corresponding positions with features read using
A
t
h
A_{t}^{h}
:
J
t
(
ℓ
)
=
G
t
(
ℓ
)
+
tanh
⁡
(
γ
ℓ
)
​
Concat
h
​
[
A
t
h
​
G
t
(
ℓ
,
h
)
]
.
J_{t}^{(\ell)}=G_{t}^{(\ell)}+\tanh(\gamma_{\ell})\operatorname{Concat}_{h}\![A_{t}^{h}G_{t}^{(\ell,h)}].
(5)
Here,
γ
ℓ
\gamma_{\ell}
is a learnable scalar for each level, initialized to zero. The direct term
G
t
(
ℓ
)
G_{t}^{(\ell)}
retains geometry at positions corresponding to the current visual tokens. The attention term adds spatial content from different levels through shared correspondences, avoiding the cost of recomputing query–key matching at each level.
At the output of the
ℓ
\ell
-th LLM decoder layer, let
H
t
(
ℓ
)
H_{t}^{(\ell)}
denote the hidden states corresponding to the current frame’s visual tokens. We inject the enhanced geometric features
J
t
(
ℓ
)
J_{t}^{(\ell)}
through a residual connection:
H
~
t
(
ℓ
)
=
H
t
(
ℓ
)
+
J
t
(
ℓ
)
,
ℓ
∈
{
1
,
2
,
3
}
.
\widetilde{H}_{t}^{(\ell)}=H_{t}^{(\ell)}+J_{t}^{(\ell)},\qquad\ell\in\{1,2,3\}.
(6)
The updated hidden states
H
~
t
(
ℓ
)
\widetilde{H}_{t}^{(\ell)}
proceed with the sequence to the next decoder layer. After the first three decoder layers, the hidden states of the selected views’ visual tokens form
U
f
|
t
U_{f\mid t}
and enter Relate in the fourth layer.
Relate: Organizing spatial interactions between past and present through relative geometry.
We propose Egocentric Relational Attention, building on attention modulation through geometric transformations
Miyato et al. [2024]
;
Su et al. [2026]
. It establishes the agent’s current view as the spatial reference and directly embeds explicit spatial relations between past and present, updated as the agent moves, into attention matching and content aggregation.
This mechanism is integrated into the fourth LLM decoder layer as a geometric side branch with
U
f
|
t
U_{f\mid t}
as input. Let
𝒦
t
\mathcal{K}_{t}
be the set of visual-token indices across all selected views with valid poses and 3D points, and let
i
i
index a current-frame visual token with a valid pose and 3D point. For a token
j
∈
𝒦
t
j\in\mathcal{K}_{t}
from a selected view
f
f
, we construct an invertible block-diagonal geometric transformation
T
j
|
t
T_{j\mid t}
from the relative geometry description
𝒫
f
→
t
\mathcal{P}_{f\to t}
:
T
j
|
t
=
blkdiag
⁡
(
P
j
|
t
(
1
)
,
…
,
P
j
|
t
(
m
)
,
C
f
→
t
,
…
,
C
f
→
t
,
I
)
,
T_{j\mid t}=\operatorname{blkdiag}\!\bigl(P_{j\mid t}^{(1)},\ldots,P_{j\mid t}^{(m)},C_{f\to t},\ldots,C_{f\to t},I\bigr),
(7)
where
P
j
|
t
(
r
)
=
[
R
f
→
t
λ
r
​
𝐩
j
|
t
𝟎
⊤
1
]
,
C
f
→
t
=
[
R
f
→
t
𝐜
f
→
t
𝟎
⊤
1
]
.
P_{j\mid t}^{(r)}=\begin{bmatrix}R_{f\to t}&\lambda_{r}\mathbf{p}_{j\mid t}\\
\mathbf{0}^{\top}&1\end{bmatrix},\quad C_{f\to t}=\begin{bmatrix}R_{f\to t}&\mathbf{c}_{f\to t}\\
\mathbf{0}^{\top}&1\end{bmatrix}.
(8)
Here,
R
f
→
t
R_{f\to t}
and
𝐜
f
→
t
\mathbf{c}_{f\to t}
are the rotation and translation of the source camera relative to the current camera, and
𝐩
j
|
t
\mathbf{p}_{j\mid t}
is the relative position of the token’s corresponding 3D point in the current camera coordinate frame. The point geometry blocks
P
j
|
t
(
r
)
P_{j\mid t}^{(r)}
encode token positions and source-view orientations using
m
m
fixed scale coefficients
λ
r
\lambda_{r}
, representing spatial positional relations between tokens. The camera geometry block
C
f
→
t
C_{f\to t}
encodes relative poses between views. The two types of blocks act on different channel subspaces, with the identity transformation
I
I
applied to the remaining channels. As the agent moves,
T
j
|
t
T_{j\mid t}
is reconstructed with respect to the current view.
The
h
h
-th geometric attention head generates a query
q
i
h
q_{i}^{h}
from the hidden state of current-frame token
i
i
, and keys
k
j
h
k_{j}^{h}
and values
v
j
h
v_{j}^{h}
from the hidden states of historical and current tokens
j
∈
𝒦
t
j\in\mathcal{K}_{t}
. The relative transformation
T
i
|
t
−
1
​
T
j
|
t
T_{i\mid t}^{-1}T_{j\mid t}
modulates attention matching and value aggregation, yielding the geometric attention output
g
i
|
t
h
g_{i\mid t}^{h}
for the current visual token:
g
i
|
t
h
=
∑
j
∈
𝒦
t
softmax
j
⁡
(
(
q
i
h
)
⊤
​
T
i
|
t
−
1
​
T
j
|
t
​
k
j
h
d
rel
)
​
T
i
|
t
−
1
​
T
j
|
t
​
v
j
h
.
g_{i\mid t}^{h}=\sum_{j\in\mathcal{K}_{t}}\!\operatorname{softmax}_{j}\!\left(\frac{(q_{i}^{h})^{\top}T_{i\mid t}^{-1}T_{j\mid t}k_{j}^{h}}{\sqrt{d_{\mathrm{rel}}}}\right)\!T_{i\mid t}^{-1}T_{j\mid t}v_{j}^{h}.
(9)
Here,
d
rel
d_{\mathrm{rel}}
is the dimension of each Relate head. The relative transformation acts on both keys and values.
Let
s
i
s_{i}
denote the concatenated multi-head output for current visual token
i
i
from the native attention, before output projection. We map both attention outputs to the LLM hidden space through the same learnable output projection
ϕ
O
\phi_{O}
, initialized from the native attention’s output projection and then trained independently. A learnable gate
α
=
σ
⁡
(
η
)
\alpha=\sigma(\eta)
, with sigmoid
σ
\sigma
and learnable scalar
η
\eta
, combines them to produce the current visual token’s attention output
o
i
o_{i}
:
o
i
=
(
1
−
α
)
​
ϕ
O
​
(
s
i
)
+
α
​
ϕ
O
​
(
Concat
h
⁡
[
g
i
|
t
h
]
)
.
o_{i}=(1-\alpha)\phi_{O}(s_{i})+\alpha\phi_{O}\!\left(\operatorname{Concat}_{h}[g_{i\mid t}^{h}]\right).
(10)
The fused attention output combines spatially enhanced visual content with explicit relative geometry to update only current-frame visual tokens with valid geometry. Other positions use the native attention output.
RevolveVLN thus continually updates historical and current content representations with streaming spatial context and organizes their interactions through relative geometry that changes as the agent moves. This realizes the joint evolution of memory content and egocentric relations in
Evolving Egocentric Memory
, enhancing the agent’s capacity for long-horizon spatial navigation.
