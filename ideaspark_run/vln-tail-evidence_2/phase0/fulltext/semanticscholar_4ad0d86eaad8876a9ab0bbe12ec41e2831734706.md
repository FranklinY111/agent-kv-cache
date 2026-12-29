# ScaffoldNav: Geometric Scaffolding for Efficient Vision-Language Navigation

paper_id: semanticscholar:4ad0d86eaad8876a9ab0bbe12ec41e2831734706
tier: T2
source_used: html_arxiv
warning: none

## Intro

Vision-and-language navigation (VLN) requires an embodied agent to follow natural-language instructions while moving through a previously unseen environment
[
4
,
23
,
22
]
. Recent progress has increasingly moved VLN toward an end-to-end vision-language-action (VLA) paradigm, in which a Video-LLM policy maps egocentric RGB observations and the instruction to navigation actions step by step
[
60
,
13
,
48
,
61
,
51
]
. However, the backbones underlying these policies are pretrained almost entirely on internet-scale 2D data, which makes them strong at semantic recognition yet weak at metric and topological reasoning
[
10
,
15
,
53
]
. Navigation demands exactly these abilities. Beyond recognizing objects and matching them to linguistic landmarks, an agent must reason about free space, relative scale, doorway structure, and route connectivity. These policies therefore struggle with depth-sensitive decisions, such as judging whether a landmark is nearby, whether a passage is traversable, or whether to continue exploring rather than stop prematurely.
Figure 1:
Comparison of end-to-end VLN paradigms. (a) Streaming Video-LLMs act directly from RGB. (b) Geometry-enhanced policies add a spatial encoder that stays resident at inference. (c) ScaffoldNav learns geometric memory via training-only query supervision and retains RGB-and-text inputs at deployment.
Existing methods compensate for this weakness with additional machinery at inference time. Geometry-enhanced methods give the policy explicit spatial support, running a frozen 3D encoder alongside the backbone
[
58
,
14
,
31
]
or lifting RGB-D observations into geometry-aware BEV maps
[
54
]
. As shown in
Figure
1
(b), these components remain active at deployment, with depth sensors adding hardware requirements and 3D encoders increasing GPU memory usage and inference latency. Other methods restructure the system, adopting dual-system designs in which a slow reasoning module guides a fast controller
[
49
,
19
,
52
]
or zero-shot pipelines of LLM planners, perception, and path-planning components
[
68
,
32
,
11
]
. Such designs require coordination among multiple modules, complicating system integration and deployment.
Geometric supervision offers a complementary route to improving spatial understanding. DreamVLA
[
64
]
trains predictive queries to forecast future depth, dynamic regions, and semantic features, while QDepth-VLA
[
27
]
uses auxiliary quantized depth prediction. Spatial Forcing
[
25
]
and 3DRS
[
18
]
align visual representations with features from pretrained 3D models. These works establish the value of geometric prediction and representation alignment, but do not explicitly study the retention and direct reuse of geometry-supervised states after their source observations leave the visual window. This requirement is central to streaming VLN: as an agent traverses rooms and corridors, previously observed passages and traversable regions can disappear from view yet remain relevant to subsequent route decisions. We therefore couple navigation-oriented geometric supervision with persistent geometric memory, retaining compact query states throughout the episode for direct access by later actions. We supervise these states with current-view depth for distance and layout, traversability cues for potentially walkable surfaces, and passage-connectivity cues for transitions between spaces. This joint design makes geometric supervision support both current spatial understanding and the reuse of geometric history.
To this end, we propose
ScaffoldNav
, a training-only geometric enhancement framework for streaming VLN. Each observation contributes eight learnable geometry query tokens
[
8
,
26
,
35
,
24
]
, inserted before its action block. We retain their observation-conditioned states throughout the episode as implicit geometric memory, allowing each action to directly access the full query history. Earlier spatial cues remain accessible as the agent moves and its view changes. To give this memory geometric content, we supervise dedicated query groups to reconstruct depth, connectivity, and traversability. Training first learns a compact depth tokenizer offline, then fine-tunes the policy with the navigation objective unchanged plus the auxiliary reconstruction losses. After training, all auxiliary modules are discarded, and the deployed policy uses only RGB observations and language instructions. The query keys and values persist even after their RGB frames leave the visual window, forming an expanding geometric history. Later actions can access this memory through attention when previously observed passages become relevant again.
Our contributions are threefold:
•
We introduce
ScaffoldNav
, a lightweight, removable geometric enhancement framework for efficient end-to-end streaming VLN that requires no depth sensors, 3D encoders, or reconstruction modules at inference time and deploys on edge hardware.
•
We combine current-view depth, traversability, and passage-connectivity supervision with full-history query access to form compact geometric memory that subsequent actions can directly read.
•
We present an empirical study of training-only geometric supervision for VLN, showing consistent success-rate gains across different backbones and in real-world deployment, with only the learned geometry tokens retained at inference.

## Method

3.1
Preliminaries
We study vision-and-language navigation in continuous environments (VLN-CE)
[
22
]
, in which an agent follows a natural-language instruction using egocentric RGB observations and predicts actions from the action space
𝒜
=
{
Forward
​
25
​
cm
,
Left
​
15
∘
,
Right
​
15
∘
,
Stop
}
\mathcal{A}=\{\textsc{Forward}~25\,\mathrm{cm},\,\textsc{Left}~15^{\circ},\,\textsc{Right}~15^{\circ},\,\textsc{Stop}\}
. Streaming end-to-end VLN is commonly formulated as a multi-turn dialogue with a Video-LLM: each user turn provides the current observation with the instruction and the retained history, and each assistant turn emits an action before the next observation arrives. A Video-LLM navigation policy comprises a vision encoder
𝒱
\mathcal{V}
, a projector
ϕ
\phi
into the LLM embedding space, and an autoregressive language model
ℱ
LLM
\mathcal{F}_{\mathrm{LLM}}
. Index observation turns by
t
=
1
,
2
,
…
t=1,2,\ldots
. Let
𝒲
t
⊆
{
1
,
…
,
t
}
\mathcal{W}_{t}\subseteq\{1,\ldots,t\}
denote the frame indices retained in the sliding visual window. Their RGB observations
I
𝒲
t
I_{\mathcal{W}_{t}}
yield
N
v
​
(
t
)
N_{v}(t)
visual tokens, written as
V
t
=
ϕ
⁡
(
𝒱
⁡
(
I
𝒲
t
)
)
V_{t}=\phi(\mathcal{V}(I_{\mathcal{W}_{t}}))
. Let
P
t
P_{t}
contain the
N
p
​
(
t
)
N_{p}(t)
retained text tokens, including the instruction, dialogue markers, and previous actions. The policy temporally serializes these visual and text tokens and processes them with
ℱ
LLM
\mathcal{F}_{\mathrm{LLM}}
to generate actions.
3.2
Geometric memory for navigation
ScaffoldNav retains compact, geometry-supervised query states throughout the navigation episode as
implicit geometric memory
. Each observation contributes its own query states, and subsequent actions can directly attend to the full query history. This gives the policy access to earlier spatial cues as it moves across rooms and corridors. The memory is learned through current-view geometric supervision, without requiring an explicit metric map or an additional recurrent memory module.
Geometry query tokens.
Autoregressively producing a long depth-token sequence before each action is too slow for real-time navigation. We instead use compact queries to carry geometric information directly into action decoding, with reconstruction serving only as training supervision.
We add
K
=
K
d
+
K
c
+
K
tr
K{=}K_{d}{+}K_{c}{+}K_{\mathrm{tr}}
vocabulary tokens
⟨
geo
1
⟩
,
…
,
⟨
geo
K
⟩
\langle\mathrm{geo}_{1}\rangle,\dots,\langle\mathrm{geo}_{K}\rangle
, partitioned into depth, connectivity, and traversability groups. The same token types are inserted at the end of each user turn, immediately before its action block. We use
K
=
8
K=8
queries per frame, with
K
d
=
4
K_{d}=4
and
K
c
=
K
tr
=
2
K_{c}=K_{\mathrm{tr}}=2
. Their embeddings are shared across turns, while their hidden states depend on the observation and preceding context. Let
𝐪
(
s
)
\mathbf{q}^{(s)}
denote the query block at turn
s
s
and
𝐪
(
1
:
t
)
\mathbf{q}^{(1:t)}
the blocks retained from all turns through
t
t
. With
Seq
\operatorname{Seq}
denoting temporal serialization, the logical attention context is
X
t
\displaystyle X_{t}
=
Seq
(
V
t
,
P
t
,
𝐪
(
1
:
t
)
)
,
\displaystyle=\operatorname{Seq}(V_{t},P_{t},\mathbf{q}^{(1:t)}),
(1)
H
t
LLM
\displaystyle H_{t}^{\mathrm{LLM}}
=
ℱ
LLM
​
(
X
t
)
∈
ℝ
L
t
×
d
.
\displaystyle=\mathcal{F}_{\mathrm{LLM}}(X_{t})\in\mathbb{R}^{L_{t}\times d}.
The context length is
L
t
=
N
v
​
(
t
)
+
N
p
​
(
t
)
+
K
​
t
L_{t}=N_{v}(t)+N_{p}(t)+Kt
, and
d
d
is the hidden width. Temporal serialization keeps each query block at its original turn, before the corresponding action. This notation describes the logical attention context. Historical query representations are retained through their cached keys and values at each Transformer layer. Query tokens are excluded from the language-modeling loss and are never generated, while their input and output embeddings remain trainable.
Full-history geometric memory.
Let
𝒬
(
s
)
\mathcal{Q}^{(s)}
denote the query positions at turn
s
s
. At each Transformer layer
ℓ
\ell
, we retain the key and value tensors
𝐊
s
(
ℓ
)
\mathbf{K}_{s}^{(\ell)}
and
𝐕
s
(
ℓ
)
\mathbf{V}_{s}^{(\ell)}
associated with these positions. For a backbone with
L
dec
L_{\mathrm{dec}}
layers, the geometric memory at turn
t
t
is
ℳ
t
(
ℓ
)
\displaystyle\mathcal{M}_{t}^{(\ell)}
=
(
(
𝐊
s
(
ℓ
)
,
𝐕
s
(
ℓ
)
)
)
s
=
1
t
,
\displaystyle=\bigl((\mathbf{K}_{s}^{(\ell)},\mathbf{V}_{s}^{(\ell)})\bigr)_{s=1}^{t},
(2)
ℳ
t
\displaystyle\mathcal{M}_{t}
=
(
ℳ
t
(
1
)
,
…
,
ℳ
t
(
L
dec
)
)
.
\displaystyle=\bigl(\mathcal{M}_{t}^{(1)},\ldots,\mathcal{M}_{t}^{(L_{\mathrm{dec}})}\bigr).
This memory is the query portion of the backbone’s KV cache. The final-layer query hidden states provide the readout for the training-only reconstruction heads. Each new observation adds one query block’s keys and values at every layer, and the earlier blocks remain accessible throughout the episode. The memory contains
K
​
t
=
8
​
t
Kt=8t
query positions per layer, including the current group. Their KV entries persist even when the corresponding RGB frames leave
𝒲
t
\mathcal{W}_{t}
. Earlier doorways, corridors, and depth relationships may remain relevant to route decisions after a turn or a change of viewpoint. Retaining their query representations gives later actions access to these spatial cues beyond the current observation. The small per-frame budget makes full-history retention practical, while the total query count and associated storage still grow linearly with the number of observations.
Hybrid attention for query tokens.
Standard causal masking imposes a left-to-right order on the
K
K
query slots of one observation. We instead allow bidirectional interaction within each turn’s group, so the depth, connectivity, and traversability queries can exchange information. Let
𝐀
∈
{
0
,
1
}
L
t
×
L
t
\mathbf{A}\in\{0,1\}^{L_{t}\times L_{t}}
be the attention mask. The rule for all positions is
𝐀
i
​
j
=
1
⇔
j
≤
i
∨
∃
s
:
i
,
j
∈
𝒬
(
s
)
.
\mathbf{A}_{ij}=1\iff j\leq i\ \lor\ \exists s:\ i,j\in\mathcal{Q}^{(s)}.
(3)
The same rule extends to action tokens appended autoregressively after
X
t
X_{t}
. At turn
t
t
, action decoding at layer
ℓ
\ell
reads
ℳ
t
(
ℓ
)
\mathcal{M}_{t}^{(\ell)}
by attending to the cached keys and aggregating the corresponding values for query positions
𝒬
(
1
)
,
…
,
𝒬
(
t
)
\mathcal{Q}^{(1)},\ldots,\mathcal{Q}^{(t)}
. This gives each action direct access to the full geometric memory. Across turns, attention remains causal, so earlier query states cannot attend to later observations or actions.
3.3
Learning geometric memory
Navigation-oriented geometric supervision.
We supervise the current-turn query states with three complementary targets, as shown in
Figure
3
. Depth provides distance and layout cues. The traversability mask highlights potentially walkable surfaces such as floor and ground, while the connectivity mask highlights passages relevant to route continuation, such as doors, corridors, and openings. Each query group learns to reconstruct its own target from the current observation. This supervision gives the retained states geometric content that subsequent actions can access through memory. The two masks are generated offline from egocentric RGB frames with Grounding-DINO
[
30
]
and SAM
[
20
]
, as detailed in
Section
C.2
.
Figure 3:
Formation of historical geometric memory. Each observation contributes query states supervised by depth, connectivity, and traversability reconstruction during training. Their keys and values are retained across turns, accumulating geometric memory that remains accessible to subsequent queries and actions after the corresponding RGB frames leave the visual window.
Stage I: depth tokenizer training.
We first train a small depth VQ-VAE
[
38
]
offline on normalized depth maps from the navigation
training
trajectories, without exposure to evaluation environments. It maps each depth map to
N
N
discrete codes and is trained with the standard VQ-VAE objective. We then freeze its encoder, decoder, and codebook. During policy training, the encoder supplies depth-token targets, and the decoder provides a fixed differentiable renderer for the depth reconstruction loss.
Stage II: geometry-scaffolded policy training.
We fine-tune the navigation policy with the query tokens and hybrid mask. At each supervised turn, each reconstruction head reads only the final-layer hidden states of its corresponding current-turn query group. The four depth queries jointly predict
N
N
depth codes in one forward pass, and the two mask groups predict connectivity and traversability. These predictions supervise the query representations, while actions can attend to both current and historical query groups.
The depth-token loss
ℒ
tok
\mathcal{L}_{\mathrm{tok}}
is the mean cross-entropy over the depth-token positions. The depth reconstruction loss
ℒ
rec
\mathcal{L}_{\mathrm{rec}}
renders the predicted code distribution through the frozen decoder and compares the result with the ground-truth depth map using a squared
L
2
L_{2}
loss. Gradients propagate through the decoder to the reconstruction head and the Video-LLM, while the decoder parameters remain fixed. The connectivity and traversability losses,
ℒ
c
\mathcal{L}_{c}
and
ℒ
tr
\mathcal{L}_{\mathrm{tr}}
, each combine binary cross-entropy with a soft Dice loss. We add these geometric losses to the unchanged imitation objective
ℒ
policy
\mathcal{L}_{\mathrm{policy}}
:
ℒ
\displaystyle\mathcal{L}
=
ℒ
policy
+
λ
tok
​
ℒ
tok
+
λ
rec
​
ℒ
rec
\displaystyle=\mathcal{L}_{\mathrm{policy}}+\lambda_{\mathrm{tok}}\,\mathcal{L}_{\mathrm{tok}}+\lambda_{\mathrm{rec}}\,\mathcal{L}_{\mathrm{rec}}
(4)
+
λ
c
​
ℒ
c
+
λ
tr
​
ℒ
tr
.
\displaystyle+\lambda_{c}\,\mathcal{L}_{c}+\lambda_{\mathrm{tr}}\,\mathcal{L}_{\mathrm{tr}}.
The reconstruction heads and full loss definitions are given in
Section
C.3
. The depth codes are reconstruction targets and are never added to the language vocabulary or generated autoregressively.
