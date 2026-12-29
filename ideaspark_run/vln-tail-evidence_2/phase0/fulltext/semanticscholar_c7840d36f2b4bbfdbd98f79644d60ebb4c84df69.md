# MemoryVLN: From Ego-Aware Memory Representation to Cross-Context Memory Reuse in Vision-Language Navigation

paper_id: semanticscholar:c7840d36f2b4bbfdbd98f79644d60ebb4c84df69
tier: T2
source_used: html_arxiv
warning: none

## Intro

Traditional VLN and VLN-CE formulations usually treat navigation as a sequential decision-making problem within a single instruction episode
[
1
,
2
,
3
,
4
,
5
,
6
]
. The agent predicts actions from language instructions and current visual observations, and most existing methods focus on vision-language alignment, action prediction, and local history modeling. This formulation is effective for short contexts, but it does not fully capture the difficulty of real long-horizon navigation.
Real long-horizon navigation is not merely a scaled-up short-context problem. The agent should remember landmarks many steps earlier, previously visited paths, incorrect branches, and the surrounding spatial layout. As the trajectory becomes longer, observations accumulate rapidly, while critical evidence may appear far before the final decision. The core challenge is therefore not to see more frames, but to preserve the most useful historical experience within a limited context budget, echoing the distinction between short-term processing and persistent memory in cognitive models
[
7
,
8
]
.
Although recent LVLM-based VLN methods significantly improve instruction understanding and multimodal reasoning
[
9
]
, many of them encode accumulated observations as video or context sequences
[
10
,
11
]
, retain slow-fast contexts
[
12
]
, summarize history through recurrent or latent states
[
13
,
14
]
, or adopt task-specific history aggregation and reuse mechanisms
[
15
,
16
]
. They rarely address four coupled questions in a unified way: how to compress long histories, how to construct ego-aware representations of past observations, how to organize and update memories across contexts, and how to retrieve relevant experience for current navigation decisions. As a result, they remain vulnerable to redundant historical frames, context forgetting, spatial misalignment, and the inability to transfer useful experience across contexts.
In this paper, we propose
MemoryVLN
, a unified memory-driven navigation system organized around memory construction and memory management, as illustrated in
MemoryVLN: From Ego-Aware Memory Representation to Cross-Context Memory Reuse in Vision-Language Navigation
. During memory construction,
Long Sequence Compression
combines inter-chunk budget allocation with intra-chunk key-frame selection to preserve dense recent evidence and sparse yet representative distant observations under a limited token budget.
Ego-Aware Visuospatial Representation
then integrates ViT-based 2D visual tokens, VGGT-based 3D geometric tokens, and 6D agent poses to construct spatially grounded memory tokens. During memory management,
Memory Bank
maintains in-episode experience through a FIFO short-term pool and a cosine-weighted long-term pool, while a context-level bank supports cross-context memory warm start and confidence-gated write-back. Finally,
Memory Enhancement
retrieves the Top-
K
K
memories most relevant to the current state and residually fuses them with the current-frame tokens for action prediction. Together, these modules transform accumulated observations into compact, spatially grounded, selectively retrievable, and reusable navigation experience.
Our contributions are summarized as follows:
•
We propose
MemoryVLN
, a unified memory-driven navigation system organized around memory construction and memory management, covering the complete memory process of compression, representation, storage, update, retrieval, and reuse.
•
We design four modules for the whole memory lifecycle:
Long Sequence Compression
for reducing long-history redundancy under a fixed token budget;
Ego-Aware Memory Representation
for constructing spatially grounded memories from 2D semantics, 3D geometry, and 6D agent poses;
Hierarchical Memory Bank
for maintaining in-episode and context-level experience; and
Memory Enhancement
for retrieving and fusing relevant memories.
•
Experiments on R2R-CE and RxR-CE demonstrate that MemoryVLN improves the success rate over state-of-the-art baselines by approximately 2% and 6.5%, respectively, validating the effectiveness of our memory designs for long-horizon navigation.

## Method

3.1
Problem Formulation
In VLN-CE, an agent receives an instruction
I
I
and a stream of egocentric RGB observations
{
o
t
}
t
=
1
T
\{o_{t}\}_{t=1}^{T}
. At each step
t
t
, it selects an action from a discrete set containing
MoveForward
,
TurnLeft
,
TurnRight
, and
Stop
. Long-horizon decisions require not only the current observation but also evidence accumulated within the trajectory and experience retained from previous episodes in the same environment. Instead of repeatedly encoding the complete history, MemoryVLN organizes it into an In-Episode Bank
ℬ
t
epi
\mathcal{B}^{\mathrm{epi}}_{t}
and a persistent Context-Level Bank
ℬ
ctx
\mathcal{B}^{\mathrm{ctx}}
. The navigation policy is therefore defined as
a
t
∼
p
θ
​
(
a
t
∣
I
,
o
≤
t
,
ℬ
t
epi
,
ℬ
ctx
)
.
a_{t}\sim p_{\theta}\!\left(a_{t}\mid I,o_{\leq t},\mathcal{B}^{\mathrm{epi}}_{t},\mathcal{B}^{\mathrm{ctx}}\right).
(1)
Here,
ℬ
t
epi
\mathcal{B}^{\mathrm{epi}}_{t}
contains the short- and long-term pools available at step
t
t
, while
ℬ
ctx
\mathcal{B}^{\mathrm{ctx}}
provides persistent cross-episode experience. This decomposition separates transient task evidence from reusable environmental priors.
3.2
Overview
Figure 2:
Detailed pipeline of MemoryVLN. (a)
Long Sequence Compression
performs inter-chunk budget allocation and intra-chunk key-frame selection. (b)
Ego-Aware Visuospatial Representation
integrates ViT-based 2D tokens, VGGT-based 3D tokens, and 6D agent poses. (c)
Memory Bank
maintains context-level and in-episode memories through warm start, write-back, and short-/long-term memory updates. (d)
Memory Enhancement
retrieves Top-
K
K
relevant memories and residually fuse them with the current-frame tokens for action prediction.
MemoryVLN: From Ego-Aware Memory Representation to Cross-Context Memory Reuse in Vision-Language Navigation
and
Fig. 2
show the conceptual pipeline and implementation details of MemoryVLN. The framework contains two stages,
Memory Construction
and
Memory Management
, implemented by four modules corresponding to panels (a)-(d). During construction, Long Sequence Compression bounds the visual-token budget, and Ego-Aware Visuospatial Representation attaches appearance, geometry, and pose information to the retained observations. During management, Hierarchical Memory Bank organizes in-episode and cross-episode experience, while Memory Enhancement retrieves history relevant to the current state. Instruction tokens remain intact throughout the trajectory; only the growing visual history is selectively compressed. The resulting memory-enhanced tokens are passed with the instruction to the Transformer-based Qwen2.5-VL backbone for action prediction
[
47
,
48
]
. In this way, Memory Construction converts raw observations into structured memory, while Memory Management determines when the memory is stored, retrieved, and updated.
3.3
Long Sequence Compression
Adaptive Retention Budget.
Retaining every historical frame makes the number of visual tokens grow linearly with trajectory length. Long Sequence Compression instead uses an Ebbinghaus-inspired retention prior
[
34
]
to preserve dense recent evidence and sparse representative distant observations under a bounded budget. For a history of
N
N
frames, the target retention budget is
B
⁡
(
N
)
=
min
⁡
{
N
,
max
⁡
[
B
min
,
⌊
a
+
b
​
N
⌋
]
}
.
B(N)=\min\!\left\{N,\max\!\left[B_{\min},\left\lfloor a+b\sqrt{N}\right\rfloor\right]\right\}.
(2)
Here,
B
min
B_{\min}
is the minimum budget and
a
,
b
a,b
control its sublinear growth; an optional frame cap further limits evaluation-time memory. The square-root schedule avoids abruptly discarding early landmarks while preventing the visual context from growing without bound.
Inter-Chunk Selection.
The history is first divided into
C
C
consecutive chunks
{
𝒞
i
}
i
=
1
C
\{\mathcal{C}_{i}\}_{i=1}^{C}
so that the budget can be distributed across temporal ranges. For chunk
i
i
, its age is
age
i
=
C
−
i
\mathrm{age}_{i}=C-i
, and its retention weight is
w
i
=
exp
(
−
age
i
/
S
inter
)
w_{i}=\exp(-\mathrm{age}_{i}/S_{\mathrm{inter}})
. After normalization by
w
^
i
=
w
i
/
∑
j
=
1
C
w
j
\hat{w}_{i}=w_{i}/\sum_{j=1}^{C}w_{j}
, the initial allocation is
M
i
(
0
)
=
min
⁡
{
|
𝒞
i
|
,
⌊
B
⁡
(
N
)
​
w
^
i
⌋
}
.
M_{i}^{(0)}=\min\!\left\{|\mathcal{C}_{i}|,\left\lfloor B(N)\hat{w}_{i}\right\rfloor\right\}.
(3)
More recent chunks therefore receive larger weights and denser coverage. Unused slots are assigned by the largest fractional remainders among unsaturated chunks, producing dense recent coverage while retaining selected long-range evidence.
Intra-Chunk Key-Frame Selection.
Within chunk
𝒞
i
\mathcal{C}_{i}
, frame
f
i
,
k
f_{i,k}
is sampled without replacement according to
p
i
,
k
=
exp
(
−
age
i
,
k
/
S
intra
)
∑
ℓ
exp
(
−
age
i
,
ℓ
/
S
intra
)
.
p_{i,k}=\frac{\exp(-\mathrm{age}_{i,k}/S_{\mathrm{intra}})}{\sum_{\ell}\exp(-\mathrm{age}_{i,\ell}/S_{\mathrm{intra}})}.
(4)
Unlike deterministic top-
M
i
M_{i}
selection, probabilistic sampling reduces clusters of near-duplicate frames and improves temporal diversity. The most recent frame of every sampled chunk is reserved, and the first and last frames of the complete trajectory are explicitly enforced through
ℋ
cmp
=
EnsureFirstLast
⁡
(
⋃
i
Sample
⁡
(
𝒞
i
,
M
i
)
)
\mathcal{H}^{\mathrm{cmp}}=\mathrm{EnsureFirstLast}(\bigcup_{i}\mathrm{Sample}(\mathcal{C}_{i},M_{i}))
. This two-level selection retains local continuity and distant landmarks without linearly increasing visual-token cost.
3.4
Ego-Aware Visuospatial Representation
2D and 3D Token Extraction.
This module extracts complementary appearance and geometry from the retained observations. The Qwen2.5-VL ViT produces frame-wise 2D appearance tokens
[
48
]
, while the frozen VGGT sequentially aggregates retained frames through cached historical states and outputs geometry-oriented tokens from its final state
[
46
]
. Separate patch mergers project both streams to the Qwen2.5-VL hidden dimension, after which the VGGT tokens are repeated and truncated to match the 2D-token count. The 2D stream preserves local semantic detail, whereas the 3D stream supplies structural constraints across viewpoints.
6D Ego-Pose Encoding and Alignment.
Visual appearance alone can confuse repeated landmarks or similar rooms observed from different locations. Each retained frame is therefore associated with the relative 6D pose
𝐩
t
=
[
x
t
,
y
t
,
z
t
,
roll
t
,
pitch
t
,
yaw
t
]
\mathbf{p}_{t}=[x_{t},y_{t},z_{t},\mathrm{roll}_{t},\mathrm{pitch}_{t},\mathrm{yaw}_{t}]
. Positions are normalized by a spatial scale, while Euler angles are wrapped to
[
−
π
,
π
]
[-\pi,\pi]
, normalized separately, and mapped by a fixed sinusoidal projector
ϕ
⁡
(
⋅
)
\phi(\cdot)
. Before patch merging, the ViT branch injects the pose of each retained frame as
𝐙
t
2
​
D
=
Merge
2
​
D
​
(
𝐓
t
2
​
D
+
ℬ
⁡
(
ϕ
⁡
(
𝐩
t
)
)
)
\mathbf{Z}^{2D}_{t}=\mathrm{Merge}_{2D}(\mathbf{T}^{2D}_{t}+\mathcal{B}(\phi(\mathbf{p}_{t})))
. The final VGGT state instead uses the latest retained pose, giving
𝐙
3
​
D
=
Merge
3
​
D
(
𝐓
1
:
F
3
​
D
+
ℬ
(
ϕ
(
𝐩
F
)
)
)
\mathbf{Z}^{3D}=\mathrm{Merge}_{3D}(\mathbf{T}^{3D}_{1:F}+\mathcal{B}(\phi(\mathbf{p}_{F})))
. Here,
ℬ
⁡
(
⋅
)
\mathcal{B}(\cdot)
broadcasts the pose embedding to all relevant tokens.
Token Alignment and Visuospatial Fusion.
The frame-wise tokens are concatenated as
𝐙
2
​
D
=
Concat
t
=
1
F
​
𝐙
t
2
​
D
\mathbf{Z}^{2D}=\mathrm{Concat}_{t=1}^{F}\mathbf{Z}^{2D}_{t}
, and the final VGGT tokens are repeated and truncated by
Align
⁡
(
⋅
)
\mathrm{Align}(\cdot)
. The aligned streams are fused through a geometry residual:
𝐕
=
𝐙
2
​
D
+
λ
geo
​
Align
​
(
𝐙
3
​
D
)
,
\mathbf{V}=\mathbf{Z}^{2D}+\lambda_{\mathrm{geo}}\,\mathrm{Align}(\mathbf{Z}^{3D}),
(5)
where
λ
geo
\lambda_{\mathrm{geo}}
controls the contribution of the geometric branch. This formulation keeps the pretrained ViT representation as the primary stream instead of replacing it with geometry. The resulting tokens jointly encode visual content, observation pose, and structural relations across historical viewpoints.
3.5
Hierarchical Memory Bank
Context-Level Bank and Warm Start.
The Context-Level Bank in
Fig. 2
(c) persistently stores reliable experience across episodes in the same environment. A context key combines mean-pooled visual evidence
𝐤
v
\mathbf{k}^{v}
and an optional instruction representation
𝐤
I
\mathbf{k}^{I}
:
𝐤
=
Norm
⁡
(
(
1
−
β
)
​
Norm
​
(
𝐤
v
)
+
β
​
Norm
​
(
𝐤
I
)
)
.
\mathbf{k}=\mathrm{Norm}\!\left((1-\beta)\mathrm{Norm}(\mathbf{k}^{v})+\beta\mathrm{Norm}(\mathbf{k}^{I})\right).
(6)
At the beginning of a new episode, the top-ranked entry is retrieved by cosine similarity and accepted only when its score exceeds a context threshold, preventing unrelated priors from entering the current state. For an accepted prior
𝐜
⋆
\mathbf{c}^{\star}
, warm start is performed as
𝐡
0
=
(
1
−
τ
w
)
​
𝐱
0
+
τ
w
​
𝐜
⋆
,
\mathbf{h}_{0}=(1-\tau_{w})\mathbf{x}_{0}+\tau_{w}\mathbf{c}^{\star},
(7)
and the resulting offset is broadcast to the first-frame tokens. This initialization allows the agent to reuse previously observed structure instead of rebuilding its memory.
In-Episode Level Bank.
The In-Episode Bank contains a FIFO short-term pool
ℳ
s
\mathcal{M}_{s}
and a capacity-limited long-term pool
ℳ
l
\mathcal{M}_{l}
. Recent frame patches remain intact in
ℳ
s
\mathcal{M}_{s}
, supporting local action continuity and short-range correction. When the short-term pool is full, its oldest entry is promoted to
ℳ
l
\mathcal{M}_{l}
, extending the lifetime of evidence that may become useful later. Once the long-term pool reaches capacity, an incoming entry is merged into its top-
k
k
most similar slots using coefficients adapted to cosine similarity and slot age, corresponding to the
Cosine Weighted Merge
in
Fig. 2
. This dynamic transfer preserves recent detail while compressing distant experience.
Confidence-Gated Context Write-Back.
At the final step, the system constructs a candidate context key and value from the aggregated in-episode memory. Its reliability is summarized by
γ
=
1
2
​
[
Mean
⁡
(
𝐜
s
)
+
Mean
⁡
(
𝐜
l
)
]
\gamma=\frac{1}{2}[\mathrm{Mean}(\mathbf{c}_{s})+\mathrm{Mean}(\mathbf{c}_{l})]
, where
𝐜
s
\mathbf{c}_{s}
and
𝐜
l
\mathbf{c}_{l}
are the confidence values of the short- and long-term pools. The candidate is written back only when
γ
≥
δ
\gamma\geq\delta
; this gate reduces persistent contamination from uncertain trajectories, while disabling confidence gating directly writes each valid pair. If the Context-Level Bank is full, the least-recently-used entry is replaced.
3.6
Memory Enhancement
Top-
k
k
Retrieval and Residual Fusion.
Average pooling first converts the current-frame tokens into a query
𝐪
t
\mathbf{q}_{t}
, which retrieves the top-
k
k
entries from
ℳ
s
∪
ℳ
l
\mathcal{M}_{s}\cup\mathcal{M}_{l}
. Their weights are computed as
α
t
,
j
=
softmax
j
​
(
cos
⁡
(
𝐪
t
,
𝐦
j
)
/
τ
m
)
\alpha_{t,j}=\mathrm{softmax}_{j}(\mathrm{cos}(\mathbf{q}_{t},\mathbf{m}_{j})/\tau_{m})
, yielding the summary
𝐦
¯
t
=
∑
j
∈
𝒩
k
​
(
t
)
α
t
,
j
​
𝐦
j
\bar{\mathbf{m}}_{t}=\sum_{j\in\mathcal{N}_{k}(t)}\alpha_{t,j}\mathbf{m}_{j}
. We then interpolate at the frame level using
𝐯
t
mem
=
(
1
−
ρ
)
​
𝐪
t
+
ρ
​
𝐦
¯
t
\mathbf{v}^{\mathrm{mem}}_{t}=(1-\rho)\mathbf{q}_{t}+\rho\bar{\mathbf{m}}_{t}
, and broadcast its offset to all patch tokens of frame
t
t
. The final memory-enhanced representation is
𝐕
~
=
𝐕
+
λ
mem
​
(
𝐕
mem
−
𝐕
)
.
\widetilde{\mathbf{V}}=\mathbf{V}+\lambda_{\mathrm{mem}}(\mathbf{V}^{\mathrm{mem}}-\mathbf{V}).
(8)
This two-stage fusion keeps the current observation as the primary signal while injecting distant evidence when it is relevant.
3.7
Training and Inference
MemoryVLN is trained for language-conditioned action prediction using standard VLN trajectories, without DAgger rollouts or additional navigation data. Qwen2.5-VL serves as the action-prediction backbone, while the VGGT geometry branch remains frozen. Training optimizes the task-specific visual projections, memory fusion, and action-prediction components jointly with the navigation objective. During closed-loop inference, compression, pose injection, hierarchical memory maintenance, top-
k
k
enhancement, and confidence-gated write-back are executed online. The In-Episode Bank is reset for each episode, whereas the Context-Level Bank persists within the corresponding environment scope. This asymmetric lifecycle prevents transient action noise from propagating across episodes while allowing reliable environmental experience to accumulate over time.
