# LightVLN: Efficient Aerial Vision-and-Language Navigation with Compact Memory and History-Guided Local Aggregation

paper_id: semanticscholar:4219ddaa846fbf9cf0362c3fca26933ab4a2fbaf
tier: T2
source_used: html_arxiv
warning: none

## Intro

Aerial vision-and-language navigation (VLN) enables unmanned aerial vehicles (UAVs) to follow long-horizon natural-language instructions from visual observations in complex three-dimensional environments
[
1
]
. It requires the UAV to connect instructions with visual observations and predict a sequence of actions toward the navigation goal. The AerialVLN benchmark established a foundation for this task through simulated aerial environments, annotated navigation trajectories, and a cross-modal alignment baseline
[
1
]
. Subsequent platforms expanded the realism and scale of aerial navigation data, supporting the development of more advanced navigation models
[
2
,
3
]
. Recent methods further improve spatial reasoning and long-horizon decision making through explicit spatial representations, semantic subgoals, grounded targets, and learned multimodal policies
[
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
.
Aerial navigation models have increasingly adopted larger language backbones and richer visual histories. Video-based navigation models
[
9
,
10
]
and aerial foundation-model policies
[
3
,
8
,
11
]
use large pretrained multimodal backbones for visual grounding and action prediction. Meanwhile, long-horizon aerial navigation has motivated retaining information across observation sequences through selected-frame histories
[
3
,
8
]
, structured spatiotemporal memory
[
12
,
13
]
, and relevance-aware or causal history integration
[
14
,
11
]
. These mechanisms provide access to historical visual information for subsequent navigation decisions. However, the use of larger language backbones and richer visual histories also brings substantial computation and memory demands at inference
[
9
,
15
]
.
Deploying aerial navigation models on resource-constrained UAV platforms remains challenging
[
15
]
. In particular, large backbones and extensive visual context increase computation and memory demands at inference. Recent deployment-oriented systems improve efficiency through optimized inference pipelines, lightweight action generation, shared perception, and fast–slow or asynchronous execution
[
15
,
16
,
17
]
. Complementary to these deployment-oriented techniques, we target a compact language backbone and compact representations of both historical and current observations. Lightweight aerial VLN therefore also requires reducing the intrinsic resource demands of the navigation policy while preserving its navigation capability.
Designing such a policy poses two challenges: constructing low-cost historical memory that remains useful for action prediction, and compressing the current observation while preserving navigation-relevant spatial information.
First, for historical memory, existing aerial VLN methods typically control temporal redundancy and computation through keyframe selection or compact history representations
[
3
,
8
,
13
]
. These strategies reduce memory cost by limiting the number of retained observations or compressing their representations.
NativeMEM
[
18
]
addresses this trade-off by compressing each historical frame into a single action-supervised token, enabling substantially longer and denser visual histories. It constructs memory through a separately optimized visual-encoding path initialized from the policy’s vision encoder.
Second, for current-view compression, existing methods reduce visual redundancy through learned-query bottlenecks, regional aggregation, or language-conditioned token selection
[
19
,
20
,
9
,
21
]
. These methods effectively compress the current observation but do not exploit navigation history. DreamFly
[
11
]
incorporates historical context to enhance current-view representations through causal memory, but does not target lightweight visual token compression or low-cost memory construction.
These observations motivate an integrated lightweight design that combines low-cost historical memory with compact current-view representations.
To address these challenges, we propose LightVLN, a lightweight history-aware aerial VLN framework that combines a compact 0.5B language backbone with compact representations of both historical and current observations (Fig.
).
Each historical frame is compressed into a single token using visual features already extracted by the policy.
For the current observation, history- and instruction-conditioned local aggregation reduces 256 visual tokens to 32 while preserving navigation-relevant spatial information.
With up to 16 historical frames, the resulting visual context contains at most 48 observation-derived tokens.
We evaluate LightVLN on the public OpenFly splits
[
3
]
and AerialVLN-S
[
1
]
and conduct extensive same-backbone ablations on OpenFly. We further reconstruct a campus environment and construct a 500-episode unseen evaluation set, where LightVLN is deployed on a DJI M350 RTK with an external Jetson Orin NX 16 GB for closed-loop onboard-compute real-to-sim HIL evaluation.
The main contributions are:
1.
We propose LightVLN, a lightweight history-aware aerial VLN
framework that combines a compact 0.5B language backbone with
low-cost historical memory and compact current-view representations.
With at most 48 observation-derived tokens, LightVLN provides a compact visual interface for aerial VLN with a substantially smaller language backbone.
2.
We develop two complementary lightweight designs:
single-token historical compression that reuses visual features
already extracted by the policy, and history- and
instruction-conditioned local aggregation that reduces the current
observation from 256 to 32 visual tokens while preserving spatial
information relevant to navigation.
3.
We evaluate LightVLN on OpenFly and AerialVLN-S and conduct
extensive same-backbone ablations on OpenFly. LightVLN achieves 50.93% Test-Seen and
36.14% Test-Unseen SR on public OpenFly, outperforming the
evaluated 7B baselines on most reported OpenFly metrics, and achieves 25.83% SR on
AerialVLN-S Val-Seen. We further conduct closed-loop onboard-compute
real-to-sim HIL evaluation in a reconstructed unseen campus, where LightVLN
reaches 14.61 Hz model inference and 11.13 Hz end-to-end decision
updates on Jetson Orin NX 16 GB.
Fig. 2:
LightVLN architecture. The main inference pipeline consists
of inputs, encoding, current-observation compression, multimodal token
interface, and action prediction. A persistent memory branch constructs
one compact representation for each observed frame and updates the
historical memory after action prediction. At
H
=
16
H=16
, the policy
receives at most 48 observation-derived tokens together with the
instruction.

## Method

LightVLN combines a compact 0.5B language backbone with compact
historical and current visual representations. At decision step
t
t
,
it predicts
a
t
=
π
θ
​
(
I
t
,
ℒ
,
M
t
)
a_{t}=\pi_{\theta}(I_{t},\mathcal{L},M_{t})
from the current RGB
observation
I
t
I_{t}
, instruction
ℒ
\mathcal{L}
, and historical tokens
M
t
=
[
m
t
−
H
t
,
…
,
m
t
−
1
]
M_{t}=[m_{t-H_{t}},\ldots,m_{t-1}]
, where
0
≤
H
t
≤
H
0\leq H_{t}\leq H
and
H
=
16
H=16
is the default history capacity.
Figure
2
illustrates the five-stage inference
pipeline: inputs, encoding, current-observation compression, multimodal
token interface, and action prediction. In parallel, a persistent memory
branch constructs a compact representation of each observed frame and
updates the historical memory across decision steps.
III-A
Inputs and Encoding
At each decision step, the model receives the current RGB observation
I
t
I_{t}
, the instruction
ℒ
\mathcal{L}
, and the historical memory
M
t
M_{t}
constructed from previous observations.
For visual encoding, frozen DINOv2
[
22
]
and
SigLIP
[
23
]
encoders produce aligned
16
×
16
16\times 16
patch grids from
I
t
I_{t}
. Features at corresponding spatial locations are
concatenated into
X
t
∈
ℝ
256
×
d
r
X_{t}\in\mathbb{R}^{256\times d_{r}}
, where
d
r
=
2176
d_{r}=2176
.
An MLP projector maps them to
F
t
=
P
V
​
(
X
t
)
∈
ℝ
256
×
d
F_{t}=P_{V}(X_{t})\in\mathbb{R}^{256\times d}
,
where
d
=
896
d=896
is the language-model width.
For instruction encoding, Qwen’s tokenizer and token-embedding layer
[
24
]
produce
E
ℒ
=
[
e
1
,
…
,
e
L
]
∈
ℝ
L
×
d
E_{\mathcal{L}}=[e_{1},\ldots,e_{L}]\in\mathbb{R}^{L\times d}
.
These encoded representations are subsequently used by the
single-token historical compression, history- and instruction-conditioned
current-observation aggregation, multimodal token interface, and action
prediction modules.
III-B
Single-Token Historical Compression
Following the single-token memory design of
NativeMEM
[
18
]
, we construct one token per
historical frame using visual features already extracted by the policy.
A learned input-independent query
q
0
N
∈
ℝ
d
r
q_{0}^{N}\in\mathbb{R}^{d_{r}}
pools the
current-frame features
X
t
X_{t}
using multi-head attention (MHA):
m
¯
t
=
MHA
⁡
(
q
0
N
,
X
t
,
X
t
)
,
m
t
=
LN
⁡
(
P
M
​
(
m
¯
t
)
)
∈
ℝ
d
.
\bar{m}_{t}=\operatorname{MHA}(q_{0}^{N},X_{t},X_{t}),\qquad m_{t}=\operatorname{LN}(P_{M}(\bar{m}_{t}))\in\mathbb{R}^{d}.
(1)
The tokenizer uses eight attention heads with internal width 2176, reducing the
256
×
2176
256\times 2176
visual features
to a single
2176
2176
-dimensional representation
m
¯
t
\bar{m}_{t}
.
The memory projector
P
M
P_{M}
maps the cached representations to the
language-model width
d
=
896
d=896
. At decision step
t
t
, the cached features
from previous frames are projected and normalized to form
M
t
=
[
m
t
−
H
t
,
…
,
m
t
−
1
]
M_{t}=[m_{t-H_{t}},\ldots,m_{t-1}]
.
Persistent memory update.
After action prediction, the current representation
m
¯
t
\bar{m}_{t}
is
appended to a first-in, first-out (FIFO) cache. The cache retains the
most recent
H
H
frame representations and discards the oldest one when
its capacity is exceeded. The updated cache is used to construct
M
t
+
1
M_{t+1}
for the next decision step. This design requires no additional memory encoder or online re-encoding of historical images.
III-C
History- and Instruction-Conditioned Local Aggregation
The current observation contains 256 visual tokens in
F
t
F_{t}
. To obtain
a compact representation while retaining spatial coverage, we use the
historical memory and instruction to guide local aggregation.
History-conditioned instruction representation.
We first mean-pool the valid instruction embeddings to obtain a global
instruction representation
e
G
e_{G}
. The historical tokens are zero-left-padded to length
H
H
and summarized
along the temporal dimension by a shared
H
→
→
1
H\!\to\!32\!\to\!1
MLP
with GELU activation:
h
t
=
𝒯
ϕ
​
(
PadLeft
⁡
(
M
t
)
)
,
h_{t}=\mathcal{T}_{\phi}\bigl(\operatorname{PadLeft}(M_{t})\bigr),
(2)
where
𝒯
ϕ
\mathcal{T}_{\phi}
is applied independently to each feature channel,
yielding
h
t
∈
ℝ
d
h_{t}\in\mathbb{R}^{d}
.
We then use the history representation to select instruction content
relevant to the current navigation state:
e
sel
=
Attn
⁡
(
W
q
​
h
t
,
E
ℒ
​
W
k
⊤
,
E
ℒ
)
,
e_{\mathrm{sel}}=\operatorname{Attn}\left(W_{q}h_{t},\,E_{\mathcal{L}}W_{k}^{\top},\,E_{\mathcal{L}}\right),
(3)
where
Attn
\operatorname{Attn}
denotes single-head scaled dot-product attention
and
e
sel
∈
ℝ
d
e_{\mathrm{sel}}\in\mathbb{R}^{d}
is the history-conditioned instruction
representation. When no historical observation is available,
we set
e
sel
=
e
G
e_{\mathrm{sel}}=e_{G}
.
To retain the global instruction semantics while incorporating
history-conditioned information, we combine the two representations as
e
ref
=
e
G
+
γ
⁡
(
e
sel
−
e
G
)
,
e_{\mathrm{ref}}=e_{G}+\gamma(e_{\mathrm{sel}}-e_{G}),
(4)
where
γ
\gamma
is a learnable scalar initialized to zero. The resulting
e
ref
e_{\mathrm{ref}}
is used to guide current-view aggregation.
Local aggregation.
To preserve spatial coverage under a compact token budget, we partition
the
16
×
16
16\times 16
current-view feature grid into 32 non-overlapping
4
×
2
4\times 2
regions. The refined instruction representation is projected
into a shared visual query
q
V
=
W
V
​
e
ref
q_{V}=W_{V}e_{\mathrm{ref}}
. For each region,
we locally aggregate its eight visual tokens as
α
t
,
r
,
j
\displaystyle\alpha_{t,r,j}
=
softmax
j
∈
ℛ
r
⁡
(
f
t
,
j
⊤
​
q
V
d
)
,
\displaystyle=\operatorname{softmax}_{j\in\mathcal{R}_{r}}\left(\frac{f_{t,j}^{\top}q_{V}}{\sqrt{d}}\right),
(5)
z
t
,
r
\displaystyle z_{t,r}
=
∑
j
∈
ℛ
r
α
t
,
r
,
j
​
f
t
,
j
,
\displaystyle=\sum_{j\in\mathcal{R}_{r}}\alpha_{t,r,j}f_{t,j},
where
ℛ
r
\mathcal{R}_{r}
denotes the
r
r
-th local region. This produces one
token per region, reducing the current observation from 256 to 32 visual
tokens while maintaining fixed spatial coverage. The resulting tokens
form
Z
t
∈
ℝ
32
×
d
Z_{t}\in\mathbb{R}^{32\times d}
.
III-D
Multimodal Token Interface and Action Prediction
The current-view tokens
Z
t
Z_{t}
, instruction embeddings
E
ℒ
E_{\mathcal{L}}
, and valid historical tokens
M
t
M_{t}
are assembled into
the input sequence of Qwen2.5-0.5B. A learned MEM-BOS embedding marks
the beginning of the historical block, and a learnable 896-dimensional
ACT query is appended at the end:
𝒮
t
=
[
BOS
,
Z
t
,
E
ℒ
,
MEM-BOS
,
M
t
,
ACT
]
.
\mathcal{S}_{t}=[\mathrm{BOS},Z_{t},E_{\mathcal{L}},\text{MEM-BOS},M_{t},\mathrm{ACT}].
(6)
Only valid historical tokens are included and are ordered from oldest
to newest. Under causal attention, the final ACT query attends to all
preceding valid tokens. At
H
=
16
H=16
, the current and historical visual
blocks contain at most
32
+
H
t
≤
48
32+H_{t}\leq 48
observation-derived tokens,
excluding the instruction and special tokens.
Let
h
t
ACT
∈
ℝ
896
h_{t}^{\mathrm{ACT}}\in\mathbb{R}^{896}
denote the final hidden state at the ACT position. A lightweight MLP action head with one hidden layer and LayerNorm maps this representation to eight action logits, followed by softmax for the action distribution.
III-E
Two-Stage Training
We first obtain a well-trained single-frame Base policy with the
32-token current-view representation but without historical memory.
Starting from this Base policy, we adopt a two-stage training strategy
to learn stable single-token historical representations. All stages use
cross-entropy supervision over the demonstrated actions.
Stage 1: memory representation learning.
We freeze the well-trained Base policy and optimize only the historical
tokenizer, memory projector, and MEM-BOS embedding. The 32-token
current-frame pathway is retained, while the compressed historical tokens
are introduced through the multimodal token interface in
Eq. (
6
). After Stage 1, the historical tokenizer is frozen
and used to generate the historical features cached for Stage 2.
Stage 2: memory-augmented policy training.
We train the final policy using the cached historical features. The
historical tokenizer and visual encoders remain frozen, while all
remaining trainable modules are jointly optimized.
