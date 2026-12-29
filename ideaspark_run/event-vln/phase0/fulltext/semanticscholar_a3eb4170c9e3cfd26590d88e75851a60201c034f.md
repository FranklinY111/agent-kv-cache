# CoReMem: Coverage-Aware Multi-Resolution Spatial Memory for Vision-Language Navigation

paper_id: semanticscholar:a3eb4170c9e3cfd26590d88e75851a60201c034f
tier: T2
source_used: html_arxiv
warning: none

## Intro

Figure 1
:
Representative spatial representations for vision-language navigation (VLN).
(a) Visual history and implicit memory. (b) Fixed-range local bird’s-eye-view (BEV). (c) Persistent multi-resolution memory with object–region semantics.
Vision-language navigation (VLN) requires agents to navigate
unseen environments by following natural-language instructions
and interpreting sequential visual
observations
[
4
,
16
]
.
Figure
1
contrasts visual-history, local-map,
and persistent multi-resolution spatial representations.
Under partial observability, exploration continually adds
spatial evidence, yet the policy has a bounded context
for each decision.
The challenge is therefore not simply to remember more,
but to organize accumulated evidence into a compact
representation that preserves useful spatial structure.
Recent work enhances navigation through visual-history
compression
[
38
,
35
]
,
implicit or hybrid spatial
representations
[
37
,
31
,
29
]
,
and explicit grid, topological, or semantic
memory
[
9
,
32
,
40
,
1
]
.
Geometry-aware BEV and hierarchical scene representations
further enrich spatial
context
[
36
,
18
,
30
]
.
These developments motivate a complementary question:
what spatial structure should be preserved when
persistent memory is organized into a fixed number
of map tokens?
Bounding token count alone does not determine which
spatial evidence remains represented.
Selecting nearby cells can omit distant observations,
whereas uniform coarsening can obscure local geometry.
Independently selecting objects and regions can also
retain a region while excluding its owner.
We formulate this as budgeted spatial organization with
two structural requirements: preserving observed geometric
support during refinement and retaining object–region
associations during semantic selection.
We present
CoReMem
, a coverage-aware
multi-resolution spatial memory framework that separates
persistent memory accumulation from fixed-budget
representation construction.
CoReMem incrementally integrates RGB-depth (RGB-D) observations
using provided poses and maintains geometric and
object-centric memories in a shared world frame.
Its
Coverage-Constrained Spatial Abstraction
(CCSA) prioritizes finer geometry near the agent
while retaining coarse summaries elsewhere.
Complete observed-child replacement preserves the
support of selected roots without ancestor–descendant
duplication.
This guarantee covers all observed geometric support
when the coarsest roots fit the budget, and only
retained roots otherwise.
Object-first selection additionally ensures that every
selected region has a represented owner.
The map interface reserves 80 geometric, 32 object,
and 32 region slots.
A type-aware spatial encoder models their relations
and produces embeddings that condition a frozen navigation
policy alongside visual observations and the instruction.
Action supervision, masked reconstruction, and
observation–text alignment train the map-side modules.
The fixed budget bounds map-token positions, not persistent
storage or end-to-end computation.
Our main contributions are:
•
Coverage-preserving spatial organization.
We introduce CCSA to allocate geometric resolution
within a fixed node budget through non-overlapping
hierarchical refinement that preserves the observed
support of retained roots.
•
Ownership-consistent semantic integration.
We combine object identities and observed regions
through ownership-consistent selection and type-aware
encoding, connecting geometric and semantic memory
to a fixed-length map input.
•
Empirical evaluation.
CoReMem achieves SR/SPL of 63.8%/57.6% on R2R-CE
and 61.8%/53.5% on RxR-CE unseen validation splits.
Compared with our persistent single-scale variant
using the same geometric node budget, it improves
R2R-CE SR/SPL by 2.9/3.4 percentage points.

## Method

3.1
Overview
CoReMem combines multi-resolution geometric BEV memory
with object-centric semantic memory.
The geometric component maintains world-aligned
free-space and surface-hit evidence, while object and
region nodes describe cross-view instances and their
observed spatial support.
As shown in Figure
2
,
Coverage-Constrained Spatial Abstraction (CCSA)
organizes these complementary sources into a fixed-budget
node representation through hierarchical geometric
refinement and ownership-consistent semantic selection.
A type-aware spatial encoder then produces map embeddings
that condition a frozen navigation policy.
Formally, given an instruction
ℐ
\mathcal{I}
, the agent at time step
t
t
receives an RGB image
I
t
I_{t}
, a depth observation
D
t
D_{t}
, camera intrinsics
K
K
, and the world-frame poses of the camera and the agent, denoted by
T
c
,
t
w
T_{c,t}^{w}
and
T
a
,
t
w
T_{a,t}^{w}
. We denote the full observation by
o
t
o_{t}
. CoReMem maintains a persistent spatial memory
M
t
M_{t}
and transforms it into a fixed-budget structured representation
Z
t
Z_{t}
for policy conditioning:
M
t
\displaystyle M_{t}
=
𝒰
⁡
(
M
t
−
1
,
o
t
)
,
\displaystyle=\mathcal{U}(M_{t-1},o_{t}),
(1)
Z
t
\displaystyle Z_{t}
=
f
θ
​
(
𝒮
𝐁
​
(
M
t
,
T
a
,
t
w
)
)
.
\displaystyle=f_{\theta}\!\left(\mathcal{S}_{\mathbf{B}}(M_{t};T_{a,t}^{w})\right).
where
𝒰
\mathcal{U}
denotes incremental memory fusion,
𝒮
𝐁
\mathcal{S}_{\mathbf{B}}
is the CCSA operator under node budget
𝐁
\mathbf{B}
, and
f
θ
f_{\theta}
is the learnable spatial encoder. In our implementation,
𝐁
=
(
80
,
32
,
32
)
\mathbf{B}=(80,32,32)
denotes geometry, object, and region slots, yielding
Z
t
∈
ℝ
144
×
2560
Z_{t}\in\mathbb{R}^{144\times 2560}
in Eq. (
1
).
Here, multi-resolution refers to the geometric cell hierarchy; object and region nodes provide complementary instance semantics and observed spatial support. The resulting map embeddings are injected into a frozen
Qwen3-VL-4B
[
5
]
navigation policy together
with visual history and the language instruction. During map-side training, only the spatial encoder and auxiliary heads are optimized, while the navigation and perception backbones remain frozen.
3.2
Hierarchical Geometric Memory
3.2.1
World-aligned geometric integration
To establish a consistent spatial reference across viewpoints, CoReMem incrementally fuses RGB-depth (RGB-D) observations into a world-aligned geometric memory. For a pixel
(
u
,
v
)
(u,v)
with depth value
d
=
D
t
​
(
u
,
v
)
d=D_{t}(u,v)
, its 3D point in the camera frame is back-projected as
𝐩
c
=
[
(
u
−
c
x
)
​
d
/
f
x
−
(
v
−
c
y
)
d
/
f
y
−
d
]
,
𝐩
w
=
R
c
,
t
w
​
𝐩
c
+
𝐭
c
,
t
w
\mathbf{p}_{c}=\begin{bmatrix}(u-c_{x})d/f_{x}\\
-(v-c_{y})d/f_{y}\\
-d\end{bmatrix},\quad\mathbf{p}_{w}=R_{c,t}^{w}\mathbf{p}_{c}+\mathbf{t}_{c,t}^{w}
(2)
Using Eq. (
2
), we map valid pixels with camera intrinsics
(
f
x
,
f
y
,
c
x
,
c
y
)
(f_{x},f_{y},c_{x},c_{y})
and pose components
R
c
,
t
w
,
𝐭
c
,
t
w
R_{c,t}^{w},\mathbf{t}_{c,t}^{w}
from
T
c
,
t
w
T_{c,t}^{w}
. Along each valid depth ray, we accumulate free-space evidence before the endpoint and surface-hit evidence at the endpoint, producing a persistent geometric map through temporal fusion.
The geometric memory is organized into world-aligned
BEV cells with a base horizontal resolution of
0.25
​
m
0.25\,\mathrm{m}
.
To balance spatial coverage and local detail, we maintain
a hierarchy of horizontal resolutions defined by Eq. (
3
):
r
ℓ
=
0.25
⋅
2
ℓ
​
m
,
ℓ
∈
{
0
,
…
,
6
}
,
r_{\ell}=0.25\cdot 2^{\ell}\,\mathrm{m},\qquad\ell\in\{0,\ldots,6\},
(3)
corresponding to resolutions from
0.25
​
m
0.25\,\mathrm{m}
to
16
​
m
16\,\mathrm{m}
;
ℓ
\ell
is the hierarchy level.
Coarse cells summarize the observed geometric evidence within their spatial support. Refinement replaces a coarse summary with summaries of its observed subregions, exposing finer spatial variation without introducing new observations.
3.2.2
Coverage-constrained spatial abstraction
The geometric component of CCSA represents observed spatial support
with a non-overlapping set of hierarchical cells under a fixed node
budget
B
g
=
80
B_{g}=80
. Let
𝒢
\mathcal{G}
be the persistent geometric hierarchy,
Ω
⁡
(
v
)
\Omega(v)
the support of node
v
v
, and
𝒞
obs
​
(
v
)
\mathcal{C}_{\mathrm{obs}}(v)
its observed children. Coarse cells summarize extended observed regions,
while refinement allocates additional resolution near the agent. Algorithm
1
summarizes the procedure. The initial representation consists of the observed
16
​
m
16\,\mathrm{m}
root cells in the persistent geometric hierarchy. If the number of these roots exceeds
B
g
B_{g}
, only the nearest roots are retained, and the coverage guarantee is restricted to their observed support.
Otherwise, all observed roots are retained before refinement.
Algorithm 1
CCSA: Geometric Abstraction
1:
Map
𝒢
\mathcal{G}
, agent position
𝐩
\mathbf{p}
, budget
B
g
B_{g}
.
2:
Nodes
𝒱
\mathcal{V}
, retained support
Ω
⋆
\Omega^{\star}
, overflow flag
κ
\kappa
.
3:
ℛ
←
ObservedRoots
⁡
(
𝒢
)
\mathcal{R}\leftarrow\operatorname{ObservedRoots}(\mathcal{G})
4:
κ
←
(
|
ℛ
|
>
B
g
)
\kappa\leftarrow(|\mathcal{R}|>B_{g})
5:
if
κ
\kappa
then
6:
𝒱
←
RetainNearest
⁡
(
ℛ
,
𝐩
,
B
g
)
\mathcal{V}\leftarrow\operatorname{RetainNearest}(\mathcal{R},\mathbf{p},B_{g})
7:
return
(
𝒱
,
⋃
v
∈
𝒱
Ω
⁡
(
v
)
,
κ
)
(\mathcal{V},\bigcup_{v\in\mathcal{V}}\Omega(v),\kappa)
8:
end
if
9:
𝒱
←
ℛ
\mathcal{V}\leftarrow\mathcal{R}
;
Ω
⋆
←
⋃
v
∈
ℛ
Ω
⁡
(
v
)
\hskip 9.24994pt\Omega^{\star}\leftarrow\bigcup_{v\in\mathcal{R}}\Omega(v)
10:
for
each refinement stage
s
s
in order
do
11:
while
a feasible refinement exists for
s
s
do
12:
v
⋆
←
SelectByPriority
⁡
(
𝒱
,
s
)
v^{\star}\leftarrow\operatorname{SelectByPriority}(\mathcal{V},s)
13:
𝒱
←
(
𝒱
∖
{
v
⋆
}
)
∪
𝒞
obs
​
(
v
⋆
)
\mathcal{V}\leftarrow(\mathcal{V}\setminus\{v^{\star}\})\cup\mathcal{C}_{\mathrm{obs}}(v^{\star})
14:
end
while
15:
end
for
16:
return
(
SortByKey
⁡
(
𝒱
)
,
Ω
⋆
,
κ
)
(\operatorname{SortByKey}(\mathcal{V}),\Omega^{\star},\kappa)
Stages:
near–
0.5
​
m
0.5\,\mathrm{m}
, near–
0.25
​
m
0.25\,\mathrm{m}
, mid–
1
​
m
1\,\mathrm{m}
, and far–
2
​
m
2\,\mathrm{m}
.
Let
𝒞
obs
​
(
v
)
\mathcal{C}_{\mathrm{obs}}(v)
contain all observed immediate
children of node
v
v
. A refinement replaces
v
v
with this complete
child set only if it provides positive resolution gain and satisfies
|
𝒱
​
|
−
1
+
|
​
𝒞
obs
​
(
v
)
|
≤
B
g
.
|\mathcal{V}|-1+|\mathcal{C}_{\mathrm{obs}}(v)|\leq B_{g}.
The stages prioritize nearby support within
2
​
m
2\,\mathrm{m}
, first targeting
0.5
​
m
0.5\,\mathrm{m}
and then
0.25
​
m
0.25\,\mathrm{m}
resolution, followed by intermediate
support at
2
2
–
5
​
m
5\,\mathrm{m}
targeting
1
​
m
1\,\mathrm{m}
and distant support at
5
​
m
5\,\mathrm{m}
or beyond targeting
2
​
m
2\,\mathrm{m}
. At each stage, priority is given to replacements requiring no additional slots, followed by refinements ranked by resolution gain per added slot; ties are resolved by distance and a stable grid key.
Coverage consistency.
Let
Ω
⁡
(
v
)
\Omega(v)
denote the set of indexed finest-level
map elements represented by node
v
v
, and let
Ω
⋆
\Omega^{\star}
be the support retained at initialization.
The selected nodes form a hierarchy cut without
ancestor–descendant redundancy and satisfy
⨄
v
∈
𝒱
Ω
⁡
(
v
)
=
Ω
⋆
,
|
𝒱
|
≤
B
g
.
\biguplus_{v\in\mathcal{V}}\Omega(v)=\Omega^{\star},\qquad|\mathcal{V}|\leq B_{g}.
where
⨄
\biguplus
denotes a disjoint union. Initially, distinct roots
have disjoint support. A complete-child replacement partitions a
parent’s observed support without changing its union or overlapping
other selected cells. The coverage property therefore holds after
every refinement. This is a property of the selection procedure,
not an assumption about navigation success.
When all observed roots fit within the budget,
Ω
⋆
\Omega^{\star}
contains the complete observed base-cell support. Under root
budget overflow, the guarantee applies only to the retained roots.
Coverage refers to representation of observed support, not lossless
reconstruction of its fine-scale geometry. In particular, unobserved
locations inside a coarse cell remain unknown rather than becoming
known free space.
3.3
Object-Centric Semantic Memory
3.3.1
Cross-view instance integration
Beyond geometry, CoReMem maintains object-centric semantic memory across time. We use frozen Grounding DINO Base
[
21
]
and SAM 2.1 Hiera Base+
[
23
]
to detect
open-vocabulary instances and obtain corresponding masks. Grounding DINO provides detections over a fixed set of 55 phrases, and SAM 2.1 produces instance masks for the detected objects. After filtering unreliable depth support, valid instance pixels are projected into the world frame, providing a unified spatial reference for cross-view association.
For each instance observation, we compute a quality weight
w
i
=
q
i
det
​
q
i
mask
​
ρ
i
depth
,
w_{i}=q_{i}^{\mathrm{det}}\,q_{i}^{\mathrm{mask}}\,\rho_{i}^{\mathrm{depth}},
(4)
where
q
i
det
q_{i}^{\mathrm{det}}
,
q
i
mask
q_{i}^{\mathrm{mask}}
, and
ρ
i
depth
\rho_{i}^{\mathrm{depth}}
in Eq. (
4
) denote detection confidence, mask quality, and valid-depth support ratio, respectively. Cross-view instances are associated online using spatial proximity, appearance cues, and observed support, resulting in persistent object identities and attributes.
Each object node summarizes a persistently associated
instance, retaining its spatial attributes and
observation-derived visual-semantic information.
Object nodes therefore complement the geometric cells
with instance-level semantics, rather than assigning
a semantic label to every BEV cell.
3.3.2
Ownership-consistent semantic abstraction
Region nodes describe connected components of an
object’s observed footprint in world coordinates.
Whereas an object node summarizes a persistent instance,
a region node describes a spatially localized part of
its observed support. Region nodes are associated with
object instances; they are neither room partitions nor
additional levels of the geometric hierarchy.
Let
𝒱
t
o
\mathcal{V}_{t}^{o}
and
𝒱
t
r
\mathcal{V}_{t}^{r}
be the retained object
and region sets. Objects are selected first; region candidates are
then restricted to those belonging to retained objects. Thus,
owner
⁡
(
r
)
∈
𝒱
t
o
,
∀
r
∈
𝒱
t
r
,
\operatorname{owner}(r)\in\mathcal{V}_{t}^{o},\qquad\forall r\in\mathcal{V}_{t}^{r},
with
|
𝒱
t
o
|
≤
B
o
|\mathcal{V}_{t}^{o}|\leq B_{o}
and
|
𝒱
t
r
|
≤
B
r
|\mathcal{V}_{t}^{r}|\leq B_{r}
.
Every selected region consequently retains a resolvable object
owner. Independently truncating objects and regions could violate
this condition even when the two individual budgets are satisfied.
This structural constraint preserves instance–region associations;
it does not guarantee that the underlying detections or cross-view
associations are error-free.
Together, geometry, object, and region nodes form a typed spatial graph. We explicitly encode three types of relations:
ownership
between objects and regions,
support
between semantic nodes and geometry, and
adjacency
between neighboring geometric nodes.
3.4
Type-Aware Spatial Encoding
3.4.1
Confidence-aware node encoding
We organize geometry, object, and region nodes into a fixed layout with
80
80
,
32
32
, and
32
32
slots, respectively. Each node is represented by geometric descriptors, auxiliary statistics, and semantic features when available. To modulate the contribution of semantic cues according to observation reliability, we use the confidence gate in Eq. (
5
):
γ
i
=
w
i
1
+
w
i
.
\gamma_{i}=\frac{w_{i}}{1+w_{i}}.
(5)
The initial node representation is defined as
𝐡
i
(
0
)
=
\displaystyle\mathbf{h}_{i}^{(0)}={}
P
base
​
(
[
𝐠
i
;
𝐮
i
]
)
\displaystyle P_{\mathrm{base}}([\mathbf{g}_{i};\mathbf{u}_{i}])
(6)
+
γ
i
v
i
∑
q
∈
𝒬
P
q
(
𝐬
i
(
q
)
)
+
𝐞
τ
i
type
+
𝐞
ℓ
i
scale
,
\displaystyle+\gamma_{i}v_{i}\sum_{q\in\mathcal{Q}}P_{q}(\mathbf{s}_{i}^{(q)})+\mathbf{e}_{\tau_{i}}^{\mathrm{type}}+\mathbf{e}_{\ell_{i}}^{\mathrm{scale}},
where
𝐠
i
,
𝐮
i
\mathbf{g}_{i},\mathbf{u}_{i}
are descriptors/statistics,
P
base
,
P
q
P_{\mathrm{base}},P_{q}
are learned projections, and
𝐬
i
(
q
)
\mathbf{s}_{i}^{(q)}
is channel
q
q
. Here
𝒬
=
{
query
,
text
,
SAM
}
\mathcal{Q}=\{\mathrm{query},\mathrm{text},\mathrm{SAM}\}
,
v
i
v_{i}
is joint validity,
τ
i
\tau_{i}
is node type, and
ℓ
i
\ell_{i}
is scale. For geometric nodes, the semantic term is disabled with
v
i
=
0
v_{i}=0
; other nodes use available semantic features. This is the initialization in Eq. (
6
).
3.4.2
Relation-aware attention
Given the CCSA nodes, the encoder first applies two layers of contextual self-attention and then performs typed spatial interaction to model geometry–object–region dependencies. The attention score between node
i
i
and node
j
j
is
e
i
​
j
=
\displaystyle e_{ij}={}
(
W
Q
​
𝐡
i
)
⊤
​
(
W
K
​
𝐡
j
)
d
h
\displaystyle\frac{(W_{Q}\mathbf{h}_{i})^{\top}(W_{K}\mathbf{h}_{j})}{\sqrt{d_{h}}}
(7)
+
b
type
​
(
τ
i
,
τ
j
)
\displaystyle+b_{\mathrm{type}}(\tau_{i},\tau_{j})
+
b
spatial
​
(
Δ
​
𝐩
i
​
j
,
ℓ
i
,
ℓ
j
)
+
b
rel
​
(
r
i
​
j
)
.
\displaystyle+b_{\mathrm{spatial}}(\Delta\mathbf{p}_{ij},\ell_{i},\ell_{j})+b_{\mathrm{rel}}(r_{ij}).
where
W
Q
,
W
K
W_{Q},W_{K}
are learned projections,
d
h
d_{h}
is the head dimension,
Δ
​
𝐩
i
​
j
\Delta\mathbf{p}_{ij}
is relative displacement, and
r
i
​
j
r_{ij}
is the graph relation; the biases in Eq. (
7
) encode type, layout, and relation. CCSA selects entities, while the encoder models their interactions.
3.4.3
Policy conditioning
After typed interaction, node representations are projected into the input space of the frozen navigation policy:
𝐳
i
=
m
i
[
\displaystyle\mathbf{z}_{i}=m_{i}\big[
LN
⁡
(
W
out
​
𝐡
i
)
\displaystyle\operatorname{LN}(W_{\mathrm{out}}\mathbf{h}_{i})
(8)
+
𝐞
~
τ
i
type
+
𝐞
~
ℓ
i
scale
]
,
\displaystyle+\widetilde{\mathbf{e}}_{\tau_{i}}^{\mathrm{type}}+\widetilde{\mathbf{e}}_{\ell_{i}}^{\mathrm{scale}}\big],
Equation (
8
) uses
W
out
W_{\mathrm{out}}
as a learned projection,
m
i
m_{i}
is the validity mask, the tilded terms are projected type/scale embeddings, and
LN
\operatorname{LN}
is layer normalization. These embeddings fill reserved map-token positions and condition the frozen Qwen3-VL-4B policy with visual history and the instruction.
Representation budget.
The fixed budget bounds map-token positions, not persistent
storage or total computation.
Unused slots receive zero embeddings, preserving the fixed
policy interface as memory grows.
Visual and language inputs are outside this map-token budget.
3.5
Joint Representation Learning
We train only the map-side modules while keeping Grounding DINO, SAM 2.1, and the Qwen backbone frozen. The training objective combines navigation action supervision, masked map reconstruction, and observation-text alignment.
Action supervision.
The navigation branch uses the full map representation and optimizes the autoregressive action loss:
ℒ
act
=
−
1
|
𝒴
t
|
∑
j
∈
𝒴
t
log
p
ϕ
(
y
j
∣
ℋ
t
,
Z
t
,
ℐ
,
y
<
j
)
,
\mathcal{L}_{\mathrm{act}}=-\frac{1}{|\mathcal{Y}_{t}|}\sum_{j\in\mathcal{Y}_{t}}\log p_{\phi}(y_{j}\mid\mathcal{H}_{t},Z_{t},\mathcal{I},y_{<j}),
(9)
where Eq. (
9
) uses
𝒴
t
\mathcal{Y}_{t}
as the set of valid action-token positions,
ℋ
t
\mathcal{H}_{t}
is visual history,
y
j
y_{j}
is the
j
j
th action token, and
ϕ
\phi
are frozen policy parameters. Gradients through
Z
t
Z_{t}
update only the spatial encoder.
Masked map reconstruction.
We independently zero-mask valid semantic feature groups and geometric descriptors with probability
0.25
0.25
. The reconstruction branch omits explicit relation inputs and uses the original features and relations as fixed targets.
The auxiliary loss is
ℒ
aux
=
0.1
​
ℒ
sem
+
0.1
​
ℒ
geo
+
0.05
​
ℒ
rel
,
\mathcal{L}_{\mathrm{aux}}=0.1\mathcal{L}_{\mathrm{sem}}+0.1\mathcal{L}_{\mathrm{geo}}+0.05\mathcal{L}_{\mathrm{rel}},
(10)
where Eq. (
10
) uses
ℒ
sem
\mathcal{L}_{\mathrm{sem}}
with confidence-weighted cosine distance for masked semantic features,
ℒ
geo
\mathcal{L}_{\mathrm{geo}}
uses SmoothL1 for masked
geometric-node descriptors, and
ℒ
rel
\mathcal{L}_{\mathrm{rel}}
uses class-balanced four-class cross-entropy on valid
node pairs.
Observation-text alignment.
Detection phrases and their observation summaries are
encoded as normalized means of valid subword embeddings
from Qwen’s frozen input embedding table.
Separate projection heads align object/region states and their mean-pooled representation with phrase and summary targets, respectively, using cosine-distance losses. This branch zeros DINO query and text features to reduce shortcuts, while retaining geometry, SAM appearance, auxiliary statistics, and relations.
The alignment loss in Eq. (
11
) is
ℒ
txt
=
ℒ
txt
node
+
ℒ
txt
global
.
\mathcal{L}_{\mathrm{txt}}=\mathcal{L}_{\mathrm{txt}}^{\mathrm{node}}+\mathcal{L}_{\mathrm{txt}}^{\mathrm{global}}.
(11)
where the node term aligns object/region states with phrase targets and the global term aligns the pooled observation summary with its text target.
Overall objective.
The final training objective in Eq. (
12
) is
ℒ
=
ℒ
act
+
ℒ
aux
+
0.1
​
ℒ
txt
.
\mathcal{L}=\mathcal{L}_{\mathrm{act}}+\mathcal{L}_{\mathrm{aux}}+0.1\mathcal{L}_{\mathrm{txt}}.
(12)
