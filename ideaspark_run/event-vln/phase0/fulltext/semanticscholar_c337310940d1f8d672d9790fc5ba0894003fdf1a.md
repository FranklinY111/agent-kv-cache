# Beyond Episodic Recall: Experience-to-Knowledge Evolution for Lifelong Embodied Navigation

paper_id: semanticscholar:c337310940d1f8d672d9790fc5ba0894003fdf1a
tier: T2
source_used: html_arxiv
warning: none

## Intro

Figure 1
:
Motivation of EvoNav.
(a) The trade-off between core persistent semantic-memory footprint and partial path length, which weights partial task progress by the path efficiency of successful subtasks, on MFMON.
(b) Appearance-recall memories retain snapshots or high-dimensional visual
features and return previously observed views, whereas EvoNav consolidates
interaction histories into sparse experience atoms and evolves
environment-specific structural knowledge.
Zero-shot ObjectNav systems combine semantic mapping with goal-directed exploration to search unfamiliar scenes
[
51
,
45
,
44
]
. Practical agents, however, often execute successive goals in the same multi-floor environment, where past observations and traversal can inform later search. This calls for accumulating reusable knowledge across tasks
[
38
,
6
]
.
Existing memory-enhanced navigation methods represent past experience in several forms. Image-based methods directly retain visual snapshots or multi-view observations for later retrieval
[
41
,
36
]
. Feature-based methods project language-aligned semantic embeddings into 3D space, producing spatial feature maps that support open-vocabulary queries
[
19
,
31
,
21
]
. Other methods adopt structured representations, organizing perceived entities, spatial topology, and interaction history into object-relation, hierarchical, or persistent memory graphs for semantic reasoning and decision-making
[
17
,
33
,
39
,
29
,
9
]
. In multi-floor environments, 3D traversability modeling and floor connectivity further make cross-floor navigation decisions executable
[
50
,
26
]
. Together, these directions establish important foundations for experience reuse, structured reasoning, and cross-floor sequential navigation.
Despite this progress, a gap remains, as illustrated in Figure
1
, between lightweight experience accumulation and learning environment-specific structural knowledge. Accumulating visual observations and high-dimensional spatial features increases storage and maintenance costs as interaction grows
[
41
]
, but their immediate value is often limited to relocating a previously observed target. Scene graphs are commonly designed to organize perceptual entities or provide task-time relational context, focusing on semantic reasoning and decision-making rather than distilling repeated traversal and task outcomes into compact, feedback-calibrated memory
[
17
,
42
,
43
,
20
]
. Likewise, external commonsense priors can guide exploration
[
51
,
45
]
, but may not reflect the structure of the current environment
[
49
]
. In contrast, repeated object co-occurrences, behavior-supported transitions, and task feedback provide direct signals for learning how a particular environment is organized. We therefore ask:
how can an agent retain reusable navigation experience compactly, and evolve it into environment-specific knowledge that guides subsequent searches?
Inspired by two-timescale learning
[
27
]
, we formulate a memory-learning paradigm coupling fast online consolidation with slow environment-specific knowledge evolution.
Accordingly, we propose
EvoNav
, a two-timescale experience-to-knowledge framework for lifelong embodied navigation. Drawing on the atomic notes and dynamic links of Zettelkasten
[
22
,
40
]
, EvoNav represents local interactions as sparse experience atoms containing semantic, spatial, relational, and feedback cues without imposing a fixed object=room hierarchy. At the fast timescale,
online experience consolidation
merges repeated observations into existing atoms and maintains perceptual and behavior-supported transition links. At the slow timescale,
experience-to-knowledge evolution
transforms these atom-level relations into environment-specific category-level co-occurrence and transition patterns, while task outcomes calibrate the goal-conditioned reliability of each atom. For each new goal,
Atom=Graph Evidence Propagation
(AGEP) combines direct atom evidence with learned structural support. The fused evidence is then propagated over perceptual and transition links to rank relevant atoms. Atom=object binding and traversability checks then ground the selected atoms into executable navigation targets.
Our main contributions are as follows:
•
Sparse experience atom memory.
We introduce sparse experience atoms that compactly encode navigation-relevant semantic, spatial, and feedback cues, without relying on a fixed object-room hierarchy or persistently storing visual snapshots and per-voxel high-dimensional semantic features.
•
Memory evolution across timescales.
We coordinate online experience consolidation with slower experience-to-knowledge evolution, integrating repeated observations into experience and learning environment-specific structural knowledge from co-occurrences, behavioral transitions, and task feedback for subsequent searches.
•
Experience-graph reasoning and grounded navigation.
We combine direct evidence with learned structural support, using atom-ObjectMap binding and feasibility checks on the current traversability map to turn historical experience into actionable navigation candidates across tasks and floors.
•
Comprehensive evaluation and real-world deployment.
Experiments on single-goal, sequential multi-floor, and multimodal navigation demonstrate strong path efficiency with a compact persistent-memory footprint. Deployment on a real mobile robot further validates the feasibility of the system.

## Method

We propose EvoNav, which organizes navigation observations and interaction feedback into sparse atomic experience. As shown in Figure
2
, EvoNav has two core modules. The first, illustrated in Fig.
2
(a)-(c), performs two-timescale
Experience-to-Knowledge evolution
by retaining stable observations through online consolidation and extracting environment-specific structural knowledge at a slower timescale. The second, shown in Fig.
2
(d), uses
Atom-Graph Evidence Propagation
(AGEP) to combine direct experience evidence with learned structural knowledge and retrieve goal-relevant atoms. These atoms are then grounded into executable navigation targets through instance binding and traversability checks. At time
t
t
, the atomic experience memory is:
ℳ
t
=
(
𝒜
t
,
ℰ
t
,
𝒦
t
)
,
\mathcal{M}_{t}=(\mathcal{A}_{t},\mathcal{E}_{t},\mathcal{K}_{t}),
(1)
where
𝒜
t
\mathcal{A}_{t}
is the set of atoms,
ℰ
t
\mathcal{E}_{t}
contains experience links, and
𝒦
t
\mathcal{K}_{t}
represents reusable scene knowledge derived within the current episode. Atoms and experience links are updated online, while category-level summaries and feedback calibration are refreshed at subtask boundaries. The system separately maintains a compact ObjectMap and a goal-independent traversability map. The former provides instance-level geometry for grounding, whereas the latter uses obstacle information to validate candidate positions and support path planning.
3.0 Problem Definition
Given a goal sequence
(
g
1
,
…
,
g
K
)
(g_{1},\ldots,g_{K})
in the same unknown environment, the agent receives
g
k
g_{k}
only when the current subtask starts and cannot access future goals during earlier subtasks. At time
t
t
, it selects an action using RGB-D observations, its current pose, and accumulated memory. It searches for the current goal, declares that the goal has been found, and moves to the next subtask according to the task protocol. Maps and memory are retained across subtasks and reset at the start of a new episode.
3.1
Sparse Experience Representation
Our system builds a compact geometric ObjectMap and an atomic experience memory in parallel from the same RGB-D stream. Object masks are projected into 3D, clustered, and associated across frames to update ObjectMap instances with compact spatial extent, multi-class confidence, and observation support. A separate goal-independent traversability map supports candidate validation and path planning. Inspired by Zettelkasten
[
22
,
1
,
40
]
, a note-taking method that organizes experience as interconnected atomic notes, we consolidate object observations and their interaction context into sparse experience atoms. Each atom retains compact spatial summaries, semantic evidence, past observation positions, and task feedback. The ObjectMap provides compact instance-level geometry for grounding, whereas atom memory accumulates reusable historical experience for knowledge evolution and later search. Specifically, an atom is represented as:
a
i
=
(
𝒢
i
,
𝒮
i
,
𝒱
i
,
𝒪
i
,
ℱ
i
)
.
a_{i}=(\mathcal{G}_{i},\mathcal{S}_{i},\mathcal{V}_{i},\mathcal{O}_{i},\mathcal{F}_{i}).
(2)
The spatial support
𝒢
i
=
(
𝐜
i
,
𝐁
i
,
h
i
)
\mathcal{G}_{i}=(\mathbf{c}_{i},\mathbf{B}_{i},h_{i})
contains a 3D center estimated from object point clouds, a bounding box, and a height-level index. Semantic evidence takes a sparse multi-label form:
𝒮
i
=
{
(
y
,
s
i
y
,
n
i
y
)
}
y
∈
𝒴
i
,
q
i
y
=
s
i
y
∑
u
∈
𝒴
i
s
i
u
+
ϵ
,
\mathcal{S}_{i}=\{(y,s_{i}^{y},n_{i}^{y})\}_{y\in\mathcal{Y}_{i}},\qquad q_{i}^{y}=\frac{s_{i}^{y}}{\sum_{u\in\mathcal{Y}_{i}}s_{i}^{u}+\epsilon},
(3)
where
𝒴
i
\mathcal{Y}_{i}
is the set of classes recorded by the atom,
s
i
y
s_{i}^{y}
is the fused detection confidence,
n
i
y
n_{i}^{y}
is the observation count, and
ϵ
\epsilon
is a small constant for numerical stability. The normalized evidence
q
i
y
q_{i}^{y}
measures support for a class relative to other interpretations, retaining class ambiguity across repeated observations.
𝒱
i
\mathcal{V}_{i}
stores a bounded set of past observation positions and observation metadata, while
𝒪
i
\mathcal{O}_{i}
records local object proximity and same-frame co-visibility. The feedback state
ℱ
i
\mathcal{F}_{i}
records successes, false-positive stops, and timeouts. To characterize the historical reliability of atom
i
i
for goal
g
g
, we maintain a goal-conditioned Beta belief and define the direct memory evidence as:
θ
i
g
∼
Beta
⁡
(
α
i
g
,
β
i
g
)
,
D
i
g
=
q
i
g
​
𝔼
​
[
θ
i
g
]
=
q
i
g
​
α
i
g
α
i
g
+
β
i
g
.
\theta_{i}^{g}\sim\operatorname{Beta}(\alpha_{i}^{g},\beta_{i}^{g}),\qquad D_{i}^{g}=q_{i}^{g}\mathbb{E}[\theta_{i}^{g}]=q_{i}^{g}\frac{\alpha_{i}^{g}}{\alpha_{i}^{g}+\beta_{i}^{g}}.
(4)
Here,
α
i
g
\alpha_{i}^{g}
and
β
i
g
\beta_{i}^{g}
accumulate positive and negative feedback evidence, respectively, and are updated from subtask outcomes using soft evidence counts. Atoms store compact geometry, class evidence, and sparse relations without keeping high-dimensional vision-language embeddings at every voxel. The ObjectMap retains the instance geometry.
3.2
Two-Timescale Experience-to-Knowledge Evolution
This module updates experience memory at two timescales. The online stage continuously absorbs and compresses local observations, while the slower stage evolves accumulated experience, links, and feedback into reusable environment-specific structural knowledge at subtask boundaries.
Online Experience Consolidation.
RGB-D perception produces an object observation
o
t
=
(
𝐜
t
,
𝐁
t
,
y
t
,
s
t
,
𝐯
t
)
o_{t}=(\mathbf{c}_{t},\mathbf{B}_{t},y_{t},s_{t},\mathbf{v}_{t})
, which contains the point cloud center, bounding box, class, detection confidence, and observation position. A two-level association rule merges new observations into existing atoms. Strong association relies on bounding-box overlap or close spatial
agreement. A broader weak association is allowed only for
semantically compatible observations. A new atom is created when no valid association exists.
Repeated observations consolidate geometry and semantics through incremental updates:
𝐜
i
+
=
m
i
​
𝐜
i
+
𝐜
t
m
i
+
1
,
s
i
y
t
,
+
=
n
i
y
t
​
s
i
y
t
+
s
t
n
i
y
t
+
1
,
\mathbf{c}_{i}^{+}=\frac{m_{i}\mathbf{c}_{i}+\mathbf{c}_{t}}{m_{i}+1},\qquad s_{i}^{y_{t},+}=\frac{n_{i}^{y_{t}}s_{i}^{y_{t}}+s_{t}}{n_{i}^{y_{t}}+1},
(5)
where
m
i
m_{i}
is the total observation count. A newly observed class is initialized with its current confidence. The bounding box is updated to the axis-aligned box enclosing past and current observations, and past observation positions are stored.
The online stage also maintains:
ℰ
t
=
ℰ
t
per
∪
ℰ
t
tra
.
\mathcal{E}_{t}=\mathcal{E}_{t}^{\mathrm{per}}\cup\mathcal{E}_{t}^{\mathrm{tra}}.
(6)
At the graph level, the atom-local relation records in
𝒪
i
\mathcal{O}_{i}
form
ℰ
t
per
\mathcal{E}_{t}^{\mathrm{per}}
, with repeated observations
increasing their support counts. Transition links
ℰ
t
tra
\mathcal{E}_{t}^{\mathrm{tra}}
are formed from successive atom
activations that satisfy movement and time-gap constraints, and record the source, destination, and transition distance. These links retain perceptual relations and behavioral order, forming an experience structure that changes with interaction.
Environment-Specific Knowledge Evolution.
At the end of each subtask, slow memory combines consolidated observations, experience links, and execution feedback into:
𝒦
t
=
(
𝒦
t
co
,
𝒦
t
tra
,
𝒦
t
fb
)
,
\mathcal{K}_{t}=(\mathcal{K}_{t}^{\mathrm{co}},\mathcal{K}_{t}^{\mathrm{tra}},\mathcal{K}_{t}^{\mathrm{fb}}),
(7)
which respectively encode category associations, transition links
ℰ
t
tra
\mathcal{E}_{t}^{\mathrm{tra}}
used in graph propagation, and
feedback-calibrated atom reliabilities
R
i
g
R_{i}^{g}
. All are derived from
experience within the current episode without predefined
class-to-room rules.
For classes
u
,
v
u,v
, let
N
N
be the current number of atoms,
N
u
N_{u}
the number
containing class
u
u
, and
N
u
​
v
N_{uv}
the number of distinct atoms supporting
relation
(
u
,
v
)
(u,v)
. We define
P
^
t
​
(
u
)
=
N
u
/
N
\widehat{P}_{t}(u)=N_{u}/N
and
P
^
t
​
(
u
,
v
)
=
N
u
​
v
/
N
\widehat{P}_{t}(u,v)=N_{uv}/N
, and measure their association relative to
independent occurrence using a positive pointwise mutual information form:
I
t
​
(
u
,
v
)
=
[
log
⁡
P
^
t
​
(
u
,
v
)
+
ϵ
max
⁡
(
P
^
t
​
(
u
)
​
P
^
t
​
(
v
)
,
ϵ
)
]
+
,
I_{t}(u,v)=\left[\log\frac{\widehat{P}_{t}(u,v)+\epsilon}{\max(\widehat{P}_{t}(u)\widehat{P}_{t}(v),\epsilon)}\right]_{+},
(8)
where
[
x
]
+
=
max
⁡
(
x
,
0
)
[x]_{+}=\max(x,0)
.
Information gain alone does not indicate whether a relation has enough observation support. To turn it into scene knowledge for later retrieval, we combine repeated support, class specificity, and relation source quality into a bounded predictive association score:
κ
t
​
(
u
,
v
)
=
(
1
−
e
−
I
t
​
(
u
,
v
)
)
​
(
1
−
e
−
n
u
​
v
)
​
ξ
u
​
v
​
ρ
u
​
v
,
\kappa_{t}(u,v)=(1-e^{-I_{t}(u,v)})(1-e^{-n_{uv}})\xi_{uv}\rho_{uv},
(9)
where
n
u
​
v
n_{uv}
is the relation support count. Class specificity
ξ
u
​
v
\xi_{uv}
measures spatial distinctiveness based on class prevalence in the current memory, while
ρ
u
​
v
\rho_{uv}
measures evidence quality based on relation sources.
κ
t
​
(
u
,
v
)
\kappa_{t}(u,v)
measures how strongly observing
u
u
supports prioritizing its associated region when searching for
v
v
. This form reduces the influence of accidental co-occurrence and common classes. The predictive association scores serve as edge weights in the class knowledge:
𝒦
t
co
=
{
(
u
,
v
,
κ
t
​
(
u
,
v
)
)
}
.
\mathcal{K}_{t}^{\mathrm{co}}=\{(u,v,\kappa_{t}(u,v))\}.
(10)
For a query goal
g
g
, if a context class
y
y
recorded by atom
a
i
a_{i}
has an experience-supported association with
g
g
, then
κ
t
​
(
y
,
g
)
\kappa_{t}(y,g)
provides an indirect search cue. We combine these class cues with local object relations, transition patterns, and feedback into goal-specific structural support:
L
i
g
=
Ψ
⁡
(
a
i
,
g
,
𝒦
t
)
,
L_{i}^{g}=\Psi(a_{i},g,\mathcal{K}_{t}),
(11)
where
Ψ
\Psi
is a fixed bounded evidence aggregation function over class associations, local relations, transition context, task feedback, and distance to historical anchors.
Task feedback increases
α
i
g
\alpha_{i}^{g}
after success and
β
i
g
\beta_{i}^{g}
after a false positive, while timeouts and other failures receive weaker negative feedback. Slow evolution both calibrates experience reliability and extracts scene structure, allowing later queries to use accumulated experience.
As illustrated in Fig.
3
, repeated scene observations are first consolidated into sparse atoms in a shared world coordinate system and subsequently evolved, through recurring atom relations, into category-level environment-specific structural knowledge.
Figure 3
:
Experience-to-Knowledge evolution in an explored scene.
Left: a bird’s-eye view of the observed HM3D scene. Middle: consolidated
atoms in the shared world coordinate system. Right: category-level
structural knowledge evolved from atom relations, including proximity,
atom-level co-visibility, and frame-level category co-visibility.
3.3
AGEP-Guided Geometric Grounding
Atom-Graph Evidence Propagation.
When a new goal
g
g
arrives, retrieval considers both direct goal observations and indirect structural cues. We refer to this goal-conditioned evidence initialization, graph propagation, and candidate ranking process as Atom-Graph Evidence Propagation (AGEP). Specifically, we calibrate
L
i
g
L_{i}^{g}
using the goal-conditioned atom reliability and bound its magnitude to obtain effective structural evidence
L
¯
i
g
\bar{L}_{i}^{g}
. For atoms with clear goal observations, we further limit the structural increment to reduce context interference in choosing among instances of the same class. We then fuse it with direct evidence
D
i
g
D_{i}^{g}
using noisy-or:
E
i
(
0
)
,
g
=
1
−
(
1
−
D
i
g
)
​
(
1
−
L
¯
i
g
)
.
E_{i}^{(0),g}=1-(1-D_{i}^{g})(1-\bar{L}_{i}^{g}).
(12)
We further apply bounded evidence propagation over the experience graph. Let
𝒩
⁡
(
i
)
\mathcal{N}(i)
be the neighbors linked to atom
i
i
,
w
j
​
i
∈
[
0
,
1
]
w_{ji}\in[0,1]
the coefficient for support collected from related experience
j
j
into atom
i
i
, and
k
k
the propagation round. Then:
C
i
(
k
)
,
g
\displaystyle C_{i}^{(k),g}
=
1
−
∏
j
∈
𝒩
⁡
(
i
)
(
1
−
w
j
​
i
​
E
j
(
k
)
,
g
)
,
\displaystyle=1-\prod_{j\in\mathcal{N}(i)}(1-w_{ji}E_{j}^{(k),g}),
(13)
C
¯
i
(
k
)
,
g
\displaystyle\bar{C}_{i}^{(k),g}
=
min
⁡
(
C
i
(
k
)
,
g
,
c
ctx
​
max
j
​
E
j
(
0
)
,
g
)
,
\displaystyle=\min\left(C_{i}^{(k),g},c_{\mathrm{ctx}}\max_{j}E_{j}^{(0),g}\right),
(14)
E
i
(
k
+
1
)
,
g
\displaystyle E_{i}^{(k+1),g}
=
1
−
(
1
−
E
i
(
0
)
,
g
)
​
(
1
−
C
¯
i
(
k
)
,
g
)
.
\displaystyle=1-(1-E_{i}^{(0),g})(1-\bar{C}_{i}^{(k),g}).
(15)
Here,
C
i
(
k
)
,
g
C_{i}^{(k),g}
is aggregated neighbor support,
C
¯
i
(
k
)
,
g
\bar{C}_{i}^{(k),g}
is bounded support, and
c
ctx
c_{\mathrm{ctx}}
controls the context bound. After
H
H
rounds, we obtain
E
i
g
=
E
i
(
H
)
,
g
E_{i}^{g}=E_{i}^{(H),g}
. Atoms whose goal-class support meets the minimum threshold are ranked primarily by direct evidence, while indirect candidates use propagated evidence. Both types come from atomic experience memory.
Atom-ObjectMap Grounding and Navigation.
AGEP outputs a goal-relevant atom ranking but does not directly declare success or produce control actions. Retrieved atoms are subsequently bound to instance clusters of the current goal class in the ObjectMap. For
o
j
=
(
𝐜
j
,
𝐁
j
,
p
j
g
)
o_{j}=(\mathbf{c}_{j},\mathbf{B}_{j},p_{j}^{g})
, the terms denote the instance center, bounding box, and goal-class confidence. Geometric and semantic agreement is:
ℓ
i
​
j
g
=
p
j
g
​
E
i
g
​
exp
⁡
(
−
d
x
​
y
2
​
(
i
,
j
)
2
​
σ
x
​
y
2
−
d
z
2
​
(
i
,
j
)
2
​
σ
z
2
)
​
1
+
IoU
⁡
(
𝐁
i
,
𝐁
j
)
2
,
\ell_{ij}^{g}=p_{j}^{g}E_{i}^{g}\exp\left(-\frac{d_{xy}^{2}(i,j)}{2\sigma_{xy}^{2}}-\frac{d_{z}^{2}(i,j)}{2\sigma_{z}^{2}}\right)\frac{1+\operatorname{IoU}(\mathbf{B}_{i},\mathbf{B}_{j})}{2},
(16)
where
d
x
​
y
​
(
i
,
j
)
d_{xy}(i,j)
and
d
z
​
(
i
,
j
)
d_{z}(i,j)
are the horizontal distance and absolute height difference between the atom and instance centers.
σ
x
​
y
\sigma_{xy}
and
σ
z
\sigma_{z}
are spatial matching scales, and
IoU
\operatorname{IoU}
is 3D bounding box overlap. Since
ℓ
i
​
j
g
∈
[
0
,
1
]
\ell_{ij}^{g}\in[0,1]
, we map it to a bounded score without introducing additional calibration parameters:
B
i
​
j
g
=
sigmoid
⁡
(
ℓ
i
​
j
g
)
,
sigmoid
⁡
(
z
)
=
1
1
+
e
−
z
.
B_{ij}^{g}=\operatorname{sigmoid}(\ell_{ij}^{g}),\qquad\operatorname{sigmoid}(z)=\frac{1}{1+e^{-z}}.
(17)
This monotonic mapping preserves the likelihood ordering of candidates. Let
ℱ
t
g
\mathcal{F}_{t}^{g}
denote the set of atom-instance candidates that pass the goal-class, spatial, minimum-binding-score, instance-confidence, and current-map reachability checks. Let
rank
g
⁡
(
i
)
\operatorname{rank}_{g}(i)
be the AGEP retrieval rank of atom
i
i
, and let
𝕀
sf
​
(
j
)
\mathbb{I}_{\mathrm{sf}}(j)
indicate whether instance
j
j
is on the same floor as the agent. The grounded target is selected by lexicographic maximization:
(
i
⋆
,
j
⋆
)
=
arg
​
max
(
i
,
j
)
∈
ℱ
t
g
lex
⁡
(
𝕀
sf
​
(
j
)
,
B
i
​
j
g
,
−
rank
g
⁡
(
i
)
)
.
(i^{\star},j^{\star})=\operatorname*{arg\,max}^{\mathrm{lex}}_{(i,j)\in\mathcal{F}_{t}^{g}}\left(\mathbb{I}_{\mathrm{sf}}(j),B_{ij}^{g},-\operatorname{rank}_{g}(i)\right).
(18)
The planner samples landing positions around instance
j
⋆
j^{\star}
, validates them on the obstacle-inflated traversability map, and plans with 3D A*. If no executable instance binding exists, it tries past observation anchors in AGEP order; reaching an anchor triggers revisiting rather than success. When all memory candidates are infeasible, the agent returns to frontier exploration.
