# SURE: Dual-Source Uncertainty-Aware Historical Memory for Aerial Vision-Language Navigation

paper_id: semanticscholar:b6002cba965799ca2e1973ae9f6479a9668336fb
tier: T2
source_used: html_arxiv
warning: none

## Intro

Aerial vision-and-language navigation (AVLN) requires UAV agents to interpret natural-language instructions and navigate to targets in outdoor environments
[
22
,
10
,
19
,
11
,
38
,
14
,
26
,
23
]
.
Compared with indoor VLN benchmarks
[
2
,
29
,
18
,
17
,
1
,
15
,
24
,
33
,
39
]
, AVLN involves larger spatial extents, changing aerial viewpoints, and more complex landmark relationships
[
35
]
.
Recent approaches explore language-guided reasoning and spatial representations for aerial navigation
[
12
,
3
]
.
Historical context also supports long-horizon navigation, through history-aware encoding
[
4
,
30
]
and structured scene representations
[
34
,
5
,
36
,
21
,
20
]
.
Fig. 1
:
Two sources of uncertainty in AVLN.
(a) Explicit semantic uncertainty: ambiguous visual–language correspondences. (b) Implicit geometric uncertainty: insufficient depth evidence for spatial relations. Both may persist in historical memory and affect target prediction.
To exploit such historical context, VLN methods have increasingly adopted explicit memory representations that keep past observations accessible during decision making, rather than relying solely on recurrent hidden states. In indoor environments, SSM
[
34
]
builds structured scene memory for global planning, HAMT
[
4
]
encodes panoramic histories with a hierarchical Transformer, and GridMM
[
36
]
projects observations onto a top-down grid for instruction-conditioned retrieval. Similar ideas have been extended to aerial navigation. AerialVLN
[
22
]
encodes previous RGB-D observations and actions in recurrent hidden states, and HETT
[
8
]
aggregates historical visual features in a spatial grid and integrates them with language and landmark information. Although these methods differ in how they represent
navigation history
, they share the goal of preserving past observations to support decision making over long-horizon navigation.
Despite these advances, historical memory is not always reliable. Existing history-aware AVLN methods mainly focus on encoding and retrieving past observations, without explicitly assessing the reliability of individual memories
[
36
,
8
]
. Consequently, instruction-conditioned retrieval may prioritize observations that are semantically relevant but perceptually unreliable. We identify two complementary sources of uncertainty underlying such unreliable historical evidence:
(i)
explicit semantic uncertainty
, which arises when occlusions, visually similar landmarks, or insufficient visual evidence lead to ambiguous correspondences between RGB regions and instruction tokens, as shown in
Figure
1
(a)
(ii)
implicit geometric uncertainty
, which arises when depth-derived spatial evidence cannot reliably support the geometric relations expressed by the instruction, as shown in
Figure
1
(b)
. Once incorporated into historical memory, these uncertain observations may be repeatedly retrieved, causing the associated errors to progressively
accumulate
over subsequent long-horizon navigation steps, thereby further interfering with target prediction.
These limitations raise a practical question:
How can an UAV agent retain useful historical evidence while preventing uncertain observations from distorting subsequent target predictions?
We address this question with
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
, a dual-
s
ource
u
nce
r
tainty-awar
e
historical memory model for AVLN. The model assesses the reliability of observations and uses it to guide historical aggregation and target updates through three components:
(i)
Semantic Alignment Uncertainty Estimation
, which quantifies explicit semantic uncertainty through the mismatch and ambiguity of RGB–instruction correspondence, measured by the cost and entropy of an optimal transport plan
(ii)
Geometric Consistency Uncertainty Estimation
, which quantifies implicit geometric uncertainty by assessing whether instruction-conditioned depth evidence consistently supports the spatial relations in the instruction. These two estimates and their interaction are combined into a joint reliability score that reduces the contribution of unreliable observations during historical aggregation
(iii)
Reliability-Guided Temporal Goal Update
, which reuses the current reliability score during inference to moderate abrupt target changes under low reliability and limit the influence of accumulated historical errors on subsequent predictions
. Experiments on the CityNav
[
19
]
benchmark demonstrate that
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
achieves strong navigation performance, highlighting the value of jointly modeling semantic and geometric uncertainty for reliable use of historical evidence in aerial navigation.
To summarize, our main contributions are as follows:
•
We propose
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
, a dual-source uncertainty-aware historical memory model for AVLN that jointly estimates explicit semantic uncertainty and implicit geometric uncertainty from visual-language correspondence and instruction-conditioned depth evidence.
•
We introduce a joint reliability score to regulate historical aggregation and temporal goal updates, reducing the contribution of unreliable memories and moderating abrupt target changes during inference.
•
Experiments on the CityNav benchmark show that our method achieves state-of-the-art performance across all evaluation splits. These results demonstrate the value of uncertainty-aware historical memory.

## Method

Fig. 2
:
Overview of
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
.
(a) Semantic and geometric uncertainty are estimated from RGB–instruction alignment and instruction-conditioned depth evidence.
(b) Instruction relevance and joint reliability guide historical aggregation within each grid cell, reducing the contribution of unreliable observations.
(c) Temporal goal update moderates large target changes under low reliability during inference, while leaving other predictions unchanged.
II-A
Task Formulation
We use CityNav
[
19
]
, a large-scale AVLN benchmark built from real-world urban scenes. CityNav requires agents to interpret visual evidence and reason about spatial relationships between landmarks and targets, providing a suitable setting for studying semantic and geometric uncertainty in navigation. At each navigation step
t
t
, the agent receives an egocentric top-down RGB image
V
t
V_{t}
, a corresponding depth image
D
t
D_{t}
, and its pose
p
t
=
(
x
t
,
y
t
,
z
t
,
θ
t
,
ψ
t
)
∈
ℝ
5
p_{t}=(x_{t},y_{t},z_{t},\theta_{t},\psi_{t})\in\mathbb{R}^{5}
, where
(
x
t
,
y
t
,
z
t
)
(x_{t},y_{t},z_{t})
denotes the spatial position, and
θ
t
\theta_{t}
and
ψ
t
\psi_{t}
denote the pitch and yaw angles, respectively.
The environment provides a preconstructed landmark map containing geographic priors
𝒢
\mathcal{G}
. When the instruction
ℐ
\mathcal{I}
refers to a landmark (
e.g
.
,
“Walsall road”
), the map specifies its location and boundary, providing a spatial reference for target localization. The agent combines these priors with the instruction and observations collected along the trajectory to guide navigation. An episode is considered successful if the agent stops within 20 navigation steps and its final horizontal position is within 20 meters of the ground-truth target:
‖
𝐱
′
−
𝐱
⋆
‖
2
≤
20
​
m
,
\left\|\mathbf{x}^{\prime}-\mathbf{x}^{\star}\right\|_{2}\leq 20\,\mathrm{m},
where
𝐱
′
\mathbf{x}^{\prime}
and
𝐱
⋆
\mathbf{x}^{\star}
denote the final UAV position and the ground-truth target position, respectively.
II-B
Model Overview
The overall architecture of
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
is illustrated in
Figure
2
. The proposed Semantic Alignment Uncertainty Estimation and Geometric Consistency Uncertainty Estimation modules are detailed in
Section
II-C
and
Section
II-D
, respectively. Reliability-aware historical aggregation is subsequently introduced in
Section
II-E
. Finally, Reliability-Guided Temporal Goal Update is presented in
Section
II-G
.
II-C
Explicit Semantic Uncertainty Modeling
Semantic Alignment Uncertainty Estimation (SAUE).
Visually similar landmarks may support several plausible matches to an instruction, while occlusion may leave insufficient evidence for a clear match. As shown in
Figure
2
(a)
, we characterize explicit semantic uncertainty through two aspects of visual-language correspondence:
semantic mismatch
and
matching ambiguity
.
Let
F
v
{F}_{v}
and
F
i
{F}_{i}
contain
M
M
regional RGB features and
N
N
valid instruction features, respectively. Two independent mappings,
ϕ
v
\phi_{v}
and
ϕ
l
\phi_{l}
, project the features into a common space and apply row-wise
ℓ
2
\ell_{2}
normalization. The resulting correspondence cost is
C
=
𝟏
−
ϕ
v
​
(
F
v
)
​
ϕ
l
​
(
F
i
)
⊤
,
{C}=\mathbf{1}-\phi_{v}({F}_{v})\phi_{l}({F}_{i})^{\top},
(1)
where
𝟏
\mathbf{1}
is an
M
×
N
M\times N
all-ones matrix. Each entry of
C
C
measures the cosine distance between a visual region and an instruction feature.
To assess these correspondences jointly, we formulate alignment as an entropy-regularized optimal transport problem
[
6
]
:
P
⋆
=
arg
​
min
Q
∈
Π
⁡
{
⟨
Q
,
C
⟩
F
−
ε
​
H
​
(
Q
)
}
,
P^{\star}=\operatorname*{arg\,min}_{Q\in\Pi}\left\{\langle Q,C\rangle_{F}-\varepsilon H(Q)\right\},
(2)
where
Q
{Q}
denotes the transport matrix to be optimized, and
Π
\Pi
contains nonnegative matrices with row sums
1
/
M
1/M
and column sums
1
/
N
1/N
. These constraints assign equal total mass to each visual region and each valid instruction feature. The entropy
H
(
Q
)
=
−
∑
i
,
j
Q
i
​
j
log
Q
i
​
j
H({Q})=-\sum_{i,j}Q_{ij}\log Q_{ij}
controls the spread of the correspondence, with
ε
>
0
\varepsilon>0
determining its regularization strength. We approximate the optimal transport plan
P
⋆
P^{\star}
using log-domain Sinkhorn iterations
[
28
]
.
The transport cost measures how well the two modalities agree, while the transport entropy measures how broadly their correspondence is distributed. We obtain the mismatch score
a
a
and ambiguity score
b
b
as
{
a
=
1
2
​
⟨
P
⋆
,
C
⟩
F
,
b
=
H
⁡
(
P
⋆
)
−
H
min
H
max
−
H
min
,
H
min
=
log
⁡
max
⁡
(
M
,
N
)
,
H
max
=
log
⁡
(
M
​
N
)
.
\left\{\begin{aligned} a&=\frac{1}{2}\left\langle P^{\star},C\right\rangle_{F},\\
b&=\frac{H(P^{\star})-H_{\min}}{H_{\max}-H_{\min}},\end{aligned}\right.\quad\begin{aligned} H_{\min}&=\log\max(M,N),\\
H_{\max}&=\log(MN).\end{aligned}
(3)
The factor
1
/
2
1/2
scales the cosine cost to
[
0
,
1
]
[0,1]
. For ambiguity, the uniform marginal constraints bound the entropy between
log
⁡
max
⁡
(
M
,
N
)
\log\max(M,N)
and
log
⁡
(
M
​
N
)
\log(MN)
; subtracting the lower bound accounts for the entropy imposed by these constraints. Both scores are clipped to
[
0
,
1
]
[0,1]
for numerical stability, and
b
b
is set to zero when only one valid instruction feature is available.
Finally, we combine the two scores and their interaction:
u
t
exp
=
f
e
​
x
​
p
​
(
a
,
b
)
,
u_{t}^{\mathrm{exp}}=f_{exp}(a,b),
(4)
where
f
e
​
x
​
p
​
(
⋅
)
f_{exp}(\cdot)
denotes a learnable weighted sum of the two scores and their interaction.
II-D
Implicit Geometric Uncertainty Modeling
Geometric Consistency Uncertainty Estimation (GCUE).
Recognizing a landmark does not necessarily determine its spatial relationship to the target. We therefore use instruction-conditioned depth evidence to estimate implicit geometric uncertainty. We characterize this uncertainty through
geometric mismatch
and
attention ambiguity
.
Let
F
d
∈
ℝ
R
×
C
d
F_{d}\in\mathbb{R}^{R\times C_{d}}
denote the
R
R
spatial depth features extracted by the depth encoder, and let
F
i
F_{i}
denote the instruction features defined in
Eq.
1
. We project the depth and instruction features into a shared space and construct an instruction query as
Z
=
Norm
⁡
(
ϕ
d
​
(
F
d
)
)
,
q
=
Norm
⁡
(
Mean
⁡
(
ϕ
l
d
​
(
F
i
)
)
)
,
Z=\operatorname{Norm}\!\left(\phi_{d}(F_{d})\right),\>q=\operatorname{Norm}\!\left(\operatorname{Mean}\!\left(\phi_{l}^{d}(F_{i})\right)\right),
(5)
where
ϕ
d
\phi_{d}
and
ϕ
l
d
\phi_{l}^{d}
are the depth and language projections, respectively.
Norm
⁡
(
⋅
)
\operatorname{Norm}(\cdot)
denotes
ℓ
2
\ell_{2}
normalization, and
Mean
⁡
(
⋅
)
\operatorname{Mean}(\cdot)
averages the valid instruction features.
The instruction query attends to the depth features to obtain an instruction-conditioned depth representation:
α
=
softmax
⁡
(
Z
​
q
τ
a
)
,
g
=
Z
⊤
​
α
,
\alpha=\operatorname{softmax}\!\left(\frac{Zq}{\tau_{a}}\right),\>g=Z^{\top}\alpha,
(6)
where
τ
a
\tau_{a}
controls the attention concentration, and
α
r
\alpha_{r}
measures the relevance of depth region
r
r
to the instruction.
We measure geometric mismatch using the cosine distance between the aggregated depth representation and the instruction query, while normalized attention entropy measures attention ambiguity:
m
=
1
−
cos
⁡
(
g
,
q
)
2
,
h
=
−
∑
r
=
1
R
α
r
​
log
⁡
α
r
log
⁡
R
.
m=\frac{1-\cos(g,q)}{2},\>h=-\frac{\sum_{r=1}^{R}\alpha_{r}\log\alpha_{r}}{\log R}.
(7)
A larger
m
m
indicates weaker geometric agreement with the instruction, while a larger
h
h
indicates more ambiguous attention over the depth regions.
Attention entropy measures how broadly the attention is distributed, but does not reflect the variation among the attended depth features. We therefore further measure their dispersion around the aggregated representation:
s
r
=
α
r
​
‖
z
r
−
g
‖
2
2
,
S
=
diag
⁡
(
s
1
,
…
,
s
R
)
.
s_{r}=\alpha_{r}\|z_{r}-g\|_{2}^{2},\>S=\operatorname{diag}(s_{1},\ldots,s_{R}).
(8)
Finally, the implicit geometric uncertainty is obtained as
u
t
imp
=
f
i
​
m
​
p
​
(
m
,
h
)
,
u_{t}^{\mathrm{imp}}=f_{imp}(m,h),
(9)
where
f
i
​
m
​
p
​
(
⋅
)
f_{imp}(\cdot)
denotes a learnable weighted sum of the two scores and their interaction.
II-E
Dual-Source Reliability-Aware Historical Aggregation
As illustrated in
Figure
2
(b)
, instruction relevance determines which historical observations are useful, while reliability determines how much they should contribute. We therefore combine the semantic and geometric uncertainty estimates defined in
Eq.
4
and Eq.
9
into an observation reliability score.
For each historical observation
j
j
, we first combine the semantic and geometric uncertainty estimates as
E
j
=
λ
e
​
u
j
exp
+
λ
d
​
u
j
imp
+
λ
e
​
d
​
u
j
exp
​
u
j
imp
,
E_{j}=\lambda_{e}u_{j}^{\mathrm{exp}}+\lambda_{d}u_{j}^{\mathrm{imp}}+\lambda_{ed}u_{j}^{\mathrm{exp}}u_{j}^{\mathrm{imp}},
(10)
where
λ
e
\lambda_{e}
,
λ
d
\lambda_{d}
, and
λ
e
​
d
\lambda_{ed}
control the contributions of the two uncertainty sources and their interaction.
We then convert the uncertainty
E
j
E_{j}
into a reliability score using
ρ
j
=
ρ
min
+
(
1
−
ρ
min
)
​
exp
⁡
(
−
E
j
)
,
\rho_{j}=\rho_{\min}+(1-\rho_{\min})\exp(-E_{j}),
(11)
where
ρ
min
\rho_{\min}
sets the minimum reliability. Thus, a larger uncertainty produces a smaller reliability score.
We first assign a relevance score
s
j
s_{j}
to each historical observation, using its highest dot-product similarity to the projected instruction features. The scores are normalized among observations in the same grid cell
[
8
]
:
β
j
=
exp
⁡
(
s
j
)
∑
k
∈
𝒥
c
exp
⁡
(
s
k
)
,
\beta_{j}=\frac{\exp(s_{j})}{\sum_{k\in\mathcal{J}_{c}}\exp(s_{k})},
(12)
where
𝒥
c
\mathcal{J}_{c}
indexes the observations stored in cell
c
c
. A larger
β
j
\beta_{j}
indicates greater relevance to the instruction relative to other observations in that cell.
We then combine instruction relevance and observation reliability to form the historical representation of each grid cell
[
8
]
:
{
(
β
j
,
ρ
j
,
v
j
)
}
j
∈
𝒥
c
⟼
H
c
\left\{(\beta_{j},\rho_{j},v_{j})\right\}_{j\in\mathcal{J}_{c}}\;\longmapsto\;H_{c}
Here,
v
j
v_{j}
denotes the projected historical feature. The relevance score
β
j
\beta_{j}
determines how strongly an observation matches the instruction, while
ρ
j
\rho_{j}
reduces the contribution of unreliable evidence.
Finally, the aggregated history is added to the candidate representation:
e
~
c
=
e
c
+
H
c
.
\tilde{e}_{c}=e_{c}+H_{c}.
(13)
TABLE I:
Comparison with state-of-the-art methods on the CityNav benchmark
. SR is the primary evaluation metric. Underlined
SR
values indicate the best results on the original CityNav dataset
[
19
]
, while
†
denotes results on the refined dataset
[
8
]
.
Bold
values indicate the best results.
Val-Seen
Val-Unseen
Test-Unseen
Category
Methods
NE
↓
\downarrow
SR
↑
\uparrow
OSR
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
OSR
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
OSR
↑
\uparrow
SPL
↑
\uparrow
Avg.SR
↑
\uparrow
Seq2Seq
[CVPR18]
257.1
1.8
7.8
1.6
317.4
0.8
8.8
0.6
245.3
1.5
8.3
1.3
1.4
CMA
[ECCV20]
240.8
1.0
9.4
0.9
268.8
0.7
7.9
0.6
252.6
0.8
9.7
0.8
0.8
Learning
MGP
[ICCV25]
56.6
10.2
22.2
7.9
72.7
6.4
15.2
5.1
85.1
6.7
18.2
5.2
7.8
NavGPT
[AAAI24]
234.5
0.0
4.3
0.0
345.5
0.0
4.5
0.0
342.9
0.0
2.4
0.0
0.0
Zero-shot
QwenVL
[arXiv23]
573.0
0.0
0.9
0.0
324.2
0.0
2.8
0.0
455.4
0.0
1.2
0.0
0.0
AerialVLN
[ICCV23]
65.6
9.8
23.8
8.6
81.8
6.8
17.9
5.7
64.1
8.1
19.1
5.9
8.2
FlightGPT
[EMNLP25]
66.1
17.6
30.3
15.8
68.1
14.7
29.3
13.2
76.2
21.2
35.4
19.2
17.8
FLAME
[AAAI25]
59.3
19.4
29.5
17.2
69.6
14.8
28.3
13.9
80.4
20.8
32.4
19.2
18.4
DroneNav
[Neuro26]
54.3
18.9
36.7
17.4
63.5
15.1
25.8
13.3
74.9
22.5
30.2
20.4
18.8
GeoNav
[PR26]
58.6
21.8
39.9
12.3
64.1
16.9
35.5
9.9
73.5
25.9
41.6
16.0
21.5
HETT
[AAAI26]
45.2
25.2
48.4
23.0
62.1
17.5
25.1
14.5
72.9
23.0
39.3
17.0
21.9
HTNav
[CVPR26]
47.2
28.3
47.9
25.1
59.8
15.9
34.4
13.6
68.5
22.2
41.0
19.6
22.1
Agentic
HETT
†
[AAAI26]
38.6
29.0
48.3
24.4
53.1
18.7
35.2
15.5
42.7
25.7
46.6
20.8
24.5
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
38.6
28.9
↑
\uparrow
0.6
47.9
24.6
57.3
19.5
↑
\uparrow
3.6
33.5
16.6
43.5
27.8
↑
\uparrow
5.6
46.6
22.8
25.4
↑
\uparrow
3.3
Ours
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
†
37.8
30.5
↑
\uparrow
1.5
48.8
26.3
52.9
20.2
↑
\uparrow
1.5
36.6
17.7
40.1
30.8
↑
\uparrow
5.1
50.7
26.4
27.2
↑
\uparrow
2.7
TABLE II:
Comparison with state-of-the-art methods on the CityNav test-unseen split across the Easy, Medium, and Hard subsets
. SR is the primary evaluation metric.
Bold
values indicate the best results.
Easy
Medium
Hard
Methods
NE
↓
\downarrow
SR
↑
\uparrow
OSR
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
OSR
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
OSR
↑
\uparrow
SPL
↑
\uparrow
Avg.SR
↑
\uparrow
Seq2Seq
[CVPR18]
238.8
3.07
14.70
2.64
246.5
0.43
3.87
0.38
253.1
0.48
4.38
0.44
1.5
CMA
[ECCV20]
260.7
0.49
16.69
0.44
241.2
1.10
7.67
1.09
253.8
0.96
1.64
0.95
0.8
MGP
[ICCV25]
98.9
6.15
39.89
5.48
90.9
6.29
21.47
6.21
90.0
6.80
12.10
6.78
6.7
GeoNav
[PR26]
66.1
26.11
40.17
15.29
53.8
22.90
39.67
17.19
68.9
16.79
22.92
12.58
21.9
HTNav
[CVPR26]
68.9
19.99
45.18
14.94
68.2
20.40
39.44
18.69
68.1
21.91
34.14
21.11
22.2
HETT
[AAAI26]
41.08
28.58
51.43
20.38
44.13
24.02
45.02
20.93
45.36
23.22
41.92
21.28
25.7
0.07451 0.16078 0.94118S0.15294 0.32157 0.87843U0.22745 0.47843 0.81961R0.30196 0.63922 0.75686E
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
\__color_backend_reset:
40.75
31.49
↑
\uparrow
2.9
53.39
24.27
40.68
30.01
↑
\uparrow
6.0
48.87
26.89
39.81
31.33
↑
\uparrow
8.1
49.18
29.16
30.8
↑
\uparrow
5.1
II-F
Auxiliary Uncertainty Learning
Since direct uncertainty annotations are unavailable, we train the two uncertainty estimators using relative cross-modal consistency. For the semantic branch, the matched RGB–instruction pair
(
F
v
,
F
i
)
(F_{v},F_{i})
is treated as a positive example, while a negative pair is constructed by cyclically shifting the instruction features within the mini-batch. The same strategy is applied to the depth–instruction pair
(
F
d
,
F
i
)
(F_{d},F_{i})
for the geometric branch.
For each branch
k
∈
{
exp
,
imp
}
k\in\{\mathrm{exp},\mathrm{imp}\}
, the matched pair is expected to have lower uncertainty than the mismatched pair. We enforce this ordering with a margin-based ranking loss:
ℒ
rank
k
=
1
|
𝒜
|
​
∑
j
∈
𝒜
[
γ
k
+
u
j
+
−
u
j
−
]
+
,
\mathcal{L}_{\mathrm{rank}}^{k}=\frac{1}{|\mathcal{A}|}\sum_{j\in\mathcal{A}}\left[\gamma_{k}+u_{j}^{+}-u_{j}^{-}\right]_{+},
(14)
where
u
j
+
u_{j}^{+}
and
u
j
−
u_{j}^{-}
denote the uncertainty scores of the positive and negative pairs, respectively,
γ
k
\gamma_{k}
is the ranking margin, and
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
The two ranking objectives are combined as
ℒ
aux
=
ω
exp
​
ℒ
rank
exp
+
ω
imp
​
ℒ
rank
imp
,
\mathcal{L}_{\mathrm{aux}}=\omega_{\mathrm{exp}}\mathcal{L}_{\mathrm{rank}}^{\mathrm{exp}}+\omega_{\mathrm{imp}}\mathcal{L}_{\mathrm{rank}}^{\mathrm{imp}},
(15)
where
ω
exp
\omega_{\mathrm{exp}}
and
ω
imp
\omega_{\mathrm{imp}}
control the contributions of the semantic and geometric branches.
The auxiliary objective is added to the original navigation loss
[
8
]
:
ℒ
total
=
λ
IL
​
(
ℒ
nav
+
ℒ
aux
)
,
\mathcal{L}_{\mathrm{total}}=\lambda_{\mathrm{IL}}\left(\mathcal{L}_{\mathrm{nav}}+\mathcal{L}_{\mathrm{aux}}\right),
(16)
where
λ
IL
\lambda_{\mathrm{IL}}
is the imitation-learning scale.
II-G
Reliability-Guided Temporal Goal Update
Reliability-Guided Temporal Goal Update (RGTU).
Reliability-aware aggregation reduces the contribution of uncertain history, but residual errors may still cause abrupt changes in the predicted target. We therefore also use reliability after prediction to regulate temporal goal updates. As shown in
Figure
2
(c)
, this inference-time adjustment combines the previous accepted goal with the current prediction only when the evidence is unreliable and the target displacement is large.
Let
g
^
t
∈
[
0
,
1
]
2
\hat{g}_{t}\in[0,1]^{2}
denote the predicted target in normalized global map coordinates, and let
g
~
t
−
1
\tilde{g}_{t-1}
denote the previously accepted target. Using the current observation reliability
ρ
t
\rho_{t}
from
Eq.
11
, we define the target displacement and update rate as
Δ
t
\displaystyle\Delta_{t}
=
‖
g
^
t
−
g
~
t
−
1
‖
2
,
\displaystyle=\|\hat{g}_{t}-\tilde{g}_{t-1}\|_{2},
(17)
η
t
\displaystyle\eta_{t}
=
η
min
+
(
1
−
η
min
)
​
ρ
t
,
\displaystyle=\eta_{\min}+(1-\eta_{\min})\rho_{t},
where
0
<
η
min
≤
1
0<\eta_{\min}\leq 1
sets the minimum contribution of the current prediction. Higher reliability gives a larger update rate and places more weight on the newly predicted target.
We trigger interpolation only when both
Δ
t
>
δ
g
\Delta_{t}>\delta_{g}
and
ρ
t
<
τ
ρ
\rho_{t}<\tau_{\rho}
hold. Here,
δ
g
\delta_{g}
is a displacement threshold in normalized map coordinates, and
τ
ρ
\tau_{\rho}
is a reliability threshold. The accepted target is
g
~
t
=
{
(
1
−
η
t
)
​
g
~
t
−
1
+
η
t
​
g
^
t
,
if triggered
,
g
^
t
,
otherwise
.
\tilde{g}_{t}=\begin{cases}(1-\eta_{t})\tilde{g}_{t-1}+\eta_{t}\hat{g}_{t},&\text{if triggered},\\
\hat{g}_{t},&\text{otherwise}.\end{cases}
(18)
The first prediction is accepted directly because no previous goal is available. For later active steps, reliable predictions and small target changes remain unchanged. When interpolation is triggered, the refined target lies between the previous accepted goal and the raw prediction. The positive update rate retains a contribution from the new prediction rather than simply holding the previous goal; it does not impose a fixed UAV movement distance. The update introduces no trainable parameters and changes neither the training objective nor the direction and progress predictions.
