# GoalSwarm: Multi-UAV Semantic Coordination for Open-Vocabulary Object Navigation

paper_id: semanticscholar:60a93b1f7ab4d97881a1202e42073c4c3fbc99df
tier: T2
source_used: html_arxiv
warning: none

## Intro

Autonomous multi-agent drone swarms are increasingly applied in search and rescue, environmental monitoring, and infrastructure inspection, where the success of the mission relies on a team’s ability to collaboratively explore unknown environments and locate targets. This requires both efficient exploration and semantic understanding under limited onboard resources.
A number of researches explore the ability of the robot swarms to navigate efficiently by relying on modular pipelines that combine mapping and planning. For instance, SLAM-based navigation with robot swarm proposed by Friess et al.
[
1
]
enables distributed mapping, while graph-based methods by Walker et al.
[
2
]
coordinate exploration in partially observable environments. However, such methods rely on a complex preprocessing of the drone observation data and multiple bulky sensors, limiting the payload capacity of the drone. Several works aim to achieve semantic mapping with 3D neural reconstruction, e.g., NeuroSwarm by Zhura et al.
[
3
]
. While achieving high reliability and planning optimization, these approaches are computationally demanding, thus limiting the speed of the navigation.
The above-mentioned methods either lack semantic flexibility or are computationally expensive, making their application limited for drones. To bypass these limitations in the Object-goal Navigation (ObjectNav) problem, we propose GoalSwarm, a decentralized multi-UAV framework for zero-shot ObjectNav. The developed pipeline builds a lightweight 2D semantic map instead of a full 3D reconstruction of the environment and integrates foundation models with a Bayesian Value Map for efficient, uncertainty-aware exploration, enabling scalable and robust multi-agent target navigation.
Fig. 1:
Open vocabulary semantic coordination for multi-UAV object-goal navigation

## Method

Our proposed framework,
GoalSwarm
, coordinates a swarm of
N
N
UAVs to achieve open-vocabulary object-goal navigation in unknown, photorealistic indoor environments. The system is fully decentralized: each UAV maintains a local perception and mapping pipeline, periodically synchronizes with the swarm, and independently selects exploration targets. The framework comprises four primary modules described below.
Fig. 2:
Multiple agents process vision-language cues, perform local planning, and share semantic maps.
III-A
System Overview
At each timestep
t
t
, UAV
j
∈
{
1
,
…
,
N
}
j\in\{1,\ldots,N\}
executes the following loop:
1.
Observe
: Acquire RGB-D frame
(
𝐈
t
j
,
𝐃
t
j
)
(\mathbf{I}_{t}^{j},\mathbf{D}_{t}^{j})
and odometry pose
𝐩
t
j
=
(
x
,
y
,
z
,
θ
)
\mathbf{p}_{t}^{j}=(x,y,z,\theta)
.
2.
Perceive
: Run zero-shot grounding to detect target objects and compute a detection confidence
v
t
j
∈
[
0
,
1
]
v_{t}^{j}\in[0,1]
.
3.
Map
: Project depth into a 2D top-down semantic occupancy grid and update the Bayesian value map with
v
t
j
v_{t}^{j}
.
4.
Coordinate
: Extract frontiers from the shared map, score them via UCB, and select the optimal frontier.
5.
Navigate
: Execute depth-based reactive navigation toward the selected waypoint using a PID controller.
III-B
Collaborative Semantic Mapping
Each UAV constructs and maintains a 2D top-down semantic occupancy map
ℳ
∈
ℝ
W
×
W
×
(
2
+
K
)
\mathcal{M}\in\mathbb{R}^{W\times W\times(2+K)}
, where
W
=
⌊
L
/
r
⌋
W=\lfloor L/r\rfloor
is the map width,
L
L
is the physical map extent (24 m),
r
=
5
r=5
cm is the cell resolution, and
K
=
16
K=16
is the number of semantic categories.
III-B
1
Depth-to-Voxel Projection
Given a depth image
𝐃
t
∈
ℝ
H
×
W
f
\mathbf{D}_{t}\in\mathbb{R}^{H\times W_{f}}
from a camera with an intrinsic matrix
𝐊
\mathbf{K}
and horizontal field of view
ϕ
\phi
, we first compute the 3D point cloud in the camera frame:
𝐗
c
=
(
u
−
c
x
)
⋅
𝐃
⁡
(
u
,
v
)
f
,
𝐙
c
=
(
v
−
c
v
)
⋅
𝐃
⁡
(
u
,
v
)
f
\mathbf{X}_{c}=\frac{(u-c_{x})\cdot\mathbf{D}(u,v)}{f},\quad\mathbf{Z}_{c}=\frac{(v-c_{v})\cdot\mathbf{D}(u,v)}{f}
(1)
where
f
=
W
f
2
​
tan
⁡
(
ϕ
/
2
)
f=\frac{W_{f}}{2\tan(\phi/2)}
is the focal length and
(
c
x
,
c
v
)
(c_{x},c_{v})
is the principal point. The point cloud is transformed into the geocentric frame by applying a rotation
𝐑
⁡
(
α
)
\mathbf{R}(\alpha)
for the camera elevation angle
α
\alpha
and translating by the sensor height
h
s
h_{s}
:
𝐏
g
​
e
​
o
=
𝐑
⁡
(
α
)
⋅
𝐏
c
​
a
​
m
+
[
0
,
0
,
h
s
]
⊤
\mathbf{P}_{geo}=\mathbf{R}(\alpha)\cdot\mathbf{P}_{cam}+[0,0,h_{s}]^{\top}
(2)
Points are then voxelized into a 3D grid with
x
​
y
xy
-resolution
r
r
and
z
z
-resolution
r
z
r_{z}
. The voxel grid is collapsed along the height axis within a valid range
[
z
m
​
i
​
n
,
z
m
​
a
​
x
]
[z_{min},z_{max}]
relative to the agent height
h
a
h_{a}
to produce a 2D occupancy prediction:
m
^
o
​
b
​
s
(
i
,
j
)
=
𝟙
[
∑
k
=
k
m
​
i
​
n
k
m
​
a
​
x
voxel
(
i
,
j
,
k
)
>
τ
m
​
a
​
p
]
\hat{m}_{obs}(i,j)=\mathbb{1}\left[\sum_{k=k_{min}}^{k_{max}}\text{voxel}(i,j,k)>\tau_{map}\right]
(3)
where
k
m
​
i
​
n
=
⌊
25
​
cm
/
r
z
⌋
k_{min}=\lfloor 25\text{cm}/r_{z}\rfloor
and
k
m
​
a
​
x
=
⌊
(
h
a
+
50
​
cm
)
/
r
z
⌋
k_{max}=\lfloor(h_{a}+50\text{cm})/r_{z}\rfloor
define the obstacle height band, and
τ
m
​
a
​
p
\tau_{map}
is the occupancy threshold.
III-B
2
Map Fusion
The local agent-view map is transformed to the global frame via affine grid sampling using the agent’s cumulative pose. The global map is updated by element-wise max fusion:
ℳ
t
+
1
=
max
⁡
(
ℳ
t
,
𝒯
⁡
(
ℳ
^
t
l
​
o
​
c
​
a
​
l
,
𝐩
t
)
)
\mathcal{M}_{t+1}=\max(\mathcal{M}_{t},\mathcal{T}(\hat{\mathcal{M}}_{t}^{local};\mathbf{p}_{t}))
(4)
where
𝒯
⁡
(
⋅
,
𝐩
t
)
\mathcal{T}(\cdot;\mathbf{p}_{t})
denotes the spatial transformer parameterized by the agent’s pose.
III-B
3
Multi-Agent Asynchronous Synchronization
In the multi-UAV setting, each agent maintains its own local map instance. Maps are periodically broadcast and fused into a shared global map using the same max-fusion operator. Because the map is a lightweight 2D grid (
W
×
W
×
(
2
+
K
)
W\times W\times(2+K)
with
W
=
480
W=480
), the communication overhead per synchronization is approximately
480
×
480
×
18
×
4
​
B
≈
6.6
480\times 480\times 18\times 4\text{B}\approx 6.6
MB uncompressed, which can be further reduced via delta encoding.
III-C
Zero-Shot Object and Language Goal Grounding
GoalSwarm eliminates reliance on closed-vocabulary detectors by leveraging zero-shot foundation models for open-vocabulary target identification.
III-C
1
Detection Pipeline
Given an open-vocabulary target description
g
g
(e.g., “red chair”) and an RGB frame
𝐈
t
\mathbf{I}_{t}
, we employ SAM3, a direct single model for both open vocabulary detection, segmentation, and tracking.
The aggregated detection confidence is:
v
t
=
max
i
⁡
s
i
⋅
|
𝐦
i
|
H
⋅
W
f
v_{t}=\max_{i}s_{i}\cdot\frac{|\mathbf{m}_{i}|}{H\cdot W_{f}}
(5)
combining the detector’s confidence with the relative mask area to down-weight spurious small detections.
III-C
2
Bayesian Value Map
Detection confidences are spatially anchored via the
Bayesian Value Map
(BVM), a per-pixel probabilistic map tracking goal relevance. Each cell stores a mean
μ
\mu
and variance
σ
2
\sigma^{2}
. Given a new observation with mean
μ
o
​
b
​
s
\mu_{obs}
and variance
σ
o
​
b
​
s
2
\sigma^{2}_{obs}
(derived from the depth-based viewing confidence cone), the posterior is updated via Bayesian fusion:
μ
t
+
1
=
σ
o
​
b
​
s
2
​
μ
t
+
σ
t
2
​
μ
o
​
b
​
s
σ
t
2
+
σ
o
​
b
​
s
2
+
ϵ
\mu_{t+1}=\frac{\sigma_{obs}^{2}\,\mu_{t}+\sigma_{t}^{2}\,\mu_{obs}}{\sigma_{t}^{2}+\sigma_{obs}^{2}+\epsilon}
(6)
σ
t
+
1
2
=
σ
t
2
​
σ
o
​
b
​
s
2
σ
t
2
+
σ
o
​
b
​
s
2
+
ϵ
\sigma_{t+1}^{2}=\frac{\sigma_{t}^{2}\,\sigma_{obs}^{2}}{\sigma_{t}^{2}+\sigma_{obs}^{2}+\epsilon}
(7)
where
ϵ
→
0
+
\epsilon\to 0^{+}
is a regularization constant. The observation variance
σ
o
​
b
​
s
2
=
1
−
c
⁡
(
𝐱
)
\sigma^{2}_{obs}=1-c(\mathbf{x})
is derived from a depth-dependent confidence cone
c
⁡
(
𝐱
)
∈
[
c
m
​
i
​
n
,
1
]
c(\mathbf{x})\in[c_{min},1]
that attenuates with distance and angular offset from the camera optical axis:
c
⁡
(
𝐱
)
=
cos
2
⁡
(
θ
⁡
(
𝐱
)
ϕ
/
2
⋅
π
2
)
⋅
remap
​
(
c
m
​
i
​
n
,
1
)
c(\mathbf{x})=\cos^{2}\!\left(\frac{\theta(\mathbf{x})}{\phi/2}\cdot\frac{\pi}{2}\right)\cdot\text{remap}(c_{min},1)
(8)
where
θ
⁡
(
𝐱
)
\theta(\mathbf{x})
is the angle from the camera center to pixel
𝐱
\mathbf{x}
and
c
m
​
i
​
n
=
0.25
c_{min}=0.25
is the minimum edge confidence.
III-D
Decentralized Multi-UAV Coordination
III-D
1
Semantic Frontier Extraction
Frontiers (boundaries between explored free space and unknown territory) are extracted from the shared global map by detecting cells where explored area (
ℳ
[
:
,
:
,
1
]
>
0
\mathcal{M}[:,:,1]>0
) is adjacent to unexplored cells. Each frontier cluster
f
i
f_{i}
is scored using the Upper Confidence Bound (UCB) derived from the BVM:
U
⁡
(
f
i
)
=
μ
~
​
(
f
i
)
+
β
​
max
⁡
(
0
,
σ
~
2
​
(
f
i
)
)
U(f_{i})=\tilde{\mu}(f_{i})+\beta\sqrt{\max(0,\,\tilde{\sigma}^{2}(f_{i}))}
(9)
where
μ
~
​
(
f
i
)
\tilde{\mu}(f_{i})
and
σ
~
2
​
(
f
i
)
\tilde{\sigma}^{2}(f_{i})
are the median mean and variance over a circular footprint of radius
R
R
around the frontier centroid, and
β
=
1.7
\beta=1.7
controls the exploration-exploitation trade-off.
III-D
2
Cost-Utility Bidding
Multi-UAV frontier assignment is formulated as a distributed cost-utility optimization. For UAV
j
j
at position
𝐩
j
\mathbf{p}_{j}
and frontier
f
i
f_{i}
, the composite score is:
Score
j
,
i
=
ω
1
​
U
​
(
f
i
)
−
ω
2
​
C
​
(
𝐩
j
,
f
i
)
+
ω
3
​
S
​
(
f
i
)
−
𝒫
s
​
e
​
p
\text{Score}_{j,i}=\omega_{1}U(f_{i})-\omega_{2}C(\mathbf{p}_{j},f_{i})+\omega_{3}S(f_{i})-\mathcal{P}_{sep}
(10)
where
C
⁡
(
𝐩
j
,
f
i
)
C(\mathbf{p}_{j},f_{i})
is the geodesic path cost computed via the Fast Marching Method (FMM) on the occupancy grid,
S
⁡
(
f
i
)
S(f_{i})
is the frontier size (number of boundary cells), and
𝒫
s
​
e
​
p
\mathcal{P}_{sep}
is a spatial separation penalty enforcing minimum inter-UAV distance:
𝒫
s
​
e
​
p
=
λ
⋅
max
⁡
(
0
,
d
m
​
i
​
n
−
min
k
≠
j
⁡
‖
𝐩
k
−
f
i
‖
)
\mathcal{P}_{sep}=\lambda\cdot\max\!\left(0,\,d_{min}-\min_{k\neq j}\|\mathbf{p}_{k}-f_{i}\|\right)
(11)
III-D
3
Conflict Resolution and Target Pursuit
UAVs asynchronously broadcast their selected frontiers. Conflicts (two UAVs targeting the same frontier) are resolved by a priority scheme favoring the UAV with the highest score. Once a target is positively localized with high confidence (
μ
~
>
τ
g
​
o
​
a
​
l
\tilde{\mu}>\tau_{goal}
), the nearest UAV transitions from exploration to exploitation mode, navigating directly to the target coordinates.
III-E
UAV Navigation Controller
Unlike ground robots that rely on navigable surface meshes, our UAVs use a reactive depth-based navigation controller with full 3D freedom of movement.
III-E
1
Depth-Based Obstacle Avoidance
The depth image
𝐃
t
\mathbf{D}_{t}
is divided into five angular sectors (left, slight-left, center, slight-right, right). For each sector
s
s
, we compute the mean obstacle distance
d
¯
s
\bar{d}_{s}
. An obstacle is detected when
d
¯
s
<
d
s
​
a
​
f
​
e
\bar{d}_{s}<d_{safe}
, where
d
s
​
a
​
f
​
e
=
1.0
d_{safe}=1.0
m is the safety threshold. The navigation action is selected by a priority cascade:
1.
If
stuck
(position unchanged for
>
10
>10
steps): execute a random escape maneuver (backward + random turn).
2.
If
center blocked
: turn toward the direction with maximum clearance.
3.
If
goal found
(
v
t
>
τ
g
​
o
​
a
​
l
v_{t}>\tau_{goal}
): move directly forward toward the target.
4.
Otherwise: turn toward the relative angle to the selected frontier and move forward.
III-E
2
Altitude Management
UAVs operate at fixed cruise altitudes that vary by operational phase: high altitude (
h
=
3.0
h=3.0
m) for wide-area survey, medium (
h
=
2.0
h=2.0
m) for room-level search, and low (
h
=
1.5
h=1.5
m) for close-range object inspection. Altitude transitions are controlled by a PID controller.
