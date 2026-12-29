# LERR-Nav: Learning to Coordinate Exploration, Recovery, and Reminiscing for Object Navigation

paper_id: arxiv:2610.15362
tier: H
source_used: html_arxiv
warning: none

## Intro

Object Navigation is a fundamental and challenging task in Embodied AI, requiring agents to locate specific objects in an unknown, complex environment based on a natural language description of the target category and visual information
Batra et al. (2020)
. Compared to conventional data-driven learning methods
Chaplot et al. (2020)
;
Ramakrishnan et al. (2022)
;
Chen et al. (2023)
;
Wasserman et al. (2024)
;
Yoo et al. (2024)
;
Ginting et al. (2024)
;
Wang et al. (2025)
, the zero-shot paradigm
Kuang et al. (2024)
;
Cai et al. (2025)
;
Debnath et al. (2025)
;
Yu et al. (2024)
;
Guan et al. (2024)
;
Wen et al. (2025)
;
Zhou et al. (2023)
can adapt to unseen environments without the need for additional training data. In practical scenarios, for example the open-world environments, this capability allows robots to navigate a completely new environment to retrieve specific items (e.g., a book) for patients. Furthermore, from the perspective of real-world deployment.
Early methods are primarily designed for single-floor environments. Initially,
Gadre et al. (2023)
;
Majumdar et al. (2022)
leveraged Vision-Language Model (VLM) to extract semantic features from RGB observations, which were then integrated with exploration strategies to accomplish object-goal navigation tasks. However, these approaches proved highly inefficient. With the rapid advancement of Multimodal Large Language Model (LLM), recent works seek to leverage the powerful reasoning capabilities of LLM to improve navigation efficiency. Consequently, LLM are frequently employed to select waypoints based on current RGB image
Gu et al. (2026)
;
Long et al. (2024)
;
Zhao et al. (2024)
, value map
Han et al. (2024)
;
Kuang et al. (2024)
. Nevertheless, these methods struggle to generalize to multi-floor navigation tasks. As the scale of the environment expands, the demands on the agent for complex geometric perception and path planning increase significantly.
Recent object navigation studies recognize this limitation and propose solutions for navigating across multiple floors. Spatially, methods such as
Zhang et al. (2026)
;
Zheng et al. (2026)
;
Yang et al. (2025)
utilize 3D Simultaneous Localization and Mapping (SLAM) to build maps and
Zhang et al. (2025a)
;
Yin et al. (2024)
;
Loo et al. (2025)
construct hierarchical topology maps from floors to rooms. To improve efficiency, approaches like
Gong et al. (2026)
prioritize searching nearest frontiers and rely on LLM for distant planning. Additionally, methods like
Liu et al. (2025)
;
Zhou et al. (2025)
focus on finding the shortest exploration paths, method
Cao et al. (2025)
further decomposes the exploration strategy to emulate human cognition, it does so at the cost of making each decision step heavily dependent on an LLM, leading to substantial token consumption.
Despite improving object-finding success rates by enhancing spatial representations and boosting exploration efficiency, these works overlook two critical issues.
First, their frameworks lack a well-defined strategy representation and strategy transitions; they often overemphasize exploration, leaving robots less robust during navigation and unable to cope effectively with abnormal situations. For example, the robot may fail to locate the entrance to a staircase or get stuck while attempting to reach a frontier point.
Second, their exploration strategies fail to adequately adapt to environmental variations in exploration coverage, semantic cues, and structural information and so on, making it difficult to balance exploration, exploitation, and high-level planning.
In summary, the contributions of our method are as follows: (1) Motivated by an analysis of failed navigation episodes,
we formulate robust object navigation beyond waypoint selection
as the coordination of exploration, recovery, and reminiscing.
We instantiate this formulation with four complementary
strategies: value-function-guided exploration, LLM-guided
exploration, recovery from stalled or repetitive behavior,
and memory-guided reminiscing.
(2) We introduce a learned high-level vision-language policy
to coordinate these strategies at their execution boundaries.
The policy is supported by an execution memory that combines
persistent textual summaries with time-sparsified visual
history, and is trained through a two-stage SFT curriculum
that progresses from map-centric spatial grounding to
history-aware strategy coordination.
(3) LERR-Nav achieves state-of-the-art performance on HM3D
and MP3D, improving SR over the strongest baselines by
6.9 and 3.4 percentage points, respectively.
Extensive ablations validate the contributions of the
navigation strategies, execution memory, and coordination
policy, while deployment on a Unitree Go2 quadruped
demonstrates the applicability of LERR-Nav to real-world
object navigation.

## Method

Figure 1:
LERR-Nav pipeline:
Conditioned on the target instruction and execution memory,
a learned high-level policy invokes one of four complementary
strategies: value-function-guided exploration, LLM-guided
exploration, recovery, or reminiscing.
The selected strategy interacts with the environment until
termination, after which its textual execution summary and
RGB–map records are used to update the execution memory.
The updated memory then informs the next high-level
strategy invocation, forming a closed-loop navigation process.
3.1
Task Definition
We formulate Object Navigation task, the robot needs to locate target objects in unfamiliar environments it has never encountered before. The target object
c
c
is provided as a free-form linguistic description. At each discrete time step
t
t
, the agent perceives the environment through an RGB-D sensor. Concurrently, the agent tracks its relative strategy
s
t
=
(
x
t
,
r
t
)
s_{t}=(x_{t},r_{t})
via on-board odometry, representing its position
x
t
∈
ℝ
3
x_{t}\in\mathbb{R}^{3}
and orientation
r
t
∈
S
​
O
​
(
3
)
r_{t}\in SO(3)
. The agent’s decision-making framework must select a discrete action
a
t
a_{t}
from the action space
𝒜
\mathcal{A}
: = {
MOVE_FORWARD
,
TURN_LEFT
,
TURN_RIGHT
,
LOOK_UP
,
LOOK_DOWN
,
STOP
}. The locomotion is executed in fixed increments (e.g.,
0.25
0.25
m for translation and
30
∘
30^{\circ}
for rotation). An episode is deemed a success if the agent issues a
STOP
command within a proximity threshold of
0.1
0.1
m from the target object, without exceeding a maximum budget of
500
500
steps.
3.2
Framework Overview
As illustrated in Fig.
1
, LERR-Nav is an object navigation
framework that coordinates exploration, recovery, and
reminiscing through a learned high-level policy.
During navigation, the robot maintains different maps to support
reasoning and preserve informative observations
(Sec.
3.3
). Building on these representations, the framework provides
four complementary navigation strategies, as described in Sec.
3.4
. The execution memory (Sec.
3.5
) offer agent Long-Term Memory. A learned high-level policy coordinates strategy execution
and is trained through two-stage SFT (Sec.
3.6
).
3.3
Map Representation
Visibility Map
ℳ
vis
\mathcal{M_{\text{vis}}}
. We maintain a 2D occupancy grid map by projecting depth observations into 3D point cloud and subsequently performing Bird’s Eye View projection. Based on the boundaries between explored free space and unexplored regions, we extract a set of candidate frontiers
ℱ
=
{
f
1
,
f
2
,
…
,
f
n
}
\mathcal{F}=\{f_{1},f_{2},\dots,f_{n}\}
. These frontiers are categorized into two subsets: intra-floor frontiers
ℱ
floor
\mathcal{F}_{\text{floor}}
and staircase frontiers
ℱ
stair
\mathcal{F}_{\text{stair}}
, where staircases are treated as traversable transitions. The specific geometry-based staircase detection and frontier generation logic follow the
Gong et al. (2026)
.
Exploration Value Map
ℳ
val
\mathcal{M_{\text{val}}}
. We define a value function
V
⁡
(
f
)
V(f)
for each frontier
f
∈
ℱ
floor
f\in\mathcal{F_{\text{floor}}}
as follows:
V
⁡
(
f
)
=
α
⋅
S
sem
​
(
f
)
+
β
⋅
S
dist
​
(
f
)
,
V(f)=\alpha\cdot S_{\text{sem}}(f)+\beta\cdot S_{\text{dist}}(f),
where the
S
sem
​
(
f
)
S_{\text{sem}}(f)
evaluates the semantic relevance of a frontier. Using the BLIP-2
Li et al. (2023)
, we can calculate the score by measuring the cosine similarity between an RGB observation
I
f
I_{f}
at the frontier and a set of context-aware text prompts
T
T
(e.g., bathtub or sink when the target is toilet) generated by the LLM’s common-sense reasoning.
S
dist
​
(
f
)
S_{\text{dist}}(f)
favors proximal exploration by employing a linear decay function based on the geodesic distance
d
⁡
(
r
,
f
)
d(r,f)
between the robot’s current position
r
r
and the frontier
f
f
:
S
dist
​
(
f
)
=
max
⁡
(
0
,
1
−
d
⁡
(
r
,
f
)
d
max
)
,
S_{\text{dist}}(f)=\max\left(0,1-\frac{d(r,f)}{d_{\text{max}}}\right),
where
d
max
d_{\text{max}}
represents a predefined normalization constant.
KeyPoint Map
ℳ
key
\mathcal{M_{\text{key}}}
. Inspired by the keyframes of Orb-SLAM2
Mur-Artal and Tardós (2017)
, the difference is that these keyframes are fixed onto a 2D map as keypoints. The criteria for selecting keypoints are as follows: all room entrances and frontiers with open visibility. Frontiers with open visibility can be quantified by the area of the robot’s field of view (FOV) at that point, which is not obstructed by obstacles.
We independently maintain these three distinct map layers for each floor, resulting in a global environmental representation structured as a set of floor-specific tuples:
ℳ
=
{
⟨
F
i
,
ℳ
vis
​
(
i
)
,
ℳ
val
​
(
i
)
,
ℳ
key
​
(
i
)
⟩
}
i
=
1
n
\mathcal{M}=\{\langle F_{i},\mathcal{M}_{\text{vis}(i)},\mathcal{M}_{\text{val}(i)},\mathcal{M}_{\text{key}(i)}\rangle\}_{i=1}^{n}
, where
F
i
F_{i}
denotes the
i
i
-th floor index.
3.4
Complementary Navigation Strategies
3.4.1
Value-Function-Guided Exploration Strategy
We formulate the frontier selection as an optimization problem that balances current values priors with the expected reduction in environmental uncertainty. Let
𝒵
k
\mathcal{Z}_{k}
be the observations up to step
k
k
, and
ρ
k
|
k
=
p
⁡
(
Θ
|
𝒵
k
)
\rho_{k|k}=p(\Theta|\mathcal{Z}_{k})
denote the current belief of the target
Θ
\Theta
. When the robot evaluates a candidate frontier
f
∈
ℱ
floor
f\in\mathcal{F}_{\text{floor}}
, it anticipates a future belief
ρ
^
k
+
1
|
k
=
p
⁡
(
Θ
|
𝒵
k
,
z
^
k
+
1
)
=
ℐ
⁡
(
f
|
ℱ
)
\hat{\rho}_{k+1|k}=p(\Theta|\mathcal{Z}_{k},\hat{z}_{k+1})={\mathcal{I}(f|\mathcal{F})}
, where
z
^
k
+
1
\hat{z}_{k+1}
is a virtual estimate within the FOV at
f
f
:
J
⁡
(
f
)
=
α
⁡
(
k
)
⋅
V
⁡
(
f
)
+
β
⁡
(
k
)
⋅
ℐ
⁡
(
f
|
ℱ
)
,
J(f)=\alpha(k)\cdot V(f)+\beta(k)\cdot{\mathcal{I}(f|\mathcal{F})},
where
α
⁡
(
k
)
\alpha(k)
and
β
⁡
(
k
)
\beta(k)
are factors that change with the environment, and will be explained later,
V
⁡
(
f
)
V(f)
is the prior value, and
ℐ
⁡
(
f
|
ℱ
)
\mathcal{I}(f|\mathcal{F})
quantifies the expected uncertainty reduction.
To compute this, we first project the FOV at
f
f
to obtain the coverage area
S
1
S_{1}
. For the set of semantic scores
𝒞
\mathcal{C}
at the boundaries of
S
1
S_{1}
, we apply a Gaussian kernel
G
⁡
(
⋅
)
G(\cdot)
to estimate the spatial information density
d
⁡
(
𝐩
)
=
G
⁡
(
𝒞
)
d(\mathbf{p})=G(\mathcal{C})
.
To account for the redundancy and overlap between multiple frontiers, the total estimated uncertainty
f
1
​
_
​
u
f_{1\_u}
for a frontier is adjusted by considering the mutual information between overlapping coverage areas. Specifically, the integrated uncertainty at
f
f
is formulated as:
ℐ
⁡
(
f
|
ℱ
)
=
∫
S
1
​
(
f
)
d
⁡
(
𝐩
)
​
𝑑
𝐩
+
∑
f
j
∈
ℱ
,
j
≠
f
Area
​
(
S
1
​
(
f
)
∩
S
1
​
(
f
j
)
)
,
\mathcal{I}(f|\mathcal{F})=\int_{S_{1}(f)}d(\mathbf{p})d\mathbf{p}+\sum_{f_{j}\in\mathcal{F},j\neq f}\text{Area}\left(S_{1}(f)\cap S_{1}(f_{j})\right),
where
Area
​
(
S
1
​
(
f
)
∩
S
1
​
(
f
j
)
)
\text{Area}(S_{1}(f)\cap S_{1}(f_{j}))
represents the spatial overlap between the estimated coverage of frontier
f
f
and its neighbors
f
j
f_{j}
, more details can be found in the Appendix
4
.
α
⁡
(
k
)
\alpha(k)
and
β
⁡
(
k
)
\beta(k)
are adapted based on the Exploration Reward (ER), which characterizes the robot’s exploration progress and the remaining environmental potential at time
k
k
. The exploration reward
ER
​
(
k
)
\text{ER}(k)
is defined as a multi-factor metric:
ER
​
(
k
)
=
σ
1
⋅
|
U
⁡
(
k
)
|
|
E
|
+
σ
2
⋅
N
frontier
​
(
k
)
N
total
+
σ
3
⋅
(
1
−
k
K
max
)
,
\text{ER}(k)=\sigma_{1}\cdot\frac{|U(k)|}{|E|}+\sigma_{2}\cdot\frac{N_{\text{frontier}}(k)}{N_{\text{total}}}+\sigma_{3}\cdot\left(1-\frac{k}{K_{\text{max}}}\right),
(1)
where
|
U
⁡
(
k
)
|
/
|
E
|
|U(k)|/|E|
represents the ratio of the unexplored area to the total environment size at step
k
k
,
N
frontier
​
(
k
)
/
N
total
N_{\text{frontier}}(k)/N_{\text{total}}
denotes the current density of discovered frontiers, and the final term introduces a temporal decay to prioritize rapid exploration in the early stages of the mission. The strategy-dependent coefficients
α
⁡
(
k
)
\alpha(k)
and
β
⁡
(
k
)
\beta(k)
are updated as follows:
β
⁡
(
k
)
=
β
max
⋅
ER
​
(
k
)
,
α
⁡
(
k
)
=
α
min
⋅
(
1
−
ER
​
(
k
)
)
.
\beta(k)=\beta_{\text{max}}\cdot\text{ER}(k),\alpha(k)=\alpha_{\text{min}}\cdot(1-\text{ER}(k)).
3.4.2
LLM-Guided Exploration Strategy
A local room and object topology map is first constructed to enhance the accuracy of LLM predictions. First, the current RGB image is divided based on the regions of doorframes. Then, each RGB image is processed using RAM
Zhang et al. (2024)
to classify the object categories, and Place365
Zhou et al. (2017)
is used to identify the room types, ultimately generating descriptions for different rooms. Following this, prompts are designed to allow LLM to evaluate, in conjunction with the visibility map and the current RGB image, whether a frontier point is suitable for exploration.
3.4.3
Recovery Strategy
As shown in Fig.
5
(b), when dealing with distant frontier point, the A* algorithm is first applied on the 2D visibility map to compute a collision-free path from the current position to the target. By employing an interval sampling method, several intermediate points are generated along the path. The target, therefore, becomes to traverse all the intermediate points, and after testing, the robot successfully resumes normal movement.
As shown in Fig.
5
(e), when handling nearby frontier points, LLM is used to generate fine-grained action commands by integrating the RGB image and the local map.
3.4.4
Reminiscing Strategy
Following the completion of single-floor exploration, a two-stage reminiscing process is initiated to ensure thoroughness and facilitate multi-floor transitions. This process relies on
ℳ
key
\mathcal{M_{\text{key}}}
, where each point preserves a corresponding RGB observation on the global map. This integration allows the LLM to perform joint spatial-semantic reasoning by synthesizing the global geometric structure with localized visual data. As shown in Fig.
5
, the reminiscing logic is executed in two hierarchical stages:
Target Verification
. The LLM first reviews the aggregate keypoint collection to identify potential nodes where the target object may have been overlooked. Upon selecting candidate keypoints, the system extracts the RGB images for a secondary, fine-grained confirmation. If verified, the robot navigates to the specific coordinates and executes a terminal approach to the target.
Look for Staircase
. If no potential target locations are identified, the LLM shifts focus to detecting potential staircase entrances to enable vertical mobility. The robot employs the PointNav
Wijmans et al. (2022)
policy to navigate toward the keypoint with the highest probability of containing a staircase. Final alignment with the staircase entrance is achieved through LLM-guided fine-grained action.
3.5
Execution Memory with Time Sparsification.
We maintain an
execution memory that combines textual summaries of all
completed strategy executions with a sliding window of
RGB observations and map snapshots.
Let
t
k
t_{k}
denote the environment timestep of the
k
k
-th
high-level decision.
Execution segment
j
j
begins when a strategy is invoked
at
t
j
t_{j}
and ends when it terminates at
t
j
+
1
t_{j+1}
.
For each completed segment, we record a textual summary
e
j
e_{j}
and a temporally ordered sequence of RGB–map pairs:
𝐕
j
=
(
(
,
,
,
,
,
)
)
t
∈
𝒯
j
,
\mathbf{V}_{j}=\bigl((t,I_{t},M_{t})\bigr)_{t\in\mathcal{T}_{j}},
where
𝒯
j
\mathcal{T}_{j}
contains the recorded timesteps
within segment
j
j
,
I
t
I_{t}
is the RGB observation, and
M
t
M_{t}
is the corresponding rendered navigation map.
The summary
e
j
e_{j}
describes the executed strategy, its
observed outcome, the start and end locations, and the
rooms or landmarks encountered during execution.
At decision
k
k
, the visual window contains at most
the
W
W
most recent completed execution segments:
𝒲
k
=
{
j
∣
max
⁡
(
1
,
k
−
W
)
≤
j
≤
k
−
1
}
.
\mathcal{W}_{k}=\left\{j\mid\max(1,k-W)\leq j\leq k-1\right\}.
We apply time sparsification to the visual records
within this window.
Specifically, we measure the age of segment
j
j
by its
distance from the current decision,
a
=
k
−
j
a=k-j
, and assign
it a non-increasing visual retention budget
b
⁡
(
a
)
b(a)
:
b
⁡
(
a
+
1
)
≤
b
⁡
(
a
)
,
|
𝐕
~
j
(
k
)
|
≤
min
⁡
{
|
𝐕
j
|
,
b
⁡
(
k
−
j
)
}
,
b(a+1)\leq b(a),\left|\widetilde{\mathbf{V}}_{j}^{(k)}\right|\leq\min\left\{|\mathbf{V}_{j}|,\,b(k-j)\right\},
where
𝐕
~
j
(
k
)
\widetilde{\mathbf{V}}_{j}^{(k)}
is the retained
visual subsequence of segment
j
j
at decision
k
k
.
The retained RGB observations and map snapshots remain
paired, with their original timestamps and chronological
order preserved.
Time sparsification therefore reduces the number of
historical snapshots rather than their spatial resolution.
The resulting execution memory is
ℰ
k
=
(
ℋ
k
,
𝒱
k
)
,
ℋ
k
=
(
e
1
,
…
,
e
k
−
1
)
,
𝒱
k
=
(
(
j
,
𝐕
~
j
(
k
)
)
)
j
∈
𝒲
k
.
\mathcal{E}_{k}=\left(\mathcal{H}_{k},\mathcal{V}_{k}\right),\mathcal{H}_{k}=(e_{1},\ldots,e_{k-1}),\mathcal{V}_{k}=\left(\left(j,\widetilde{\mathbf{V}}_{j}^{(k)}\right)\right)_{j\in\mathcal{W}_{k}}.
As the window advances, visual records outside
𝒲
k
\mathcal{W}_{k}
are removed from the coordinator’s visual
memory, while their textual summaries remain in
ℋ
k
\mathcal{H}_{k}
.
3.6
High-Level Policy
We instantiate the high-level coordination policy with
Qwen2.5-VL-7B-Instruct
Bai et al. (2025)
.
Rather than predicting low-level action, the agent
determines which navigation strategy to invoke after the
active strategy terminates, as shown in Fig.
2
.
Figure 2:
Pipeline of the high-level coordination policy.
At the
k
k
-th decision, execution memory offers
textual summaries of all completed strategy executions
(
e
1
,
…
,
e
k
−
1
e_{1},\ldots,e_{k-1}
), and historical RGB
observations and map snapshots to the agent.
Stage I: Map-Centric Spatial and Trajectory
Understanding.
The first stage adapts the model to the map representation
used by the navigation system through map-centric visual
question answering (VQA).
We construct a task-specific VQA dataset from rendered
navigation maps and their associated execution records:
𝒟
map
=
{
(
𝐌
,
q
,
y
)
}
,
\mathcal{D}_{\mathrm{map}}=\left\{(\mathbf{M},q,y)\right\},
where
𝐌
=
(
M
τ
1
,
…
,
M
τ
L
)
\mathbf{M}=(M_{\tau_{1}},\ldots,M_{\tau_{L}})
is a temporally ordered sequence of map snapshots,
q
q
is a map-related question, and
y
y
is the reference
answer.
The questions cover three complementary aspects:
spatial configuration
, including the number
and relative distribution of marked frontier candidates;
map evolution
, including changes in observed
regions across snapshots; and
trajectory interpretation
, including movement
direction, displacement, and repeated traversal of
previously visited areas.
We optimize a unified answer-generation objective:
ℒ
map
​
(
θ
)
=
−
𝔼
𝒟
map
​
[
|
y
|
−
1
​
∑
j
=
1
|
y
|
log
⁡
P
θ
​
(
y
j
∣
𝐌
,
q
,
y
<
j
)
]
.
\mathcal{L}_{\mathrm{map}}(\theta)=-\mathbb{E}_{\mathcal{D}_{\mathrm{map}}}\Bigl[|y|^{-1}\sum_{j=1}^{|y|}\log P_{\theta}(y_{j}\mid\mathbf{M},q,y_{<j})\Bigr].
where the expectation is taken over
(
𝐌
,
q
,
y
)
∼
𝒟
map
(\mathbf{M},q,y)\sim\mathcal{D}_{\mathrm{map}}
,
θ
\theta
denotes the trainable model parameters
and
y
<
j
y_{<j}
denotes the preceding answer tokens.
Details of dataset construction, question templates,
answer annotation rules, and representative VQA examples
are provided in Appendix
.
Stage II: Supervised Strategy Coordination.
Starting from the Stage I checkpoint, we further adapt the
model to coordinate navigation strategies through supervised
demonstrations. The training inputs follow the same organization as policy inference.
We collect navigation rollouts under the high-level guidance
of GPT-6 Astra
OpenAI (2026)
, which determines which navigation strategy
to invoke at each decision boundary.
Rollouts that achieve task success are retained and subjected
to manual quality screening.
An LLM-based annotation tool then organizes the retained
demonstrations into strategy-execution segments, with segment
boundaries aligned with the recorded strategy invocations
and terminations.
For each recorded decision
k
k
, we reconstruct the execution
memory using only the preceding completed segments.
The input is
𝐱
k
=
Pack
⁡
(
g
,
ℋ
k
,
𝒱
k
)
\mathbf{x}_{k}=\operatorname{Pack}(g,\mathcal{H}_{k},\mathcal{V}_{k})
,
where
ℋ
k
\mathcal{H}_{k}
contains the preceding textual execution
summaries and
𝒱
k
\mathcal{V}_{k}
is constructed using the same
sliding-window and time-sparsification mechanism as inference.
Different decision points provide execution histories of
varying lengths.
The reference strategy
s
k
ref
s_{k}^{\mathrm{ref}}
is the strategy
invoked by the teacher at decision
k
k
.
Let
y
k
y_{k}
denote its textual encoding.
The resulting supervised dataset is
𝒟
coord
=
{
(
𝐱
k
,
y
k
)
}
.
\mathcal{D}_{\mathrm{coord}}=\left\{(\mathbf{x}_{k},y_{k})\right\}.
Observations and execution outcomes resulting from
s
k
ref
s_{k}^{\mathrm{ref}}
are excluded from
𝐱
k
\mathbf{x}_{k}
.
Likewise, each historical summary is restricted to information available when its corresponding execution ended.
We optimize the reference strategy outputs using
ℒ
coord
​
(
θ
)
=
−
𝔼
𝒟
coord
​
[
|
y
|
−
1
​
∑
j
=
1
|
y
|
log
⁡
P
θ
​
(
y
j
∣
𝐱
,
y
<
j
)
]
,
\mathcal{L}_{\mathrm{coord}}(\theta)=-\mathbb{E}_{\mathcal{D}_{\mathrm{coord}}}\Bigl[|y|^{-1}\sum_{j=1}^{|y|}\log P_{\theta}(y_{j}\mid\mathbf{x},y_{<j})\Bigr],
where the expectation is taken over
(
𝐱
,
y
)
∼
𝒟
coord
(\mathbf{x},y)\sim\mathcal{D}_{\mathrm{coord}}
.
This stage trains the agent to associate execution history
with subsequent strategy invocations.
Dataset statistics are reported in the experimental setup.
