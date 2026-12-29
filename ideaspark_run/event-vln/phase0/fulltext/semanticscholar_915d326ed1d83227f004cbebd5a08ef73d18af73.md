# STEMFly: Enhancing UAV Vision-Language Navigation via Sensor Grounding, Temporal Diversity and Episodic Memory

paper_id: semanticscholar:915d326ed1d83227f004cbebd5a08ef73d18af73
tier: T2
source_used: html_arxiv
warning: none

## Intro

Vision-and-Language Navigation (VLN), a cornerstone of embodied intelligence, enables autonomous agents to interpret natural language instructions and navigate toward designated targets
[
26
,
2
,
19
]
.
As the aerial counterpart of VLN, UAV-VLN empowers Unmanned Aerial Vehicles (UAVs) with transformative real-world potential to carry out high-stakes missions, including aerial surveillance and emergency response in complex, ground-inaccessible environments, thus drawing considerable research attention
[
17
,
20
,
4
,
25
,
15
]
.
Since R2R
[
1
]
established the foundational VLN benchmark in discrete indoor settings, the field has progressively expanded toward open-world environments. AerialVLN
[
17
]
and AVDN
[
7
]
first extended language-guided navigation to UAV platforms, and CityNav
[
14
]
further scaled this paradigm to kilometer-level urban scenes. More recently, LLM-augmented approaches
[
9
,
21
,
24
,
12
]
have significantly advanced long-horizon planning and semantic understanding in aerial settings.
Despite these advances, existing UAV-VLN methods share three systematic limitations rooted in the insufficient exploitation of available contextual signals:
1) Limited Modality.
Current methods rely mainly on RGB visual streams, overlooking the rich sensor signals—such as altitude, heading, and velocity—that UAV platforms inherently provide. These signals encode navigation-critical state information, which cannot be reliably inferred from visual observations alone. This creates a notable perceptual gap between the agent’s visual perception and the state measurements provided by onboard sensors.
2) Temporal redundancy.
Existing methods mostly take only the latest single frame as visual input and fail to capture temporal dynamics along the navigation trajectory. Sequential or uniform frame sampling leads to heavily redundant observations and may overlook crucial viewpoint transitions, thereby impairing the agent’s ability to perform context-aware instruction grounding.
3) Missing episodic verification.
Current methods make termination decisions merely based on instantaneous matching between visual observations and language instructions, while neglecting accumulated navigation experience. Lacking episodic memory, agents cannot cross-check potential stopping points against historical successful navigation patterns, which frequently causes false-positive terminations, increases navigation errors and degrades overall success rates.
To holistically address these limitations, we propose
STEMFly
, a unified framework grounded in
S
ensor signals,
T
emporal diversity, and
E
pisodic
M
emory. STEMFly comprises three tightly coupled components.
Sensor-Augmented Prompt Injection (SAPI)
converts onboard sensor readings—including depth estimates and IMU measurements—into structured language prompts directly interpretable by the navigation model, bridging the modality gap without requiring additional cross-modal alignment modules.
Temporal-Diversity Frame Selection (TDFS)
selects historical frames that maximize observation diversity, ensuring the agent’s context window captures critical viewpoint transitions rather than redundant consecutive frames.
Memory-Augmented Success Verification (MASV)
maintains an episodic memory of representative frames from historically successful trajectories and retrieves semantically similar records at inference time to cross-verify termination decisions, substantially reducing false-positive stops. Equipped with these dedicated designs, we construct a unified holistic contextual grounding paradigm, which enables the agent to synergistically integrate perceptual cues across modalities, temporal evolution, and long-term navigation experience.
The main contributions of this paper are summarized as follows:
•
We propose
STEMFly
, a unified UAV-VLN framework grounded in holistic contextual grounding, which simultaneously addresses insufficient multi-modal sensing, inadequate temporal modeling, and absent episodic verification.
•
We introduce three components:
SAPI
for converting sensor readings into language prompts,
TDFS
for diversity-aware frame selection, and
MASV
for episodic-memory-based termination verification.
•
We identify and rectify systematic annotation inconsistencies in the OpenUAV benchmark that compromise fair cross-method comparison, and publicly release a corrected evaluation protocol for community-wide use.
•
Experiments demonstrate that STEMFly, built on LLaVA-1.5-7B, substantially outperforms same-generation baselines and remains competitive with concurrent methods powered by the considerably stronger Qwen-2.5-3B, establishing modular contextual grounding as an effective and backbone-agnostic improvement strategy.

## Method

Given a natural language instruction
ℒ
\mathcal{L}
, the UAV navigates through a sequence of steps
t
=
1
,
2
,
…
,
T
t=1,2,\ldots,T
. At each step
t
t
, the agent receives multi-view visual observations
𝒱
t
=
{
v
t
front
,
v
t
left
,
v
t
right
,
v
t
down
,
v
t
rear
}
\mathcal{V}_{t}=\{v_{t}^{\text{front}},\ v_{t}^{\text{left}},\ v_{t}^{\text{right}},\ v_{t}^{\text{down}},\ v_{t}^{\text{rear}}\}
from five onboard cameras, together with its 6-DoF pose
Q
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
ϕ
t
,
θ
t
,
ψ
t
)
Q_{t}=(x_{t},\ y_{t},\ z_{t},\ \phi_{t},\ \theta_{t},\ \psi_{t})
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
denotes the 3D position and
(
ϕ
t
,
θ
t
,
ψ
t
)
(\phi_{t},\theta_{t},\psi_{t})
the roll, pitch, and yaw angles, respectively. A vision-and-language model processes
ℒ
\mathcal{L}
,
𝒱
t
\mathcal{V}_{t}
, and
Q
t
Q_{t}
to predict a relative displacement waypoint
𝐩
t
=
(
Δ
​
x
t
,
Δ
​
y
t
,
Δ
​
z
t
)
\mathbf{p}_{t}=(\Delta x_{t},\ \Delta y_{t},\ \Delta z_{t})
. Navigation proceeds iteratively until the agent issues a termination signal declaring task completion, which is deemed successful if the final position lies within 20 meters of the target.
Figure 1:
Overview of STEMFly’s Navigation LLM framework.
STEMFly integrates three components to support long-horizon UAV navigation. (a) Sensor-Augmented Prompt Injection
(SAPI)
converts task instructions and IMU/depth readings into multimodal prompts for low-level guidance. (b) Temporal-Diversity Frame Selection
(TDFS)
incorporates only visually distinct frames to provide informative observations. (c) Memory-Augmented Success Verification
(MASV)
stores visual-semantic cues from successful terminations and cross-checks current observations to determine task completion. These inputs are fused by the LLM to predict waypoint features that guide UAV motion reliably.
As illustrated in Fig.
1
, STEMFly augments a base vision-and-language navigation backbone with three complementary modules. At each navigation step,
SAPI
converts onboard depth and IMU readings into structured language prompts, providing the model with sensor-grounded environmental context that complements raw visual observations. Concurrently,
TDFS
selects a diversity-aware subset of historical frames as the agent’s temporal context, ensuring that the observation window captures informative viewpoint transitions rather than redundant consecutive images. When the agent approaches a candidate stopping point,
MASV
retrieves representative frames from an episodic memory of previously successful trajectories to cross-verify the termination decision before a stop signal is issued. The enriched inputs from SAPI and TDFS are jointly fed into the backbone for waypoint prediction, while MASV operates as a post-hoc verifier that gates the final termination signal. Together, these three modules address contextual grounding across modality, time, and accumulated experience within a single unified framework.
3.1
Sensor-Augmented prompt injection
To compensate for the perceptual limitations of RGB-only visual inputs, SAPI incorporates depth and IMU signals as complementary sensing modalities.
These are handled by two dedicated submodules: a Depth-Based Obstacle Avoidance submodule and an IMU Height Guidance submodule, each converting raw sensor readings into structured language prompts directly consumable by the navigation model. Both submodules operate in a training-free manner, requiring no architectural modification or additional fine-tuning to the base navigation model. At each timestep
t
t
, the outputs of both submodules are concatenated with the visual observations and task instruction to form the final augmented prompt
P
t
P_{t}
:
P
t
=
[
P
task
,
P
visual
,
P
depth
,
P
IMU
]
P_{t}=[P_{\text{task}},\ P_{\text{visual}},\ P_{\text{depth}},\ P_{\text{IMU}}]
(1)
where
P
task
P_{\text{task}}
denotes the task instruction,
P
visual
P_{\text{visual}}
denotes the visual observation prompt, and
P
depth
P_{\text{depth}}
,
P
IMU
P_{\text{IMU}}
are the sensor-derived prompt segments generated by the two submodules respectively. When no hazard is detected, the corresponding segment is left empty, introducing no additional noise to the prompt.
Depth-Based Obstacle Avoidance Submodule.
At each navigation step, the UAV captures depth images from five onboard cameras, forming the depth observation set
𝒟
t
=
{
D
t
front
,
D
t
left
,
D
t
right
,
D
t
down
,
D
t
rear
}
\mathcal{D}_{t}=\{D_{t}^{\text{front}},\ D_{t}^{\text{left}},\ D_{t}^{\text{right}},\ D_{t}^{\text{down}},\ D_{t}^{\text{rear}}\}
. For each view
c
∈
𝒟
t
c\in\mathcal{D}_{t}
, a binary mask
M
c
​
(
u
,
v
)
M_{c}(u,v)
is constructed to identify pixels where the depth value falls below a safety threshold
τ
dist
\tau_{\text{dist}}
:
M
c
(
u
,
v
)
=
[
D
c
(
u
,
v
)
≤
τ
dist
]
M_{c}(u,v)=\mathbf{1}\!\left[D_{c}(u,v)\leq\tau_{\text{dist}}\right]
(2)
The obstacle occupancy ratio
R
c
R_{c}
for view
c
c
is then computed as:
R
c
=
1
H
×
W
​
∑
u
,
v
M
c
​
(
u
,
v
)
R_{c}=\frac{1}{H\times W}\sum_{u,v}M_{c}(u,v)
(3)
This process is applied independently to each of the five camera views. When
R
c
R_{c}
exceeds a predefined ratio threshold
τ
ratio
\tau_{\text{ratio}}
, the corresponding viewing direction is flagged as hazardous, and a warning message is appended to
P
depth
P_{\text{depth}}
:
“The
{
direction
}
view has obstacle risk, please avoid.”
If multiple directions are simultaneously flagged, their respective warnings are concatenated into a single prompt segment. If no direction exceeds the threshold,
P
depth
P_{\text{depth}}
remains empty. This rule-based conversion integrates depth information into the navigation model’s input without requiring any training or architectural modification.
IMU Height Guidance Submodule.
The framework uses the UAV’s relative height
h
t
h_{t}
above its takeoff position for height guidance. Since low-altitude flight commonly encounters dense obstacles such as vegetation and ground-level structures, we constrain the UAV to operate within a predefined safe altitude range
[
H
min
,
H
max
]
[H_{\min},H_{\max}]
, where
H
min
H_{\min}
and
H
max
H_{\max}
are fixed hyperparameters set prior to deployment. At each timestep, the submodule evaluates
h
t
h_{t}
against this range and generates a corresponding height guidance prompt
P
IMU
P_{\text{IMU}}
:
P
IMU
=
{
“Please ascend to a safe altitude.”
,
if
​
h
t
<
H
min
“Please descend to a safe altitude.”
,
if
​
h
t
>
H
max
∅
,
otherwise
P_{\text{IMU}}=\begin{cases}\text{``Please ascend to a safe altitude.''},&\text{if }h_{t}<H_{\min}\\
\text{``Please descend to a safe altitude.''},&\text{if }h_{t}>H_{\max}\\
\varnothing,&\text{otherwise}\end{cases}
(4)
During takeoff, when the UAV must rapidly gain altitude before initiating navigation, explicit height instructions are injected into the prompt, allowing the navigation model to adhere to altitude constraints without additional training. The Depth-Based Obstacle Avoidance and IMU Height Guidance submodules form a complementary sensing pipeline, providing spatially detailed obstacle awareness and global altitude safety to support robust and collision-aware navigation.
The former provides spatially detailed obstacle warnings derived from dense depth perception, while the latter enforces global altitude safety through lightweight scalar-level reasoning. Their combined outputs enrich the navigation prompt with multi-modal situational awareness, allowing the UAV to navigate more safely and robustly in complex real-world environments.
Fundamentally, explicit rule-based sensor injection offers an efficient paradigm for addressing spatial perception bottlenecks in VLMs, avoiding the need for complex implicit cross-modal alignment.
The detailed pseudocode of SAPI is presented in Algorithm
1
.
Algorithm 1
Sensor-Augmented Prompt Injection
⬇
1
def
SAPI_Injection
(
instruction
,
stage
,
delta_p
,
pos
,
2
depths
,
height_delta
,
selected_frames
,
config
):
3
#
height_delta
=
init_z
-
cur_z;
depths
contain
five
camera
views.
4
#
Encode
flight
state
and
assemble
the
navigation
prompt.
5
state_prompt
=
f
"Stage:
{stage};
Prev_disp:
{delta_p};
Pos:
{pos}"
6
7
prompt
=
f
"{state_prompt}\n"
8
prompt
+=
"History:
<his>,
<wp>;
Current:
<image>\n"
9
prompt
+=
f
"Instruction:
{instruction}"
10
11
#
Convert
sensor
cues
into
obstacle
and
altitude
guidance.
12
if
config
.
is_multimodal
:
13
warning
=
DepthIMUWarning
(
depths
,
height_delta
,
stage
)
14
if
warning
:
15
prompt
+=
f
"\nNote:
{warning}"
16
17
#
Attach
the
selected
multi-view
image
sequence
to
the
prompt.
18
return
tokenize_and_pack
(
prompt
,
selected_frames
)
3.2
Temporal-Diversity frame selection
To increase the visual diversity of the agent’s temporal context, we propose TDFS.
The model input
V
input
V_{\text{input}}
consists of the current visual observation
V
t
V_{t}
and history frame set
ℋ
\mathcal{H}
:
V
input
=
ℋ
∪
{
V
t
}
V_{\text{input}}=\mathcal{H}\cup\{V_{t}\}
(5)
Conventional approaches populate
ℋ
\mathcal{H}
with the most recent
K
K
frames, which frequently yields redundant observations when consecutive views are visually similar. TDFS instead selects historical frames based on visual diversity. Specifically, the front-view image at step
t
t
is encoded into a patch-level feature representation
F
t
∈
ℝ
N
×
d
F_{t}\in\mathbb{R}^{N\times d}
, where
N
N
denotes the number of patches. The patch-wise cosine similarity between consecutive frames is computed as:
S
i
​
(
t
)
=
F
t
(
i
)
⋅
F
t
−
1
(
i
)
‖
F
t
(
i
)
‖
⋅
‖
F
t
−
1
(
i
)
‖
,
i
∈
{
1
,
…
,
N
}
S_{i}(t)=\frac{F_{t}^{(i)}\cdot F_{t-1}^{(i)}}{\left\|F_{t}^{(i)}\right\|\cdot\left\|F_{t-1}^{(i)}\right\|},\quad i\in\{1,\dots,N\}
(6)
The minimum patch-wise similarity
M
t
M_{t}
is then taken as the diversity indicator:
M
t
=
min
i
⁡
S
i
​
(
t
)
M_{t}=\min_{i}\,S_{i}(t)
(7)
A low value of
M
t
M_{t}
indicates that at least one image region has changed substantially between steps, signaling that frame
V
t
−
1
V_{t-1}
carries information sufficiently distinct from
V
t
V_{t}
. Frame
V
t
−
1
V_{t-1}
is therefore admitted into the history bank only when
M
t
<
τ
M_{t}<\tau
, ensuring
ℋ
\mathcal{H}
remains free of redundant observations. The complete input construction is formalized as:
V
input
=
{
ℋ
old
∪
{
V
t
−
1
}
∪
{
V
t
}
,
if
​
M
t
<
τ
ℋ
old
∪
{
V
t
}
,
otherwise
V_{\text{input}}=\begin{cases}\mathcal{H}_{\text{old}}\cup\{V_{t-1}\}\cup\{V_{t}\},&\text{if }M_{t}<\tau\\[4.0pt]
\mathcal{H}_{\text{old}}\cup\{V_{t}\},&\text{otherwise}\end{cases}
(8)
By prioritizing visually diverse frames, TDFS ensures the model’s context window encodes richer spatiotemporal dynamics, leading to more context-aware instruction grounding and improved long-horizon navigation.
3.3
Memory-Augmented success verification
During navigation, a UAV naturally accumulates successful trajectory experiences that encode reliable visual patterns around target objects. Leveraging these experiences as episodic memory provides a principled mechanism for verifying termination decisions, directly addressing the false-positive stop problem. To this end, we propose MASV, as illustrated in part C of Fig.
1
.
Upon receiving a success signal, MASV extracts the corresponding view and organizes it into a structured memory bank
ℳ
=
{
(
M
j
,
C
j
)
}
j
=
1
|
ℳ
|
\mathcal{M}=\{(M_{j},\ C_{j})\}_{j=1}^{|\mathcal{M}|}
indexed by object category, where
M
j
M_{j}
denotes the stored view and
C
j
C_{j}
the associated Grounding DINO detection confidence. When the bank reaches its maximum capacity
K
max
K_{\max}
, the entry with the lowest confidence is evicted to maintain memory quality. At inference time, when Grounding DINO issues a success signal, the MASV score is computed as the maximum cosine similarity between the current view
V
t
V_{t}
and each category-matched memory frame
M
j
M_{j}
(
ϕ
⁡
(
⋅
)
\phi(\cdot)
denotes the visual feature encoder):
S
MASV
=
max
j
∈
{
1
,
…
,
|
ℳ
|
}
⁡
ϕ
⁡
(
V
t
)
⋅
ϕ
⁡
(
M
j
)
‖
ϕ
⁡
(
V
t
)
‖
​
‖
ϕ
⁡
(
M
j
)
‖
S_{\text{MASV}}=\max_{j\in\{1,\ldots,|\mathcal{M}|\}}\frac{\phi(V_{t})\cdot\phi(M_{j})}{\left\|\phi(V_{t})\right\|\left\|\phi(M_{j})\right\|}
(9)
A trajectory is declared successful only when both the Grounding DINO signal fires
and
S
MASV
>
τ
mem
S_{\text{MASV}}>\tau_{\text{mem}}
, constituting a dual-verification termination condition. When the memory bank is empty, MASV defaults to the standard policy; empirically, the bank is populated within the first 1–2 successful trajectories, minimizing cold-start impact. By grounding termination decisions in accumulated episodic memory rather than instantaneous observation matching, MASV substantially reduces false-positive stops and improves long-horizon task completion.
Ultimately, this validates that open-world navigation requires more than instantaneous matching. A dual-verification mechanism via episodic memory is pivotal for suppressing prevalent single-step decision hallucinations and false-positive terminations.
3.4
Benchmark enhancement
Figure 2:
Qualitative comparison of evaluation protocols.
(a) A small downward-view depth change triggers the original evaluator’s “collision” flag. (b) The revised protocol permits continued flight toward the target. The images show RGB observations; the criterion operates on depth changes. Trajectory: 72ed8c87-fc62-4057-9f1d-0ce91813bd3d.
The revised collision detection logic operates on three complementary conditions, any of which constitutes a collision event: (1) a direct collision signal from the simulation environment; (2) the obstacle occupancy ratio
R
c
R_{c}
of any single view exceeding 10% at depth below 1 unit; and (3) the simultaneous satisfaction of all five depth views falling below
τ
c
​
o
​
l
​
l
\tau_{coll}
, targeting the systematic false-positive case identified in the original benchmark where downward depth alone triggered spurious collisions during normal horizontal flight. Condition (3) replaces the original single-view logic and is formalized as:
Collision
=
[
S
sim
∨
max
c
∈
𝒞
R
c
>
0.10
∨
max
c
∈
𝒞
Δ
D
c
<
τ
coll
]
\text{Collision}=\mathbf{1}\!\left[S_{\text{sim}}\;\vee\;\max_{c\in\mathcal{C}}R_{c}>0.10\;\vee\;\max_{c\in\mathcal{C}}\Delta D_{c}<\tau_{\text{coll}}\right]
(10)
Notably, the benchmark revision was designed based solely on physical simulation logic and was finalized before any model evaluation was conducted, ensuring that the correction protocol is model-agnostic. In the appendix, we provide a quantitative comparison of collision event frequencies under the original and revised protocols, together with concrete case studies illustrating the false-positive scenarios corrected by this revision.
Figure
2
illustrates the difference in termination behavior: the original evaluator raises its “collision” flag during ongoing flight, whereas the revised protocol allows the UAV to continue toward the target. Additional qualitative examples are provided in Appendix
F
.
