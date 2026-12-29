# SkyVLN: Vision-and-Language Navigation and NMPC Control for UAVs in Urban Environments

paper_id: semanticscholar:5a89c1080c95533e9c2dcad6377616f74be07ea2
tier: T2
source_used: html_arxiv
warning: none

## Intro

Unmanned Aerial Vehicles have been a focus of attention recently due to their remarkable autonomy, mobility, and adaptability, enhancing a wide array of applications, including surveillance
[
1
]
, monitoring, search and rescue, healthcare, and wireless network provisioning
[
2
]
. Concurrently, UAVs are enhancing logistics by optimizing route planning and inventory management. This not only streamlines warehouse operations but also significantly boosts delivery efficiency
[
3
]
.
Among the recent technological advancements, Large Language Models have emerged as a focal point of interest due to their ability to learn from application behaviors and refine existing systems
[
4
]
. Their adaptive learning features allow for ongoing refinement of operational strategies based on real-time data inputs, thereby significantly improving decision-making processes
[
5
]
. LLMs are capable of processing complex multi-modal inputs, including visual information and natural language instructions
[
6
,
7
]
. They achieve task planning and common-sense reasoning through pre-trained universal representations of vision and language.
Inspired by the potential of integrating LLM with navigation
[
8
]
, it is compelling that we can explore how LLMs can be integrated into UAVs’ visual language navigation tasks to enhance not only the navigation performance but also the explainability and robustness.
Specifically, humans typically synthesize natural language descriptions with visual landmarks to clarify their spatial context before navigating. Similarly, a UAV performing VLN tasks mimics this cognitive paradigm, as illustrated in Figure.
1
. For example, the UAV agent may receive a description like, “There is a KFC and McDonald’s on different sides,” which it uses to identify a landing spot. However, this description lacks explicit navigation commands and merely lists surrounding landmarks without providing spatial context. The UAV agent must then compare its visual observations with the linguistic cues from the LLM through spatial-semantic consistency validation. A mismatch in the spatial relationship of the landmarks (e.g., the positions of KFC and McDonald’s) indicates that the UAV is in the wrong place, while a match confirms it is in the correct location.
Although combining linguistic cues with visual place recognition offers an intuitive approach to navigate, several fundamental challenges remain unexplored: (a) how LLMs or VLMs can enhance cross-modal grounding, and (b) the quantitative efficacy of introducing the visual location with the language-derived spatial descriptions.
Fig. 1
:
Vision and language navigation for UAVs with place recognition. LLM gives UAV verbal descriptions of designed landing spot (a). The UAV compares its visual observations with LLM’s descriptions (b)-(d) and reasons about their accuracy, confirming (d) as the correct place.
When doing a visual comparison, humans tend to gather contextual information across the observations iteratively
[
9
]
. However, existing LLMs combined with VPR often fail to capture this iterative process, relying instead on a more static, one-step comparison. This limitation suggests that current methods may not fully leverage the dynamic, context-rich reasoning that humans employ. To address this, we propose a comparing-then-reasoning paradigm for human-like visual-language alignment. Multimodal LLMs describe the delta of each image pair and then use all the textual descriptions for the final reasoning stage to determine the best candidate. This approach aims to more closely mimic human visual comparison strategies, potentially improving the accuracy and robustness of visual location.
However, without task-specific fine-tuning, it is challenging for multimodal LLMs to distinguish landmark-relevant details and landmark-irrelevant details, for instance, the building patterns vs. shadows cast by clouds, while humans can easily extract landmark-critical features for landmark-relevant details.
Multimodal LLMs tend to generate non-factual descriptions due to their tendency to hallucinate details that are not present in the input data. When dealing with complex contexts, such as a description with multiple candidate locations, LLMs often struggle to keep focus on the most relevant landmark information, leading to potential oversight of landmark-relevant details. Injecting human knowledge into multimodal LLMs via specific prompts is proven to be effective and performs well in outdoor navigation tasks
[
10
]
, yet its environments are static.
Fig. 2
:
The overall architecture of the VLN agent, which can take both the instruction and visual perceptions into consideration. This solution does not need supervised training. WPO is proposed to further refine the localization precision.
Navigation in the sky is significantly different from that on the ground in several aspects:
•
Expanded action space, from 2D to 3D. Aerial navigation needs to be conducted in three-dimensional space, where drones have to deal with more complex altitude and spatial relationships. Compared to conventional ground VLN
[
11
,
12
]
, UAVs need to additionally take actions such as “rise up” and “pan down”. Moreover, multirotors can move left/right without turning its head, and pitch, roll, yaw.
•
Complex visual localization. In urban environments, dense high-rise buildings and severe electromagnetic interference can obstruct traditional GNSS signals or cause multipath effects, significantly degrading navigation accuracy. Therefore, visual localization methods are essential not only to supplement depth and pose information but also to provide accurate height data.
•
Dynamic obstacle avoidance. Aerial navigation involves longer flight paths, and long-distance flights require avoiding dynamic obstacles. Weather and lighting conditions also make aerial navigation more challenging.
To release humans from manually operating aerial vehicles and to fill the research gap in the field of navigation in the sky, we propose a city-level UAV-based vision-and-language navigation task, named SkyVLN.
The contributions of this paper are summarized as follows:
•
SkyVLN is a novel vision-and-language navigation framework that combines vision-language models with prompt optimization and nonlinear MPC to enhance UAV operations in complex urban environments. This integration allows UAVs to interpret natural language instructions and visual perceptions for both improved navigation performance and decision explainability. Through extensive evaluations, the SkyVLN framework demonstrates significant improvements in navigation success rates and efficiency, particularly in new environments.
•
In the design of nonlinear MPC strategy, a variety of constraints are considered, including velocity, attitude limitations, angular velocity of the attitude, and collision avoidance requirements. By predicting future system behavior and optimizing control inputs, NMPC is able to achieve the desired trajectory tracking while satisfying the physical constraints.
•
The spatial verbalizer provides detailed descriptions of landmarks and their spatial relationships, while the history path memory helps the UAV maintain context over time and backtrack when necessary. This combination significantly enhances the UAVs’ ability to handle ambiguous instructions and complex spatial reasoning tasks, leading to better navigation performance in unseen environments.
The rest of the paper is organized as follows. Section
II
reviews existing literature on UAV navigation, vision-and-language tasks, and the integration of language models in robotic systems. Section
III
presents our proposed framework, SkyVLN, detailing the design of the embodied navigation agent, the fine-grained spatial verbalizer, and the history path memory mechanism. We also explain the macro-action description approach used for interpreting navigation instructions. Section
IV
focuses on the development of our high-fidelity 3D simulator, emphasizing its capabilities for realistic imagery and dynamic urban environment configurations. Section
V
presents the experimental setup, evaluation metrics, and results of our navigation experiments. We analyze the performance of the SkyVLN framework in various scenarios and compare it with baseline methods. Finally, section
VI
concludes with a summary of our contributions.

## Method

Our system architecture has been presented in Figure.
2
. Our system comprises a multimodal perception module and an action decision module based on nonlinear model predictive control. The agent first perceives the environment through visual and lingual information. Then, the Wayfinding Prompt Optimization (WPO) extracts richer spatial information from the perception results. Besides, WPO leverages the memory layer storing historical trajectories to provide more navigation clues for ambiguous navigation tasks. Finally, the LLM motion generator outputs its current thoughts and actions by using the navigation prompts from the aforementioned two modules along with the system and action prompt as inputs.
Formally, at the beginning of each episode, the agent is placed in an initial pose
P
=
[
x
,
y
,
z
,
u
,
v
,
w
,
ϕ
,
θ
,
ψ
,
p
,
q
,
r
]
T
P=[x,y,z,u,v,w,\phi,\theta,\psi,p,q,r]^{T}
, where
[
x
,
y
,
z
]
T
[x,y,z]^{T}
denotes the agent’s position and
[
ϕ
,
θ
,
ψ
]
T
[\phi,\theta,\psi]^{T}
represent the roll, pitch, yaw portion of the agent’s orientation,
[
u
,
v
,
w
]
T
[u,v,w]^{T}
and
[
p
,
q
,
r
]
T
[p,q,r]^{T}
are their corresponding derivatives, respectively. Then given a natural language instruction
X
=
<
w
1
,
w
2
,
…
,
w
L
>
X=<{{w}_{1}},{{w}_{2}},...,{{w}_{L}}>
, where
L
L
is the length of instruction and
w
i
{w}_{i}
is a single word token, the agent is required to predict a series of actions. The agent can take both the instruction and visual perceptions into consideration. Although our adopted simulator can provide panoramic observations, here we follow the most robotic navigation tasks
[
23
]
setting to limit our baseline agent to the access of its front view perceptions (RGB, depth and semantic images)
V
t
=
{
v
t
R
,
v
t
D
,
v
t
S
}
{{V}_{t}}=\left\{v_{t}^{R},v_{t}^{D},v_{t}^{S}\right\}
. The agent needs to rotate to obtain other views. Navigation ends when the agent predicts a
STOP
action or reaches a pre-defined maximum action number.
III-A
Multimodal Perception
The drone is equipped with a wide-angle camera at the front of its body, which can rotate up and down 90 degrees along the pitch axis but cannot rotate left or right. To thoroughly perceive its surroundings, the drone needs to capture a panoramic image by rotating itself.
An off-the-shelf vision-language model (VLM) namely GroundingDINO
[
24
]
is then employed to detect landmarks in each image coarsely. If the same landmark appears in multiple views, the perspective in which the landmark has the highest score is designated as the landmark’s observation viewpoint.
In the realm of navigational guidance, the instruction
T
T
contains several key phrases that indicate the need for directional changes. The initial phase of our process involves identifying these pivotal phrases. To achieve this, we employ a pre-trained LLM, renowned for its exceptional ability to understand context and excel in zero-shot learning scenarios, as our tool for text analysis. This sophisticated model will meticulously identify and extract the landmark phrases from the instruction, compiling them into a set
L
L
, which consists of elements
l
1
l_{1}
through
l
n
l_{n}
. The sub-goal extraction process is represented as:
L
=
LLM
(
T
,
prompt
)
L=\operatorname{LLM}\text{ }(T,\text{ prompt})
(1)
The sub-goal extracting module decomposes language instructions into several sub-goals, facilitating step-by-step reasoning and identifying landmarks. Benefiting from this, the agent can change its behavior adaptively during path planning, systematically explore multiple candidate nodes or sub-goals step by step, and backtrack to a specific node for re-exploration when necessary, as shown in Figure.
3
.
Fig. 3
:
A comparison of the thinking process of the GPT agent without and with memory graph. Given an ambiguous description with ambiguous instructions, the agent may explore aimlessly, especially when navigation errors have already occurred.
III-B
Wayfinding Prompt Optimization
Wayfinding Prompt Optimization is designed to fill the gap between the perception results and the reasoning input.
III-B
1
High-resolution Spatial Descriptor
While a UAV identifies landmarks, it translates their spatial data into textual form to facilitate subsequent action analysis. However, a rudimentary description of space that solely relies on the UAVs’ perspective is insufficient for an LLM to accurately determine the landmarks’ relative positions. For instance, a road detected in the UAVs’ forward view could be centrally located or off to the side, but only knowing it’s in the center prompts the UAV to follow the road.
To address this limitation, we introduce a high-resolution spatial descriptor (HSD). The HSD divides each perspective of the UAV into nine specific sectors, each offering a granular spatial label, such as ’#0’ for the sector in the upper-left quadrant, as shown in Figure.
4
.
The Figure.
4
illustrates the feature fusion process between the visual feature
O
O
extracted from the observation image and the word feature
B
B
extracted from the landmark text. For a specific inquiry denoted as
L
n
{{L}_{n}}
, the system identifies the top-K potential matches. Subsequently, the LLM crafts a descriptive text for each pairing of the inquiry and a potential match. Following this, a comprehensive assessment of these descriptive texts is conducted to ascertain the degree of similarity between the original query and each of the potential matches, thereby establishing a ranking order.
Consequently, the landmarks’ spatial data is articulated not only by the UAVs’ viewpoint but also by their exact coordinates within that sector.
Fig. 4
:
Schematic structure of fine-grained visual recognizer for landmark. The score matrix displays higher scores with larger blocks. The LLM evaluates and ranks query-view pairs based on the descriptive text.
III-B
2
TrackBack Memory Array
In some cases, navigation instructions may include continuous ambiguous descriptions without any landmark, such as “turn left, then move right, then go straight”, which has no objects for an LLM to refer to. The UAV fails to derive a navigable path from such ambiguous instructions, this case will directly lead to the repeated execution of a step
[
25
]
. As shown in Figure.
3
(left), given only the unclear commands, when an agent realizes that it has engaged in an erroneous exploration, it can only continue to explore surrounding environment aimlessly.
Consequently, we have crafted a module termed the TrackBack Memory Array (TBMA). The TBMA stores the agent’s historical trajectories and instructions in a graph, with nodes representing previously encountered landmarks and edges storing specific navigation instructions between landmarks. For any two nodes, a navigable path can be retrieved by the shortest path algorithm. Thus, the agent can derive a feasible path from the TBMA by current observed landmarks and the target landmark for ambiguous instructions. A formatted prompt is additionally designed for LLM to ask commander a clarification question depicted in Figure.
9
. The goal of LLM is to predict the next action that is converted to a control command for the UAV to execute. The action with the highest probability is selected as the next action for the agent.
As shown in Figure.
3
, incorporating history nodes enables the agent to understand spatial structures and engage in global exploration and path planning.
The TMA and HSD constitute complementary modules that operate synergistically to resolve environmental ambiguity and historically dependent instructions. When HSD detects ambiguous landmarks (e.g., ”white building”), it triggers TMA to query historical references. Upon receiving temporal context from TMA, HSD refocuses on pertinent regions to re-extract features and optimizes path planning.
III-C
Nonlinear MPC for Dynamic Obstacle Avoidance
In Figure.
2
(bottom), we denote the UAV control actions by
u
=
[
T
,
ϕ
r
​
e
​
f
,
θ
r
​
e
​
f
]
T
u={{\left[T,{{\phi}_{ref}},{{\theta}_{ref}}\right]}^{T}}
, and the corresponding UAV state vector as
x
=
[
p
,
v
,
ϕ
,
θ
]
T
x={{\left[p,v,\phi,\theta\right]}^{T}}
.
In our proposed control architecture. The Airsim provides state data for the UAV
x
x
and the obstacle
x
obstacles
x_{\text{obstacles}}
. The obstacle data is used to classify the trajectory and generate a predicted trajectory based on the measured initial condition. The UAV state data and the obstacle trajectory is fed to the NMPC module as the solver parameter which also include
u
r
​
e
​
f
,
r
o
​
b
​
s
,
x
r
​
e
​
f
,
r
s
​
a
​
f
​
e
​
t
​
y
{{u}_{ref}},{{r}_{obs}},{{x}_{ref}},{{r}_{safety}}
. The NMPC generates control inputs
ϕ
r
​
e
​
f
,
θ
r
​
e
​
f
{{\phi}_{ref}},{{\theta}_{ref}}
and
T
T
, which after the relevant mapping are fed to the low-level attitude controller.
The rotor aerodynamic model established in Airsim is relatively rough and its accuracy falls far short of the requirements for scientific research
[
26
]
. If agile control of high-speed flight of drones is required, there may be significant issues when transplanting from simulation to real aircraft
[
25
]
. Thus, we define the 6-DoF for the UAV by the set of Eq. (
2
), while the full derivation of the adopted model can be found in
[
27
]
.
{
p
˙
​
(
t
)
=
v
​
(
t
)
,
v
˙
​
(
t
)
=
R
⁡
(
ϕ
,
θ
)
​
[
0
0
T
]
+
[
0
0
−
g
]
−
A
​
v
​
(
t
)
,
A
=
[
A
x
0
0
0
A
y
0
0
0
A
z
]
,
ϕ
˙
​
(
t
)
=
1
τ
ϕ
​
(
K
ϕ
​
ϕ
ref
​
(
t
)
−
ϕ
⁡
(
t
)
)
,
θ
˙
​
(
t
)
=
1
τ
θ
​
(
K
θ
​
θ
ref
​
(
t
)
−
θ
⁡
(
t
)
)
,
\left\{\begin{array}[]{l}\dot{p}(t)=v(t),\\
\dot{v}(t)=R(\phi,\theta)\left[\begin{array}[]{c}0\\
0\\
T\end{array}\right]+\left[\begin{array}[]{c}0\\
0\\
-g\end{array}\right]-Av(t),\\
A=\left[\begin{array}[]{ccc}A_{x}&0&0\\
0&A_{y}&0\\
0&0&A_{z}\end{array}\right],\\
\dot{\phi}(t)=\frac{1}{\tau_{\phi}}\left(K_{\phi}\phi_{\mathrm{ref}}(t)-\phi(t)\right),\\
\dot{\theta}(t)=\frac{1}{\tau_{\theta}}\left(K_{\theta}\theta_{\mathrm{ref}}(t)-\theta(t)\right),\end{array}\right.
(2)
where the position of the UAV is denoted by
p
⁡
(
t
)
=
[
x
,
y
,
z
]
T
p(t)={{\left[x,y,z\right]}^{T}}
and its linear velocity in the global frame of reference by
v
⁡
(
t
)
=
[
u
,
v
,
w
]
T
v(t)={{\left[u,v,w\right]}^{T}}
. The roll and pitch angles,
θ
\theta
and
ϕ
\phi
, both within the range
−
π
,
π
-\pi,\pi
, are defined along the
x
W
x^{W}
and
y
W
y^{W}
axes,respectively. The rotation matrix
R
⁡
(
θ
⁡
(
t
)
,
ϕ
⁡
(
t
)
)
∈
S
​
O
​
(
3
)
R\left(\theta\left(t\right),\phi\left(t\right)\right)\in SO\left(3\right)
describes the UAVs attitude in Euler form. The reference inputs to the system are
θ
r
​
e
​
f
,
ϕ
r
​
e
​
f
∈
R
{{\theta}_{ref}},{{\phi}_{ref}}\in R
, and
T
≥
0
T\geq 0
, representing the desired roll, pitch, and total thrust, respectively. The model assumes that the acceleration is influenced solely by the magnitude and angle of the thrust vector generated by the motors, along with linear damping terms
A
x
,
A
y
,
A
z
∈
R
{{A}_{x}},{{A}_{y}},{{A}_{z}}\in R
and the gravitational acceleration
g
g
. The attitude dynamics are modeled as first-order systems with gains
K
θ
,
K
ϕ
∈
R
{{K}_{\theta}},{{K}_{\phi}}\in R
and time constants
τ
θ
,
τ
ϕ
∈
R
{{\tau}_{\theta}},{{\tau}_{\phi}}\in R
, capturing the closed-loop behavior of a low-level controller. This implies that the UAV is equipped with a lower-level attitude controller that translates thrust, roll, and pitch commands into motor commands.
The overall NMPC algorithm flow is shown in Algorithm
1
, which could be divided into four parts:
Algorithm 1
Nonlinear MPC for Collision Avoidance and Control of UAVs with Dynamic Obstacles
Input:
Initial state of UAV,
x
UAV
​
(
0
)
x_{\text{UAV}}(0)
, initial states of dynamic obstacles,
x
obstacles
​
(
0
)
x_{\text{obstacles}}(0)
, prediction horizon,
T
p
T_{p}
, control horizon,
T
c
T_{c}
, and safety constraints,
C
C
.
Output:
Optimal control inputs,
u
∗
u^{*}
, for UAV to avoid collisions with dynamic obstacles.
1
t
=
0
t=0
2
x
UAV
​
(
t
)
=
x
UAV
​
(
0
)
x_{\text{UAV}}(t)=x_{\text{UAV}}(0)
3
x
obstacles
​
(
t
)
=
x
obstacles
​
(
0
)
x_{\text{obstacles}}(t)=x_{\text{obstacles}}(0)
4
while
UAV is operational
do
5
Measure
x
UAV
​
(
t
)
x_{\text{UAV}}(t)
and
x
obstacles
​
(
t
)
x_{\text{obstacles}}(t)
6
Predict
x
^
UAV
​
(
t
+
1
)
\hat{x}_{\text{UAV}}(t+1)
and
x
^
obstacles
​
(
t
+
1
)
\hat{x}_{\text{obstacles}}(t+1)
over
T
p
T_{p}
7
for
each obstacle
i
i
in
x
obstacles
​
(
t
)
x_{\text{obstacles}}(t)
do
8
Predict
x
^
i
​
(
t
+
1
)
\hat{x}_{i}(t+1)
over
T
p
T_{p}
9
Formulate the optimization problem:
min
u
\displaystyle\min_{u}\quad
J
⁡
(
x
UAV
,
u
,
T
c
)
\displaystyle J(x_{\text{UAV}},u,T_{c})
s.t.
x
UAV
​
(
k
+
1
)
=
f
⁡
(
x
UAV
​
(
k
)
,
u
⁡
(
k
)
)
,
\displaystyle x_{\text{UAV}}(k+1)=f(x_{\text{UAV}}(k),u(k)),
k
=
0
,
…
,
T
c
−
1
\displaystyle\quad k=0,\ldots,T_{c}-1
collision avoidance constraints
,
\displaystyle\quad\text{collision avoidance constraints},
actuator limits
.
\displaystyle\quad\text{actuator limits}.
Solve for
u
∗
u^{*}
10
Apply
u
∗
​
(
0
)
u^{*}(0)
to UAV
11
Update
t
=
t
+
Δ
​
t
t=t+\Delta t
12
if
UAV has reached destination or emergency stop
then
13
break
III-C
1
Cost Function
By assigning a cost to the alignment of current and predicted states and inputs, a nonlinear optimizer is charged with determining the optimal sequence of control actions, which corresponds to the minimum value of the
cost function
:
J
⁡
(
𝒙
k
,
𝒖
k
,
u
k
−
1
|
k
)
=
∑
j
=
0
N
‖
x
ref
−
x
k
+
j
|
k
‖
Q
x
2
⏟
State cost
\displaystyle J\left(\boldsymbol{x}_{k},\boldsymbol{u}_{k},u_{k-1\mid k}\right)=\sum_{j=0}^{N}\underbrace{\left\|x_{\text{ref }}-x_{k+j\mid k}\right\|_{Q_{x}}^{2}}_{\text{State cost }}
(3)
+
‖
u
ref
−
u
k
+
j
|
k
‖
Q
u
2
⏟
Input cost
+
‖
u
k
+
j
|
k
−
u
k
+
j
−
1
|
k
‖
Q
Δ
​
u
2
⏟
Input smoothness cost
,
\displaystyle+\underbrace{\left\|u_{\mathrm{ref}}-u_{k+j\mid k}\right\|_{Q_{u}}^{2}}_{\text{Input cost }}+\underbrace{\left\|u_{k+j\mid k}-u_{k+j-1\mid k}\right\|_{Q_{\Delta u}}^{2}}_{\text{Input smoothness cost }},
Where
J
J
is the cost function.
x
k
x_{k}
is the state vector at time step
k
k
.
u
k
u_{k}
is the control action vector at time step
k
k
.
u
k
−
1
|
k
u_{k-1|k}
is the control action vector at the previous time step.
x
ref
x_{\text{ref}}
is the reference state vector.
u
ref
u_{\text{ref}}
is the reference control input vector.
x
k
+
j
|
k
x_{k+j|k}
is the predicted state at time step
k
+
j
k+j
, produced at the time step
k
k
.
u
k
+
j
|
k
u_{k+j|k}
is the control action applied at time step
k
+
j
k+j
, predicted at time step
k
k
.
Q
x
Q_{x}
,
Q
u
Q_{u}
, and
Q
Δ
​
u
Q_{\Delta u}
are positive definite weight matrices for the states, inputs, and input rates, respectively.
N
N
is the prediction horizon.
III-C
2
Obstacle Definition
We utilize a spherical obstacle model to represent dynamic obstacles that may interact with the UAV. The obstacle is defined with an arbitrary trajectory, where the position of the sphere at each time step in the prediction horizon is set as an input to the solver. The obstacle constraint is formulated using the function
[
h
]
+
=
max
⁡
{
0
,
h
}
[h]^{+}=\max\{0,h\}
, which allows expressing a constrained area by choosing
h
h
as an expression that is positive inside the constrained area and negative outside of it.
For a spherical obstacle with radius
r
obs
r_{\text{obs}}
and an additional safety radius
r
s
r_{s}
, the obstacle positions
p
obs
p_{\text{obs}}
are the world-frame coordinates of the center of the sphere. The constraint ensuring the UAV in position
p
p
does not enter the obstacle’s space is given by:
h
sphere
(
p
,
ξ
obs
)
=
[
(
r
obs
+
r
s
)
2
−
(
x
−
x
obs
)
2
−
(
y
−
y
obs
)
2
−
(
z
−
z
obs
)
2
]
+
=
0
,
\begin{array}[]{r}h_{\text{sphere }}\left(p,\xi_{\mathrm{obs}}\right)=\left[\left(r_{\mathrm{obs}}+r_{s}\right)^{2}-\left(x-x_{\mathrm{obs}}\right)^{2}-\right.\\
\left(y-y_{\mathrm{obs}}\right)^{2}-\left(z-z_{\mathrm{obs}}\right)^{2}]_{+}=0,\end{array}
(4)
where
ξ
obs
=
[
r
obs
,
r
s
,
p
obs
]
\xi_{\text{obs}}=[r_{\text{obs}},r_{s},p_{\text{obs}}]
,
p
obs
=
[
x
obs
,
y
obs
,
z
obs
]
p_{\text{obs}}=[x_{\text{obs}},y_{\text{obs}},z_{\text{obs}}]
. This constraint is extended to a dynamic obstacle by forming a separate constraint for each predicted time step, thus fully describing and parametrizing the obstacle’s trajectory by
ξ
obs
\xi_{\text{obs}}
.
III-C
3
Input Constraints
To ensure smooth and stable control actions, particularly when avoiding dynamic obstacles, we impose constraints on the rate of change of the control inputs.
{
|
ϕ
r
​
e
​
f
,
k
+
j
−
1
|
k
−
ϕ
r
​
e
​
f
,
k
+
j
|
k
|
≤
Δ
​
ϕ
max
,
|
θ
r
​
e
​
f
,
k
+
j
−
1
|
k
−
θ
r
​
e
​
f
,
k
+
j
|
k
|
≤
Δ
​
θ
max
,
\left\{\begin{array}[]{l}\left|\phi_{ref,k+j-1\mid k}-\phi_{ref,k+j\mid k}\right|\leq\Delta\phi_{\max},\\
\left|\theta_{ref,k+j-1\mid k}-\theta_{ref,k+j\mid k}\right|\leq\Delta\theta_{\max},\end{array}\right.
(5)
where
Δ
​
ϕ
max
\Delta\phi_{\max}
and
Δ
​
θ
max
\Delta\theta_{\max}
denote the maximum change in input per time step.
III-C
4
Real-time Optimization
The NMPC problem is solved using the Proximal Averaged Newton for Optimal Control (PANOC) algorithm and its associated software OpEn (Optimization Engine)
[
28
]
. PANOC is a Newton-type method specifically designed for optimal control problems, known for its low memory and computational load, satisfying low latency for UAVs.
The optimization problem is formulated as:
Minimize
z
∈
Z
​
f
​
(
z
,
ρ
)
,
subject to:
F
(
z
,
ρ
)
=
0
,
\begin{array}[]{r}\text{Minimize}\quad z\in Z\,f(z,\rho),\\
\text{subject to:}\quad F(z,\rho)=0,\end{array}
(6)
where
f
f
is a Lipschitz-differentiable function,
F
F
is a vector-valued mapping,
z
z
is the decision variable, and
ρ
\rho
includes initial conditions, references, and the obstacle trajectory. The equality constraints are handled using a quadratic penalty method, which gradually moves the cost-minima until none of the constraints are violated or until a specified tolerance is met.
