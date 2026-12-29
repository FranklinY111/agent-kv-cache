# Event-Centric World Modeling with Memory-Augmented Retrieval for Embodied Decision-Making

paper_id: arxiv:2604.07392
tier: H
source_used: html_arxiv
warning: none

## Intro

Autonomous systems, such as Unmanned Aerial Vehicles (UAVs) and Advanced Driver
Assistance Systems (ADAS), are increasingly deployed in complex and dynamic
environments where reliable and timely decision-making is critical and
[
1
]
. In such settings, agents are expected not only to
react to sensory inputs, but also to reason about the evolving state of the
environment
[
2
]
. This has motivated the development of
predictive world models that enable agents to anticipate future states and plan
accordingly
[
3
,
4
]
.
Recent advances in deep learning have enabled end-to-end mappings from sensory
inputs to control actions, while recent world models introduce generative
predictive capabilities. Vision-Language-Action (VLA) architectures
[
5
,
6
]
improve generalization across robotic tasks,
and newer variations incorporate implicit predictive mechanisms to reason about
physical dynamics
[
7
]
, while diffusion-based methods
[
8
,
9
]
excel at capturing multi-modal
distributions in imitation learning. However, these methods often impose
significant computational overhead, especially when combined with some complex
perception and downstream action layers, challenging the sub-10ms control loops
required for time-critical scenarios. Furthermore, end-to-end models often rely
on implicit representations embedded in neural parameters that are opaque and lack
interpretability and therefore are unable to provide explicit safety guarantees
required in safety-critical systems and might lead to unexplainable spurious
actions under distribution shift. As a result, it remains difficult to analyze
decision-making processes for debugging and optimization or verify whether
generated actions are consistent with underlying physical constraints
[
10
,
11
]
, which is particularly problematic
in safety-critical applications.
To bridge the gap between expressive reasoning and physical consistency,
subsequent works have explored Physics-Informed Neural Networks (PINNs)
[
10
]
, structured representations
[
12
]
,
model-based reasoning
[
3
]
, and memory-augmented learning
[
13
]
. While those works have emerged as a promising
alternative, both the representations and the underlying reasoning process
are still implicit, and the actions are still not possible to seamlessly debug
and optimize due to limited transparency and explicit verification. Moreover, the
physics in physics-guided and structure neural methods mainly influences learning
or latent representation, ignoring the core goal: consistency in embodied actions.
Consider a robotic manipulator retrieving a previously unseen object, a
physics-informed controller may satisfy the physics-guided governing equations
encoded during training, yet still generate a grasp trajectory that violates
collision constraints or object stability, while offering no explicit mechanism
to predict or verify these failures prior to execution nor identify which internal
representation or reasoning step led to the unsafe action.
Abover all, this raises a fundamental question: Must embodied world models
compress knowledge into neural parameters? We argue that such compression is not
the only viable paradigm; their limitations suggest that an alternative paradigm
deserves investigation. Intriguingly, the success of Retrieval-Augmented
Generation (RAG) in natural language processing has demonstrated that
externalizing knowledge into a queryable memory bank improves both factual
accuracy and model transparency
[
14
]
. Additionally,
case-based reasoning (CBR)
[
15
]
provides another perspective in
which decisions are derived from previously observed experiences, offering an
inherently interpretable mechanism for action selection. This observation
motivates an alternative perspective: explicit retrieval and reasoning may provide
an equally viable foundation for embodied decision-making without compressing all
knowledge into neural parameters. However, integrating such approaches into modern
embodied systems remains challenging, especially in dynamic environments with
multiple interaction entities, since such systems must ensure that retrieved
experiences are kinematically feasible and asymptotically stable under closed-loop
control. We are optimistic that it is possible to overcome these fundamental and
practical problems.
In this work, we introduce an Event-Retrieve-Action (ERA) framework for embodied
decision-making. Motivated by previous observations above, ERA adopts an
alternative philosophy in which prior experiences remain explicitly represented
rather than compressed into neural parameters. The key idea is to represent the
environment as a structured set of semantic events, capturing both object-level
properties and their dynamics together with the agent state. These event
representations are encoded into a latent space and used to query a knowledge
bank of prior experiences
[
16
,
14
]
. Unlike
end-to-end policies that compress demonstrations into fixed network parameters,
our proposed mechanism explicitly preserves prior experiences as reusable decision
primitives, and the decision-making is performed by retrieving and combining
relevant solutions, enabling the agent to leverage previously observed strategies
in a transparent and structured manner, positioning the framework as a system
where the Event-to-Action link is explicitly traceable through the retrieval
process. The proposed framework integrates three key conceptual ideas: (i)
event-centric semantic abstraction for representing dynamic environments, (ii)
memory-augmented retrieval for leveraging prior experiences, and (iii)
interpretable decision-making through explicit aggregation of retrieved solutions.
This methodology provides a unified perspective on representation, reasoning, and
control in embodied systems.
Existing retrieval-based embodied decision-making frameworks remain limited in
safety-critical navigation because they typically retrieve actions based solely on
state similarity without considering physical feasibility, multimodal ambiguity,
or closed-loop stability. As a result, retrieved actions may become dynamically
infeasible, average toward unsafe intermediate maneuvers, or degrade under
repeated deployment. To the best of our knowledge, ERA is among the first
retrieval-based navigation frameworks to jointly integrate event-centric
abstraction, multimodal action disambiguation, and stability-aware retrieval
filtering in a unified pipeline. Our experiment results suggest that the ERA
framework enables fast and interpretable retrieval-based decision-making,
achieving higher trajectory efficiency than optimization-based control and
stronger reliability than reinforcement learning baselines while maintaining
real-time performances on edge hardware. The remainder of this paper is organized
as follows: Section II details the mathematical formulation of the ERA framework;
Section III presents the experimental results, deployment efficiency, and
comparative analysis; Section IV discusses the broader implications and
limitations of the ERA framework; and Section V concludes the work.

## Method

II-A
Overview
Raw Sensory Input
Event List
E
t
E_{t}
Latent Code
z
t
=
f
⁡
(
E
t
)
z_{t}=f(E_{t})
Knowledge Bank
M
M
w
1
​
a
1
w_{1}a_{1}
w
2
​
a
2
w_{2}a_{2}
w
k
​
a
k
w_{k}a_{k}
Action
a
t
=
∑
w
i
​
a
i
a_{t}=\sum w_{i}a_{i}
Feature Ext.
Encoding
Query
Status Codes
Fig. 1:
The workflow of the proposed framework
, the proposed framework
models the environment at time
t
t
as an event representation
E
t
E_{t}
, which is
mapped into a latent space via an encoding function
z
t
=
f
⁡
(
E
t
)
z_{t}=f(E_{t})
.
Decision-making is performed by querying the knowledge bank with
z
t
z_{t}
and
retrieving a small set of candidate maneuvers. These candidates are then scored,
filtered, and selected to produce the final action.
Figure
1
illustrates the overall workflow of the ERA framework.
The ERA framework consists of four integrated stages: (i) feature extraction,
(ii) event abstraction into a structured list
E
t
E_{t}
, (iii) latent encoding via
f
⁡
(
⋅
)
f(\cdot)
, and (iv) retrieval-based decision-making using a structured
knowledge bank
M
M
. The system further incorporates a feedback mechanism where
execution outcomes are recorded as status codes to refine future decisions
through online refinement. This retrieval-and-selection process enables
interpretable and structured decision-making based on prior experiences.
II-B
Data Representation
II-B
1
Event List
The event list consists of a set of event elements defined as:
e
t
i
=
[
c
i
,
Δ
​
p
i
,
Δ
​
v
i
,
v
ego
,
Δ
​
g
]
∈
ℝ
13
,
e_{t}^{i}=\big[c_{i},\;\Delta p_{i},\;\Delta v_{i},\;v_{\mathrm{ego}},\;\Delta g\big]\in\mathbb{R}^{13},
(1)
Each event element
e
t
i
e_{t}^{i}
encodes one detected entity relative to the ego agent:
•
entity-type code
c
i
c_{i}
: a categorical indicator distinguishing
object classes (e.g., drone, bird, other).
•
relative position
Δ
​
p
i
\Delta p_{i}
: the position of the detected
entity with respect to the ego agent.
•
relative velocity
Δ
​
v
i
\Delta v_{i}
: the velocity of the detected
entity relative to the ego agent.
•
ego velocity
v
ego
v_{\mathrm{ego}}
: the current velocity of the ego
agent.
•
goal-relative direction or offset
Δ
​
g
\Delta g
: a goal-conditioning
term that preserves navigational intent.
Rather than appending a separate global state vector, the ego-motion and
goal-conditioning terms are embedded directly into each event element. The latent
code
z
t
z_{t}
is then obtained by permutation-invariant aggregation over the event
set.
II-B
2
Event Code
The latent event code
z
t
z_{t}
defined above is a compact, permutation-invariant
embedding of the event list. Implemented with a DeepSets-style encoder
[
12
]
, it captures the spatial, dynamic, and task-conditioned
relationships among detected entities and serves as the query representation for
retrieval from the knowledge bank.
II-B
3
Event Dynamics
The latent event representation evolves according to a locally linear transition
model:
z
t
+
1
=
Ψ
​
z
t
+
Γ
​
a
t
+
ϵ
t
,
ρ
⁡
(
Ψ
)
<
1
z_{t+1}=\Psi z_{t}+\Gamma a_{t}+\epsilon_{t},\quad\rho(\Psi)<1
(2)
where
Ψ
\Psi
is the latent transition operator,
Γ
\Gamma
maps an executed
maneuver back into the latent space, and
ϵ
t
\epsilon_{t}
captures residual
modeling uncertainty. This formulation provides a compact local approximation of
the environment dynamics while preserving a direct connection between retrieved
actions and their latent consequences.
To maintain stable long-horizon behavior, we enforce contractive latent
dynamics by constraining the transition operator such that
ρ
⁡
(
Ψ
)
<
1
\rho(\Psi)<1
[
17
]
. In the current implementation, this is realized by
clamping the singular values of
Ψ
\Psi
after each update, preventing the latent
transition from becoming expansive. Candidate maneuvers are then screened with
the identity Lyapunov function
V
⁡
(
z
)
=
‖
z
‖
2
,
V(z)=\|z\|^{2},
and a transition is accepted
only if it satisfies the discrete-time stability criterion
Δ
​
V
t
=
‖
z
t
+
1
‖
2
−
‖
z
t
‖
2
<
0
.
\Delta V_{t}=\|z_{t+1}\|^{2}-\|z_{t}\|^{2}<0.
(3)
This stability filter rejects maneuvers that increase latent energy and helps
preserve recoverable motion in dense or high-risk encounters.
In addition, the latent space is trained to be kinematically informed, so that
distances
d
phys
​
(
z
t
,
z
i
)
d_{\mathrm{phys}}(z_{t},z_{i})
correlate with the suitability of
reusing stored maneuvers at the current state. The resulting environment
transition is modeled as
E
t
+
1
∼
p
⁡
(
E
t
+
1
∣
E
t
,
a
t
)
,
E_{t+1}\sim p(E_{t+1}\mid E_{t},a_{t}),
(4)
where observed transitions are logged for online refinement. During deployment,
retrieval generates candidate actions based on latent similarity, while the
transition model
(
Ψ
,
Γ
)
(\Psi,\Gamma)
evaluates their predicted consequences before
execution. In the current implementation,
Γ
\Gamma
is kept fixed during online
refinement, while
Ψ
\Psi
is updated under stability constraints.
II-B
4
Status Code
For online refinement, the system logs transition tuples of the form
S
t
=
(
E
t
,
a
t
,
r
t
,
E
t
+
1
)
S_{t}=(E_{t},a_{t},r_{t},E_{t+1})
(5)
where
r
t
r_{t}
denotes the observed reward or feasibility signal. These logged
transitions are used to evaluate executed decisions and to support online
adaptation of the latent dynamics model.
This transition log is conceptually distinct from the retrieval memory. The
knowledge bank stores compact retrieval entries
(
z
i
,
a
i
,
ρ
i
)
(z_{i},a_{i},\rho_{i})
for action
reuse, while transition tuples retain the observed before/after event information
needed for refinement.
II-C
System Architecture
II-C
1
Event Triggering Mechanism
The tracker is activated based on an event trigger condition. In this work, the
trigger is defined as the detection of the relevant object or intruder within a
predefined spatial threshold using a perception module (e.g., computer
vision-based object detection or sensor-based proximity detection).
Specifically, the tracker is initiated when
d
object
<
d
threshold
d_{\text{object}}<d_{\text{threshold}}
, where
d
object
d_{\text{object}}
denotes the
distance between the ego agent and the detected entity. This condition ensures
that only safety-critical or decision-relevant events activate the tracking and
memory recording process.
Alternatively, semantic triggers (e.g., object classification indicating
potential collision risk) can also be incorporated to enhance robustness.
II-C
2
Knowledge Bank
The knowledge bank is a structured memory module that stores retrieval entries
of the form
M
=
{
(
z
i
,
a
i
,
ρ
i
)
}
M=\{(z_{i},a_{i},\rho_{i})\}
(6)
where
z
i
z_{i}
is a latent event code,
a
i
a_{i}
is the associated maneuver, and
ρ
i
\rho_{i}
is a retrieval reliability score. In the current implementation, newly
inserted entries are initialized with a uniform reliability value 1.0 and are
subsequently down-weighted when later observations indicate unsafe or near-unsafe
outcomes (e.g., warning or collision events).
II-C
3
Retrieval Mechanism
Given the latent event code
z
t
z_{t}
, the system retrieves a top-
k
k
candidate set
𝒩
k
​
(
z
t
)
\mathcal{N}_{k}(z_{t})
according to latent-space similarity:
𝒩
k
​
(
z
t
)
=
{
(
z
i
,
a
i
,
ρ
i
)
∣
z
i
∈
Top-
​
k
​
(
sim
⁡
(
z
t
,
z
i
)
)
}
.
\mathcal{N}_{k}(z_{t})=\{(z_{i},a_{i},\rho_{i})\mid z_{i}\in\text{Top-}k(\operatorname{sim}(z_{t},z_{i}))\}.
(7)
Candidate weights are computed from both latent proximity and reliability,
w
i
=
softmax
(
−
d
(
z
t
,
z
i
)
/
τ
+
log
(
ρ
i
)
)
,
w_{i}=\operatorname{softmax}\!\left(-d(z_{t},z_{i})/\tau+\log(\rho_{i})\right),
(8)
after which unstable candidates are rejected and the remaining actions are passed
to the clustered selection module.
II-C
4
Multi-modal Action Selection
To prevent the ”average-to-collision” failure mode, a known challenge in
multimodal imitation learning
[
18
]
—where averaging two safe but
opposing maneuvers (e.g., turn left vs. turn right) results in an unsafe
intermediate action (e.g., go straight)—we implement a Clustered Weighted
Selection (CWS) strategy. Retrieved maneuvers are grouped by directional cosine
similarity. We calculate the aggregate weight for each cluster
c
c
as
W
c
=
∑
i
∈
Cluster
​
c
w
i
W_{c}=\sum_{i\in\text{Cluster }c}w_{i}
. The final action is obtained by
selecting the highest-weight group and performing weighted averaging only within
that group.
II-D
Algorithms
II-D
1
Optimization and Inference
The framework operates in two stages. Offline, a virtual-potential-field teacher
generates demonstration pairs
(
E
t
,
a
t
∗
)
(E_{t},a_{t}^{*})
for encoder pretraining and
knowledge bank initialization. Online, the agent encodes the current event list,
retrieves a candidate set of prior maneuvers, executes a selected action, and
periodically updates the transition model and retrieval reliability from observed
transitions.
ℒ
⁡
(
θ
1
)
=
λ
m
​
ℒ
m
​
e
​
t
​
r
​
i
​
c
+
λ
i
​
ℒ
imitation
\mathcal{L}(\theta_{1})=\lambda_{m}\mathcal{L}_{metric}+\lambda_{i}\mathcal{L}_{\text{imitation}}
(9)
Here,
ℒ
m
​
e
​
t
​
r
​
i
​
c
=
|
‖
z
i
−
z
j
‖
2
−
𝒟
p
​
h
​
y
​
s
​
(
E
i
,
E
j
)
|
\mathcal{L}_{metric}=\left|\|z_{i}-z_{j}\|_{2}-\mathcal{D}_{phys}(E_{i},E_{j})\right|
is the physical interpretability
constraint that aligns latent similarity with physical state similarity, while
ℒ
imitation
=
‖
a
t
−
a
t
∗
‖
2
\mathcal{L}_{\text{imitation}}=\|a_{t}-a_{t}^{*}\|^{2}
matches the latent code to
the teacher action
[
19
]
.
ℒ
⁡
(
θ
2
)
=
λ
p
​
ℛ
phys
​
(
w
,
z
)
−
λ
r
​
𝒥
perf
\mathcal{L}(\theta_{2})=\lambda_{p}\mathcal{R}_{\text{phys}}(w,z)-\lambda_{r}\mathcal{J}_{\text{perf}}
(10)
Here,
ℛ
phys
\mathcal{R}_{\text{phys}}
encourages latent-transition consistency during
online refinement by favoring retrievals that remain compatible with the learned
local dynamics, while
𝒥
perf
\mathcal{J}_{\text{perf}}
optimizes task performance.
In the current implementation,
ℛ
phys
\mathcal{R}_{\text{phys}}
primarily serves to
maintain structural consistency of the latent representation rather than directly
optimizing benchmark performance, and the encoder remains frozen during this
stage, while online refinement is applied to the transition model and retrieval
reliability.
Algorithm 1
ERA Optimization and Inference
0:
Demonstration set
𝒟
=
{
(
E
t
,
a
t
∗
)
}
\mathcal{D}=\{(E_{t},a_{t}^{*})\}
, knowledge bank
M
M
0:
Action
a
t
a_{t}
1:
Pretrain encoder
f
⁡
(
⋅
)
f(\cdot)
on
𝒟
\mathcal{D}
using
ℒ
m
​
e
​
t
​
r
​
i
​
c
\mathcal{L}_{metric}
and
ℒ
imitation
\mathcal{L}_{\text{imitation}}
2:
Encode demonstrations and initialize the knowledge bank
M
M
3:
for
each online step
do
4:
Detect event list
E
t
E_{t}
5:
Encode
z
t
=
f
⁡
(
E
t
)
z_{t}=f(E_{t})
6:
Retrieve top-
k
k
candidate maneuvers from
M
M
7:
Reject candidates that violate the latent stability constraint
8:
Select final action
a
t
a_{t}
by clustered weighted aggregation
9:
Execute
a
t
a_{t}
and observe
(
r
t
,
E
t
+
1
)
(r_{t},E_{t+1})
10:
Store
(
E
t
,
a
t
,
r
t
,
E
t
+
1
)
(E_{t},a_{t},r_{t},E_{t+1})
and periodically update the transition model
11:
end
for
12:
return
a
t
a_{t}
II-D
2
Time and Memory Complexity
The framework’s computational overhead is dominated by retrieval, which scales
linearly with the size of the knowledge bank
|
M
|
|M|
in the current
implementation, since the retrieve function computes distances from the query
latent code to all stored latent entries before applying top-
k
k
selection on
the GPU. Encoding scales linearly with the number of detected objects
n
n
.
Action selection over the retrieved set is quadratic in
k
k
in the current
implementation because pairwise cosine similarities are computed among the
retrieved candidates, but
k
k
is small and fixed in practice.
Memory usage is linear in the number of stored experiences because the bank
keeps latent codes, actions, and reliability scores for each entry, giving
𝒪
⁡
(
|
M
|
⋅
d
)
\mathcal{O}(|M|\cdot d)
storage. During training, only a temporary experience
buffer is added, so the main long-term cost remains the knowledge bank.
