# Ask When It Pays: Cost-Aware Open-Ended Interaction for Instance Goal Navigation

paper_id: semanticscholar:5b8272ba5916f2d9131eb50e6c811fd39cc0d813
tier: T2
source_used: html_arxiv
warning: none

## Intro

A household robot asked to
“bring me the cup”
may face uncertain room boundaries, several same-category instances, and routes that reach different but seemingly valid candidates. This is
Instance Goal Navigation (IGN)
. Unlike Vision-and-Language Navigation (VLN)
[
4
]
, where language often specifies a path, or ObjectNav
[
7
]
, where any object from a target category may suffice, IGN requires resolving instance-level ambiguity from a description in a scene with distractors. The objective can remain ill-posed from perception and the coarse instruction alone, because room context, object attributes, spatial relations, and partial routes may each support multiple targets
[
60
,
51
,
68
,
27
]
. Interaction with a knowledgeable oracle is therefore a natural way to make the task well specified. This raises three coupled design questions:
when
to ask,
what
to ask, and
how the agent uses the answer
. We review the dialog-navigation lineage in §
2
and turn next to its open problems.
Existing interactive navigation work
[
53
,
36
,
37
,
15
,
17
,
52
,
20
,
22
]
has shown that agents can query an oracle and use the answers to navigate, including in zero-shot MLLM settings. Yet most formulations still leave two issues under-specified. The space of possible questions is hand-designed, and the cost of asking is absent or treated uniformly. This matters because a target-confirmation question and a route-guidance question provide very different amounts of oracle information. Under cost-agnostic evaluation, an agent can improve Success Rate (SR) by repeatedly asking high-information route questions, while raw SR cannot separate efficient ambiguity resolution from heavy oracle use.
We recast interactive IGN as a cost-sensitive uncertainty-reduction problem. The agent should ask the question whose answer is expected to reduce the most navigation uncertainty relative to its query cost. The missing link is explicit knowledge of which linguistic cues reduce uncertainty and how queries for those cues should be priced
[
16
]
. We build this link by applying an information-gain-inspired analysis to heterogeneous human-authored navigation corpora. The mined cues are collapsed into four question types covering appearance, location or region, direction or route, and target verification, with locked per-type costs derived from corpus statistics. Route-level questions remain available because they are useful, but their higher information value is reflected in evaluation.
To study this formulation, we need episodes where ambiguity is explicit, controllable, and connected to grounded oracle answers. We therefore construct an interactive IGN benchmark in Isaac Sim with object-instance annotations, room metadata, controlled same-category distractors, and type-specific oracle answers grounded to the target instance
[
35
,
34
]
. Each episode gives the agent a coarse goal such as “Find a laptop” and requires it to identify the intended instance without a human route trajectory
[
48
,
53
,
72
,
42
,
36
]
. Difficulty is assigned before evaluation from distractor count, same-room distractors, contextual ambiguity, and initial path distance, then episodes are sampled into balanced easy, medium, and hard splits. We evaluate with Weighted Success Rate, which discounts successful navigation by the accumulated query costs while reducing to SR when no question is asked
[
4
,
24
,
28
,
8
,
47
,
49
,
3
]
. Together, the controlled difficulty factors, typed question traces, and weighted metric let us diagnose whether failures arise from target identity, spatial uncertainty, distractor verification, or inefficient oracle use.
We then instantiate this setting with a modular zero-shot MLLM navigator,
TANDEM
, via
T
wo-st
A
ge
N
avigation with
D
isentangl
E
d planning and
M
etric grounding. The design decouples navigation planning from 3D grounding and metric execution. A Navigator MLLM reasons over the current observation, symbolic spatial memory, and accumulated oracle facts, maintaining context about explored spaces and object evidence. Instead of asking the MLLM to manipulate metric 3D state directly, a Grounder maps the Navigator’s plan to a local waypoint, and a deterministic executor handles motion and collision. The Navigator also decides whether to ask a cost-aware question when important cues remain unresolved. To prevent interaction from replacing navigation, the oracle provides natural-language spatial cues but never metric coordinates, compass angles, or direct action commands.
Across MLLM backbones and simulator settings, TANDEM improves Weighted SR over no-interaction and uniform-cost interactive comparisons, with the largest gains on hard episodes involving many distractors, ambiguous rooms, or visually similar objects. The diagnostic results show that useful interaction is structured rather than uniform. Appearance and region questions reduce early target uncertainty, route questions resolve spatial uncertainty at ambiguous branches, and verification questions prevent stopping on distractors.
Our contributions are:
•
We formulate interactive IGN as cost-sensitive uncertainty reduction and derive a four-type question taxonomy with data-derived penalties from human navigation corpora.
•
We build a controllable instance-level IGN benchmark with grounded oracle answers, balanced difficulty splits, and Weighted Success Rate for diagnosing interaction efficiency.
•
We provide TANDEM as a modular zero-shot MLLM baseline and show that cost-aware interaction, spatial memory, and disentangled grounding improve navigation performance.

## Method

We model interactive instance-goal navigation as cost-sensitive uncertainty reduction, where interaction acquires typed cues that reduce target or spatial ambiguity. The three components form a single protocol. The question taxonomy defines what information can be requested and how each request is priced (§
3.1
). The benchmark instantiates this taxonomy with grounded answer sources for each question type (§
3.2
). TANDEM then operates under the same protocol, deciding when to ask, how to store the answer, and how to ground the resulting plan into motion (§
3.3
).
3.1
Question Utility Modeling
We derive the question taxonomy and its interaction costs from an information-gain-inspired uncertainty model. Useful questions should reduce navigation uncertainty, and their costs should reflect how informative the corresponding cues are in human navigation language. Let
S
S
denote the hidden target state. The intrinsic value of a candidate question
q
q
with answer
a
a
is its expected information gain (EIG)
[
29
]
:
EIG
⁡
(
q
)
=
H
⁡
[
p
t
​
(
S
)
]
−
𝔼
a
∼
p
⁡
(
a
∣
q
)
​
[
H
⁡
[
p
t
​
(
S
∣
q
,
a
)
]
]
.
\mathrm{EIG}(q)\;=\;\mathrm{H}\!\left[p_{t}(S)\right]-\mathbb{E}_{a\sim p(a\mid q)}\!\left[\mathrm{H}\!\left[p_{t}(S\mid q,a)\right]\right].
(1)
Eq. (
1
) motivates cost-sensitive interaction: the agent should ask questions that reduce
H
​
[
p
t
​
(
S
)
]
\mathrm{H}[p_{t}(S)]
substantially relative to their cost. Directly computing this quantity is impractical because the posterior
p
t
​
(
S
∣
q
,
a
)
p_{t}(S\mid q,a)
over real targets in real scenes is unobservable. We therefore use heterogeneous human-authored navigation corpora as an empirical proxy for which cues typically reduce target and spatial ambiguity. Rather than estimating exact posterior information gain, this mining step provides a reproducible, data-derived prior for assigning question costs.
We canonicalize records from R2R
[
4
]
, REVERIE
[
42
]
, RxR
[
25
]
, CVDN
[
53
]
, and SOON
[
72
]
, covering route instructions, dialog histories, and object-grounded descriptions. A fixed-schema Qwen3.5-4B scorer labels each record with a closed set of prior cues, evidence spans, an importance score, an uncertainty-reduction label, and a rank. We then group the mined cues by answer semantics into four interaction-level question types, so the taxonomy is induced from the uncertainty-mining ontology while each type remains tied to the ambiguity its answer is meant to reduce.
From cue utility to per-type cost.
For each cue
c
c
, we compute a composite utility score from three observable mining statistics:
U
c
=
λ
1
​
s
¯
c
+
λ
2
​
h
c
+
λ
3
​
r
c
,
U_{c}\;=\;\lambda_{1}\,\bar{s}_{c}\;+\;\lambda_{2}\,h_{c}\;+\;\lambda_{3}\,r_{c},
(2)
where
s
¯
c
\bar{s}_{c}
is the average scorer-assigned importance,
h
c
h_{c}
is the fraction of cue mentions marked as high-gain, and
r
c
r_{c}
is the fraction of records in which the cue is ranked first. Cue utilities are mention-weighted within each question type and rescaled into locked per-type costs
w
t
w_{t}
(Appendix
A
). More informative question types receive larger penalties because they expose stronger oracle assistance and should be discounted more heavily when measuring autonomous navigation ability. Table
1
summarizes the resulting taxonomy, the primary uncertainty reduced by each answer type, and the locked cost used by the benchmark metric defined next.
Table 1:
Question types induced by uncertainty mining and their per-type cost coefficient
w
t
w_{t}
.
Question type
Primary uncertainty reduced
Penalty
w
t
w_{t}
Type 1 appearance
Target identity among same-category instances
0.182
Type 2 region
Room or region to search
0.162
Type 3 direction/route
Branch, corridor, or layout direction to follow
0.240
Type 4 confirmation
Whether a visible candidate is the target
0.103
3.2
Benchmark Construction
To compare with prior baselines, we first evaluated agents on existing dialog and instruction-following benchmarks
[
53
,
42
,
72
]
. Cost-sensitive interactive IGN also requires state that those datasets do not expose at runtime: persistent object identities, room membership, controllable same-category distractors, and typed answer sources tied to the target instance. We therefore construct an instance-level benchmark in Isaac Sim using USD scenes
[
41
]
, whose metadata gives a consistent object, room, pose, and relation graph.
Each episode gives a coarse goal such as “Find a laptop” and asks the agent to identify the intended instance among same-category distractors, without a human route trajectory. The released record contains the scene id, difficulty label, instruction, start pose, target category and instance id, goal room and region, reference-view id, natural-language target description, and oracle metadata. Construction-only fields such as distractor lists, target boxes, and structured attributes are retained for validation but hidden when they would leak the answer.
For each scene, we build an instance inventory and room-object graph, keep manually verified discrete object categories, cap extremely frequent categories, enumerate same-category distractors, and sample reachable starts. For each target, we use a target-facing reference view and ask Qwen3.5-4B to verify visibility, then generate a compact appearance-and-relation description without room names. Post-generation checks remove wrong-category references, room leakage, empty descriptions, and descriptions that do not distinguish the target from its distractors. These fields provide Type 1 and Type 2 answers, while Type 3 and Type 4 are generated from route renders, occupancy maps, and visibility checks as described in §
3.3
.
Each episode receives a deterministic difficulty score from distractor count, same-room distractors, contextual ambiguity, and the initial path distance. We bin episodes into easy, medium, and hard, then sample a 30:40:30 evaluation split from an eligible corpus of
22,905
22{,}905
episodes across 262 scenes, 70 target categories, and 11 normalized goal-room labels. The evaluation subset used in §
4
contains 500 episodes. Figure
1
summarizes the full-benchmark statistics, while Appendix
B
details the filtering rules, difficulty formula, and geometry validation checks.
Figure 1:
Benchmark statistics.
Overview of the dataset composition, including episode distribution by difficulty, distractor room and instance counts, target object categories, goal-distance distribution, and goal-room distribution.
Weighted Success Rate.
Standard SR ignores how much oracle information was consumed. We therefore charge each question by its per-type cost
w
t
w_{t}
from Eq. (
2
) and define the episode score:
Weighted
SR
e
(
τ
)
=
𝟏
{
d
e
≤
τ
}
exp
(
−
∑
i
=
1
N
e
w
type
⁡
(
q
e
,
i
)
)
\mathrm{Weighted\,SR}_{e}(\tau)=\mathbf{1}\{d_{e}\leq\tau\}\exp\!\left(-\sum_{i=1}^{N_{e}}w_{\mathrm{type}(q_{e,i})}\right)
(3)
where
d
e
d_{e}
is the final distance to the target,
τ
\tau
is the success threshold,
N
e
N_{e}
is the number of questions in episode
e
e
, and
type
⁡
(
q
e
,
i
)
\mathrm{type}(q_{e,i})
is the type of the
i
i
-th question. The discount lies in
[
0
,
1
]
[0,1]
, repeated questions are charged repeatedly, and successful no-question episodes reduce to plain success. Failed episodes receive zero. The dataset-level average is given in Appendix
A
.
3.3
TANDEM: Two-stage Navigation with Disentangled Planning and Metric Grounding
TANDEM instantiates the benchmark protocol as a stateful zero-shot MLLM navigator. Each step has exactly one high-level outcome. The agent either asks one typed question, moves toward a grounded local subgoal, or stops with target-confirmation evidence.
Two-stage planning and grounding.
At step
t
t
, following the compass-aligned observation design of SpatialNav
[
63
]
, the simulator renders an 8-view panorama
O
t
=
{
o
t
k
}
k
=
0
7
O_{t}=\{o_{t}^{k}\}_{k=0}^{7}
, where each
o
t
k
o_{t}^{k}
is a
90
∘
90^{\circ}
Field-of-View RGB view and adjacent view centers are
45
∘
45^{\circ}
apart. The Planner does not receive a metric map. Instead, it observes
𝒳
t
=
(
O
t
,
g
,
H
t
,
R
t
,
F
t
,
M
t
)
\mathcal{X}_{t}=(O_{t},g,H_{t},R_{t},F_{t},M_{t})
, where
g
g
is the coarse goal,
H
t
H_{t}
is the movement history,
R
t
R_{t}
is the remaining question budget,
F
t
F_{t}
is the Fact Base of oracle-confirmed information, and
M
t
M_{t}
is a structured Spatial Memory. It then produces one semantic decision,
z
t
=
Π
θ
​
(
𝒳
t
)
,
z
t
∈
{
ASK
​
(
ℓ
t
,
q
t
)
,
MOVE
​
(
k
t
,
u
t
,
ρ
t
,
Δ
​
M
t
)
,
STOP
​
(
ρ
t
)
}
.
z_{t}=\Pi_{\theta}(\mathcal{X}_{t}),\quad z_{t}\in\{\textsc{ASK}(\ell_{t},q_{t}),\,\textsc{MOVE}(k_{t},u_{t},\rho_{t},\Delta M_{t}),\,\textsc{STOP}(\rho_{t})\}.
(4)
Here
ℓ
t
∈
{
1
,
2
,
3
,
4
}
\ell_{t}\in\{1,2,3,4\}
is the question type,
q
t
q_{t}
is the question text,
k
t
k_{t}
selects one panorama view,
u
t
u_{t}
is a place-based local subgoal,
ρ
t
\rho_{t}
records the purpose and high-level reasoning, and
Δ
​
M
t
\Delta M_{t}
is the Planner’s belief update. A move decision is deliberately semantic rather than metric. The Planner chooses a direction and describes the intended traversable place, while the Grounder receives only the selected
90
∘
90^{\circ}
view, the local subgoal, and the purpose, then selects one cell on an
8
×
8
8\times 8
grid as the concrete local target. The executor back-projects this cell through the camera model and floor-plane geometry into a short world-frame waypoint, then applies deterministic local control. Before committing to motion, it casts forward rays at multiple heights. If any ray detects an obstacle within
0.6
0.6
m, the executor turns toward the nearest collision-free neighboring heading and writes the blocked direction into Spatial Memory.
After each step, the controller merges the Planner’s belief update with newly observed openings, candidate objects, oracle facts, and execution feedback. Spatial Memory is thus a language-level record of visited regions, unexplored openings, blocked moves, route hints, and candidate checks, not an occupancy map exposed to the MLLM. Because pose, grounded waypoints, and active spatial hints share the same world frame, the controller can recompute bearing and distance after detours rather than losing the intended route after a turn. This separation keeps the MLLM’s role qualitative and makes metric quantities, collision handling, and pose updates auditable. Figure
2
shows the full flow, and Appendix
C
gives the prompt schema, observation ablation, and local-control details.
Figure 2:
TANDEM decomposes interactive instance image-goal navigation into two coupled stages.
(Left)
Question Utility Modelling
(§
3.1
).
(Right)
Agent and Interactive Protocol
(§
3.3
)
Cost-aware interaction and typed oracle.
Cost awareness comes from the same stateful interface rather than from a separate learned cost model. At every Planner call, the agent observes the remaining question budget, the relative penalties of the four question types, the Fact Base, and Spatial Memory. If it asks, no movement is executed in that step. The controller sends the selected type and natural-language question to the Oracle, charges the corresponding penalty in Eq. (
3
), stores the answer in the Fact Base, and exposes it to later Planner calls. Thus duplicate or low-value questions compete against information already resolved by earlier answers, observations, and failed moves.
The Oracle follows the same four-type interface used in the benchmark metric, so different answers reduce different uncertainties and incur the corresponding penalties. Type 1 answers use the sanitized target appearance description and cannot reveal room or route cues. Type 2 answers use the room-object graph and may name the room or region, but cannot add appearance details.
Type 3 answers are generated from two internal sources, a front-view clip rendered over the first
4
4
m of the shortest path from the current pose toward the target and occupancy-map metadata such as free-space connectivity, openings, and room adjacency. The Oracle summarizes these sources as a natural-language route or layout hint, but the Planner never receives the raw clip, occupancy map, camera poses, waypoint coordinates, path length, compass heading, step count, final target coordinate, or exact action sequence. Type 4 verifies a visible candidate using the current front view and geometric visibility checks, returning a positive answer only when the queried candidate is the target, visible in front, and within
3
3
m. Otherwise, it returns “no” or a short negative rationale. A positive Type 4 answer creates a follow-up state in which the Planner either stops if close enough or takes one closer move before stopping. Stop decisions are therefore tied to explicit confirmation or to a spatial hint that places the agent within the success threshold, rather than to the Grounder alone.
