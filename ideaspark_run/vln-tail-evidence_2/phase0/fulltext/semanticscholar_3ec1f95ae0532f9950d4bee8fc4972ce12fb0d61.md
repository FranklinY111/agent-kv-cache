# VLN-NF: Feasibility-Aware Vision-and-Language Navigation with False-Premise Instructions

paper_id: semanticscholar:3ec1f95ae0532f9950d4bee8fc4972ce12fb0d61
tier: T2
source_used: html_arxiv
warning: none

## Intro

Language provides a flexible interface for specifying goals to situated agents in the physical world. Vision-and-Language Navigation (VLN) is a crucial robotic task studying language grounding and path planning under partial observability. Existing VLN datasets
Anderson et al. (2018b)
;
Ku et al. (2020)
;
Qi et al. (2020)
;
Thomason et al. (2020)
and supervised agents
Pashevich et al. (2021)
;
Chen et al. (2021)
;
Chen et al. (2022)
or agents based on LLM built on them
Zhou et al. (2024b)
;
Zhou et al. (2024a)
;
Chen et al. (2024)
;
Lin et al. (2025)
typically assume that
every instruction is feasible
. In real deployments, however, humans often make mistakes when instructing robots. For example, a user may say “
pick up the plate on the table in the kitchen
" when the plate is actually elsewhere (e.g., in the lounge or even in the car). A cognitive science study
Wang et al. (2002)
found that humans mislocate an item roughly once in every seven object-location recall trials. Such instructions are semantically well-formed but factually incorrect, and they can cause agents to hallucinate similar objects or search indefinitely. Therefore, an agent must be able to explore and explicitly report when the target cannot be found, rather than simply assuming success and exploiting task priors.
Figure 1:
A toy illustration of failure modes under unreliable instructions.
For compactness, we visualize two
separate single-target
queries in the same scene (cup: feasible; plate: infeasible/absent in the kitchen).
Left: Standard VLN (DUET+VLN)
lacks an explicit
NOT-FOUND
output (hence “?” for plate).
Middle: Adding
NOT-FOUND
to action space (DUET+VLN-NF)
can lead to premature abstention.
Right: Our proposed ROAM+VLN-NF
performs evidence-gathering exploration and outputs the correct decisions.
Related efforts study instruction unreliability across embodied settings, including feasibility in 2D interfaces
Burns et al. (2022)
, stepwise VLN instruction errors
Taioli et al. (2024)
, obstruction-induced instruction–environment mismatch
Hong et al. (2024)
, and false-premise/abstention/hallucination in embodied QA or VLA
Wu et al. (2024)
;
Wu et al. (2025)
;
Hsieh et al. (2025)
;
Chakraborty et al. (2025)
.
Yet
evidence-grounded
NOT-FOUND
for
3D partially observable
VLN—where absence must be justified through autonomous exploration—is still largely unaddressed.
To this end, we introduce
VLN-Not Found (
VLN-NF
)
, a new VLN task that evaluates agents’ ability to handle false-premise instructions referring to non-existent targets.
We focus on this setting as a controlled but practical form of goal-level false premise, where absence must be established through exploration under partial observability rather than inferred from a single observation.
In
VLN-NF
, the agent must predict
NOT-FOUND
when the target object is absent from the region specified by the instruction, indicating that the instruction is infeasible.
To enable low-cost construction, we develop a scalable pipeline that converts feasible VLN instances into infeasible ones via instruction rewriting and automatic verification. An LLM replaces the original target with a plausible but absent alternative to simulate false-premise instructions, and a VLM verifies the target’s absence. This yields linguistically natural instructions with factually incorrect target descriptions. Human evaluation on a subset confirms high quality, with <2% errors.
Unlike conventional VLN, where success is defined by reaching a single goal and efficiency is measured against a shortest path,
VLN-NF
requires
evidence-gathering exploration
under partial observability: the absence of a target cannot be confirmed from a single viewpoint. Naively reusing standard VLN metrics encourages degenerate behaviors (e.g., stopping early or predicting
NOT-FOUND
without sufficient search). To enable principled comparison, we refine SPL and propose
Reach–Explore–Verify SPL (REV-SPL)
. REV-SPL (1) defines a reference exploration protocol that specifies
where
an agent should reasonably search given the instruction (e.g., local exploration when landmark cues exist and a broader room sweep otherwise), and uses the resulting reference length to normalize exploration efficiency; (2) evaluates decision quality on mixed feasible/infeasible episodes, capturing the trade-off between abstaining when appropriate and avoiding false alarms; and (3) discourages premature termination by rewarding coverage of the target room and penalizing unsupported
NOT-FOUND
. Together, this design extends SPL from shortest-path goal reaching to evidence-grounded verification under partial observability.
Standard VLN benchmarks and agents typically assume feasibility and do not expose an explicit
NOT-FOUND
decision (Fig.
1
, left).
Naively adding a
NOT-FOUND
action and training via imitation learning on reference exploration trajectories can in turn encourage premature abstention (Fig.
1
, middle).
This arises because exploration is underdetermined—many trajectories can be reasonable and there is no explicit “search finished” signal—so imitation-learned VLN agents can suffer covariate shift
Kamath et al. (2023)
;
Seo et al. (2024)
and compounding errors
Zhang et al. (2024a)
, which often manifest as unreliable stopping behavior
Xiang et al. (2020)
.
In
VLN-NF
, this can surface as premature
NOT-FOUND
predictions that are not supported by sufficient evidence
Chakraborty et al. (2025)
;
Wu et al. (2025)
.
Moreover, purely supervised approaches typically require costly trajectory-level annotations (especially for exploration), while LLM-based agents often struggle with room-to-room navigation under partial observability without stepwise guidance.
To tackle this challenge, we propose a two-stage hybrid framework,
R
oom-
O
bject
A
ware
M
ovement (
ROAM
; Fig.
1
, right), which combines supervised room localization with LLM/VLM-driven in-room exploration and verification.
ROAM first localizes the target room using a weakly supervised model, then evidence-gathering explores the room and decides whether the target object is present or should be reported as
NOT-FOUND
.
Experimental results show that existing VLN agents struggle on
VLN-NF
: a supervised baseline
Chen et al. (2022)
achieves 4.2 REV-SPL, while LLM-based agents
Zhou et al. (2024b)
;
Georgiev et al. (2024)
reach only 1.0 and 1.5 REV-SPL. In contrast,
ROAM
attains 6.1 REV-SPL, improving over the supervised baseline by 45% while requiring only room-level annotations.
Contributions.
1. Task, dataset, and construction.
We introduce
VLN-Not Found (
VLN-NF
)
, a VLN benchmark of false-premise instructions requiring evidence-gathering exploration and
NOT-FOUND
, built via an LLM rewrite + VLM absence verification pipeline with <2% human-judged errors.
2. Evaluation.
We propose
REV-SPL
, a variant of SPL that uses a reference exploration protocol and decision-quality metrics to discourage premature stopping and unsupported
NOT-FOUND
.
3. Method.
We present
ROAM
, a two-stage hybrid that localizes the target room with supervision and then performs VLM/LLM-driven in-room exploration and verification.
4. Results.
ROAM achieves
6.1
REV-SPL, outperforming a supervised baseline by
45%
while requiring only room-level annotations.

## Method

VLN-NF
builds on the Matterport3D environment
Chang et al. (2017)
and extends REVERIE
Qi et al. (2020)
with infeasible goal descriptions.
We adopt REVERIE as our base benchmark because it emphasizes goal-driven navigation and remote object grounding: instructions typically specify the target (and its surrounding context) rather than prescribing a step-by-step route as in R2R
Anderson et al. (2018b)
and related datasets.
Importantly, our construction pipeline is modular and can be transferred to other VLN datasets in future work.
Split
#Scans
#Pairs
#Instr.
#
FOUND
#NF
Train
55
2,362
4,724
2,362
2,362
Val-seen
38
234
468
234
234
Val-unseen
10
718
1,436
718
718
Table 1:
VLN-NF
statistics.
We use
scan
to denote a Matterport3D building (scan ID).
Each
pair
consists of one original REVERIE instruction (
FOUND
, feasible) and one generated
VLN-NF
instruction (NF,
NOT-FOUND
/infeasible), sharing the same scan, start viewpoint, and target room.
Val-seen scans are a subset of the training scans.
Dataset statistics and pairing.
Table
1
summarizes
VLN-NF
.
We inherit REVERIE’s environment, viewpoint graph, and official train/val_seen/val_unseen splits
Qi et al. (2020)
(Matterport3D scans
Chang et al. (2017)
); we use
scan
to denote a building and
room
to denote a segmented region within a scan.
Starting from REVERIE, we filter out instruction instances that are incompatible with
VLN-NF
, including:
(i) instructions without a well-defined target room/object for reliable navigation and verification,
(ii) cases where our rewriting+verification pipeline cannot confidently produce an absent-but-plausible replacement target after resampling (e.g., the verifier repeatedly detects the substituted object), and
(iii) episodes where the target-room connectivity/visibility is insufficient for our reference exploration protocol to achieve the minimum object-coverage requirement (used for filtering and evaluation).
For each remaining REVERIE instruction instance, we construct a one-to-one
VLN-NF
counterpart by rewriting the target object to a plausible but absent object and verifying its absence, yielding paired
FOUND
(feasible)/NF (
NOT-FOUND
, infeasible) instructions with identical navigation context (same scan, start viewpoint, and target room). The detailed statistics are shown in Table
1
.
Figure 2:
We design a scalable pipeline to rewrite VLN instructions and generate NF (
NOT-FOUND
, infeasible) ones.
An LLM-based rewriter uses commonsense priors to generate physically plausible instructions (e.g.,
water the plant underneath the window
→
clean the couch underneath the window
), while a VLM-based verifier checks that the referenced target entity is absent from the scene, ensuring NF correctness (Sec.
3
).
3.1
Task Definition
VLN-NF
extends REVERIE-style VLN
Qi et al. (2020)
with a
NOT-FOUND
option.
An agent follows an instruction
X
=
⟨
w
1
,
…
,
w
L
⟩
X=\langle w_{1},\dots,w_{L}\rangle
to navigate a Matterport3D scan represented as a graph
𝒢
=
(
𝒱
,
ℰ
)
\mathcal{G}=(\mathcal{V},\mathcal{E})
, where each node
v
∈
𝒱
v\in\mathcal{V}
is a navigable viewpoint with a panoramic RGB observation (discretized into
n
n
view images).
At step
t
t
, the agent selects (i) a neighboring viewpoint to move to, (ii)
STOP
and output a grounded target object as in REVERIE, or (iii)
NOT-FOUND
to abstain when the instruction is infeasible (i.e., the referenced target does not exist in the specified room).
Thus, each episode requires both navigation to the target room and a final decision of
FOUND
vs.
NOT-FOUND
.
3.2
Dataset Construction
Annotating exploration behavior is inherently challenging: exploration trajectories are typically long (making dense annotation costly) and underdetermined—many distinct paths can be valid—unlike traditional VLN exploitation, where shortest paths provide a clear reference. To address this, we propose a scalable pipeline to augment existing VLN datasets by (1) rewriting each instruction to create a linguistically natural but infeasible counterpart, (2) constructing an exploration protocol that can supervise imitation learning and serve as reference labels for evaluation.
As shown in Fig.
2
, we generate an infeasible counterpart for each REVERIE instance via a
rewrite-and-verify
loop
1
1
1
An example is provided in the Appendix.
.
Given instruction
𝒳
\mathcal{X}
with target object
o
o
, the Rewriter
2
2
2
Prompts are provided in the Appendix.
proposes a plausible replacement
o
′
o^{\prime}
that is not in the target-room object list
𝒜
\mathcal{A}
, and rewrites
𝒳
\mathcal{X}
into
𝒳
′
\mathcal{X}^{\prime}
by substituting
o
→
o
′
o\!\rightarrow\!o^{\prime}
while enforcing commonsense plausibility.
The Verifier then runs open-vocabulary detection over all panoramas in the target room; if any view detects
o
′
o^{\prime}
, we blacklist it and resample, otherwise we accept
𝒳
′
\mathcal{X}^{\prime}
as an NF instruction.
A manual audit on 5% of pairs yields
<
2
%
<2\%
errors
3
3
3
Details are provided in the Appendix.
, indicating that our rewriter-verifier pipeline reliably produces truly infeasible (NF) targets in the specified room.
Algorithm 1
Extract Reach Path
1:
original_final_vp
←
gt_path
​
[
−
1
]
\text{original\_final\_vp}\leftarrow\text{gt\_path}[-1]
2:
room_vps
←
VpsInSameRoom
​
(
original_final_vp
)
\text{room\_vps}\leftarrow\textsc{VpsInSameRoom}(\text{original\_final\_vp})
3:
reach_path
←
[
]
\text{reach\_path}\leftarrow[\ ]
4:
for
each
vp
in
gt_path
do
5:
reach_path.append
​
(
vp
)
\text{reach\_path.append}(\text{vp})
6:
if
vp
∈
room_vps
\text{vp}\in\text{room\_vps}
then
7:
break
8:
return
reach_path
Algorithm 2
Reference Exploration Path (Localized / Landmark-Cued)
1:
o
o
: original target object (from REVERIE annotations)
2:
𝒱
vis
​
(
o
)
\mathcal{V}_{\text{vis}}(o)
: viewpoints in the target room that can see
o
o
3:
v
start
v_{\text{start}}
: endpoint of the reach path (room entry viewpoint)
4:
5:
cand_vps
←
𝒱
vis
​
(
o
)
\text{cand\_vps}\leftarrow\mathcal{V}_{\text{vis}}(o)
6:
explore_path
←
BruteForceTSP
​
(
v
start
,
cand_vps
)
\text{explore\_path}\leftarrow\textsc{BruteForceTSP}(v_{\text{start}},\text{cand\_vps})
7:
return
explore_path
Algorithm 3
Reference Exploration Path (Coverage / No-Landmark)
1:
v
start
v_{\text{start}}
= endpoint of the reach path (room entry viewpoint)
2:
𝒱
room
\mathcal{V}_{\text{room}}
= all viewpoints in the target room
3:
𝒪
\mathcal{O}
= set of all objects in the target room
4:
𝒪
seen
=
∅
\mathcal{O}_{\text{seen}}=\emptyset
5:
explore_path
=
[
v
start
]
\text{explore\_path}=[v_{\text{start}}]
6:
visited
=
{
v
start
}
\text{visited}=\{v_{\text{start}}\}
7:
while
True
do
8:
v
curr
=
explore_path
​
[
−
1
]
v_{\text{curr}}=\text{explore\_path}[-1]
9:
𝒩
=
unvisited neighbors of
​
v
curr
\mathcal{N}=\text{unvisited neighbors of }v_{\text{curr}}
10:
if
𝒩
=
∅
\mathcal{N}=\emptyset
then
11:
break
12:
v
next
=
arg
⁡
max
v
∈
𝒩
​
|
ObjectsVisible
​
(
v
)
∖
𝒪
seen
|
v_{\text{next}}=\arg\max\limits_{v\in\mathcal{N}}|\textsc{ObjectsVisible}(v)\setminus\mathcal{O}_{\text{seen}}|
13:
explore_path.append
​
(
v
next
)
\text{explore\_path.append}(v_{\text{next}})
14:
visited.add
​
(
v
next
)
\text{visited.add}(v_{\text{next}})
15:
𝒪
seen
←
𝒪
seen
∪
ObjectsVisible
​
(
v
next
)
\mathcal{O}_{\text{seen}}\leftarrow\mathcal{O}_{\text{seen}}\cup\textsc{ObjectsVisible}(v_{\text{next}})
16:
if
|
𝒪
seen
|
/
|
𝒪
|
≥
1.0
|\mathcal{O}_{\text{seen}}|/|\mathcal{O}|\geq 1.0
then
17:
break
18:
if
|
𝒪
seen
|
/
|
𝒪
|
<
0.85
|\mathcal{O}_{\text{seen}}|/|\mathcal{O}|<0.85
then
19:
discard
the instruction-path pair
20:
else
21:
return
explore_path
Generating Reference Exploration Paths.
To decide
FOUND
vs.
NOT-FOUND
, an agent must explore the target room; however, exploration trajectories are long and underdetermined, making dense human annotation costly.
We therefore define a
reference exploration protocol
(used for training/evaluation only; not exposed to the agent) with two cases.
(1)
Localized / landmark-cued search.
When the instruction provides strong spatial cues (e.g., “beside the chair”), the plausible search region is localized.
Since our NF instruction is created by replacing the target object while keeping the surrounding description unchanged, we approximate this region by the viewpoints in the target room that can see the original target object
o
o
.
The candidate set is small (typically
N
≤
15
N\!\leq\!15
), so we compute a shortest visit order starting from the room entry viewpoint using an exhaustive TSP solver (Alg.
2
).
(2)
Coverage / no-landmark search.
Without such cues, we use a greedy explorer that repeatedly moves to the neighboring viewpoint that reveals the most
new
room objects , stopping when all room objects are observed or no unvisited neighbors remain (Alg.
3
).
If the final object coverage is below 85%, we discard the instance. Across retained subsets induced by stricter minimum reference-coverage thresholds (0.85/0.90/0.95), method ranking remains unchanged; we report the full sensitivity analysis in the appendix.
3.3
Evaluation Metrics
Exploration under partial observability is underdetermined and long-horizon, so metrics must avoid rewarding premature “I’m done” decisions.
In
VLN-NF
, an agent must (i)
reach
the target room and (ii) make a final
decision
of
FOUND
vs.
NOT-FOUND
.
We report a primary composite metric (REV-SPL) together with a small set of decomposed diagnostics for interpretability.
Success Rates.
Reach SR
is the fraction of episodes where the agent visits at least one viewpoint inside the target room.
Reach&Decision SR
counts episodes where the agent both reaches the correct room and makes the correct final decision.
Path-length Efficiency.
Following SPL
Anderson et al. (2018a)
,
Reach SPL
evaluates efficiency of reaching the target room using the reference reach path length
l
reach
,
i
l_{\text{reach},i}
:
Reach SPL
=
1
N
​
∑
i
=
1
N
S
reach
,
i
⋅
l
reach
,
i
max
⁡
(
p
reach
,
i
,
l
reach
,
i
)
.
\text{Reach SPL}=\frac{1}{N}\sum_{i=1}^{N}S_{\text{reach},i}\cdot\frac{l_{\text{reach},i}}{\max(p_{\text{reach},i},\,l_{\text{reach},i})}.
(1)
REV-SPL (Reach–Explore–Verify SPL).
Our primary metric
REV-SPL
extends SPL to capture (i) reaching the target room, (ii) correct
FOUND
/
NOT-FOUND
decision, and (iii) sufficient in-room exploration.
Let
S
i
r
∈
{
0
,
1
}
S^{r}_{i}\!\in\!\{0,1\}
indicate whether the agent reaches the target room, and let
S
i
d
∈
{
0
,
1
}
S^{d}_{i}\!\in\!\{0,1\}
indicate whether it makes the correct final decision.
We define object coverage
C
i
∈
[
0
,
1
]
C_{i}\!\in\![0,1]
as
C
i
=
|
⋃
v
∈
P
i
OBJECTSVISIBLE
​
(
v
)
|
|
O
i
|
,
C_{i}=\frac{\left|\bigcup_{v\in P_{i}}\texttt{OBJECTSVISIBLE}(v)\right|}{|O_{i}|},
where
P
i
P_{i}
is the agent’s in-room trajectory and
O
i
O_{i}
is the set of annotated object instances in the target room.
Let
ℓ
i
\ell_{i}
and
p
i
p_{i}
denote the reference and actual exploration lengths, respectively.
We compute
REV
−
SPL
\displaystyle\mathrm{REV\!-\!SPL}
=
1
N
​
∑
i
S
i
r
​
S
i
d
​
C
i
​
ℓ
i
max
⁡
(
p
i
,
ℓ
i
)
\displaystyle=\frac{1}{N}\sum_{i}S^{r}_{i}S^{d}_{i}C_{i}\,\frac{\ell_{i}}{\max(p_{i},\ell_{i})}
(2)
⋅
min
⁡
(
1
,
p
i
ℓ
i
)
.
\displaystyle\cdot\min\!\left(1,\frac{p_{i}}{\ell_{i}}\right).
We additionally report
Coverage
and average path lengths as diagnostics.
Figure 3:
Overview of our two-stage framework,
ROAM
(Sec.
4
).
Left
(Sec.
4.1
): a room-level navigator trained with
room labels only
guides the agent to enter the target room.
Right
(Sec.
4.2
): an LLM-based in-room explorer selects the next viewpoint using VLM captions as semantic context and a geometric coverage prior from
FREE
(Sec.
4.3
) to favor headings that lead to larger unsearched regions.
