# AeroPilot: Unifying Aerial Vision-Language Navigation through Skill Composition

paper_id: semanticscholar:5cc08a91b2496ef44ac3b3aa6d4554d28783d967
tier: T2
source_used: html_arxiv
warning: none

## Intro

Figure 1
:
Motivation for AeroPilot.
(a) Diverse AVLN tasks and settings.
(b) Existing task-trained policies and specialized workflows.
(c) AeroPilot supports diverse tasks through shared skills and interaction history.
Aerial Vision-Language Navigation (AVLN) enables UAVs to execute natural-language instructions grounded in visual observations
[
40
,
45
]
, such as “turn right by 90 degrees,” “approach the red vehicle ahead,” or “follow the road and stop after passing the bridge.” As shown in Fig.
1
(a), these instructions specify a motion
[
36
,
56
]
, a target
[
37
,
48
,
8
]
, or a route
[
27
,
15
,
4
]
, while these tasks may also adopt different navigation settings, such as dialog-based interaction
[
12
,
7
]
or top-down observations
[
22
,
41
,
4
]
.
Across these AVLN tasks, UAVs need to interpret instructions, assess the current situation, execute actions, and use execution feedback to guide subsequent decisions.
These shared requirements motivate us to consider:
can a unified mechanism support diverse AVLN tasks while reducing the need for task-specific training and workflow redesign?
As shown in Fig.
1
(b), existing AVLN approaches can be broadly categorized into two design principles.
1) Learning-based navigation and control methods learn policies from task-relevant data to map visual observations and language instructions to actions or trajectories
[
27
,
15
,
36
,
52
,
55
,
50
,
19
]
.
These policies are shaped by their training objectives, data coverage, and output representations, which can limit generalization to unseen environments and make adaptation across different tasks challenging.
2) Foundation-model-driven navigation methods use a pretrained language or multimodal model for navigation reasoning and decision-making, including planning with explicit spatial representations
[
14
,
11
]
, visual waypoint prediction
[
16
,
54
]
, and navigation through predefined stages or functional modules
[
51
,
41
,
31
]
.
These methods reduce reliance on task-specific training, but their workflows are often tailored to particular tasks and require further adaptation when applied to other AVLN tasks.
Tool-based agents offer a complementary perspective on cross-task reuse.
AgenticNav
[
24
]
and HarnessVLN
[
9
]
explore tool use, memory, and execution feedback for indoor navigation,
while AerialClaw
[
23
]
provides modular infrastructure for LLM-driven UAV missions.
These developments motivate us to investigate how a common agent mechanism can support diverse AVLN tasks by composing shared skills.
To this end, we propose AeroPilot, a unified agent framework for diverse AVLN tasks.
Rather than defining a separate execution workflow for each task, AeroPilot exposes reusable capabilities through a shared skill interface and lets a multimodal large language model (MLLM) select and compose them according to the instruction and interaction context.
An interaction history links observations, tool calls, execution results, and measured motion, supporting subsequent decisions throughout navigation.
The Shared Skill Library organizes reusable capabilities into four categories: Knowledge, Perception, Physical, and Progress Control.
In our current configuration, the pixel-level depth skill measures distances for scene inspection, the place memory skill stores visited locations and observations for later reference, and the task plans skill tracks objectives and progress.
These skills can be selected and combined through a shared tool interface according to the requirement of each task.
The Interaction History and Context Construction mechanism records observations, the model’s expressed intents, tool calls, execution results, and measured motion in chronological order.
To manage context size while supporting long-horizon navigation, the system compresses older records as needed, retains recent interactions, and selects observation images.
As navigation proceeds, the updated history allows the model to compare action outcomes with subsequent observations, assess task progress, and decide how to continue.
Our main contributions are as follows:
•
We propose AeroPilot, a unified agent framework for diverse AVLN tasks that supports instruction-conditioned composition of reusable skills through a shared execution mechanism, without additional task-specific training for navigation.
•
We design an interaction history and context construction mechanism that organizes observations, actions, and execution results to inform subsequent decisions.
•
Experiments on UAV-Flow, AerialVLN-S, and TravelUAV demonstrate AeroPilot’s effectiveness across diverse task settings without task-specific training, with higher success rates on the first two benchmarks and competitive results on TravelUAV.

## Method

3.1
Overview
We design AeroPilot as a unified agent framework for diverse AVLN tasks.
As shown in Fig.
2
, it decouples memory storage, capability implementation, and model invocation into three components:
Memory
,
Skill Library
, and
AeroPilot Core
.
Memory maintains instructions, observations and states, model outputs, tool calls, and tool results, providing interaction records for decision context construction.
The Skill Library provides modular, pluggable skills organized into Knowledge, Perception, Physical, and Progress Control, with each skill implementing its own operation.
AeroPilot Core manages MLLM invocation and skill-call processing without depending on operation-specific implementations.
During execution, the AeroPilot Core invokes the MLLM with the context constructed from Memory and the available skill schemas.
The model selects skills and specifies their arguments, and the Core then uses them to validate and execute the calls through the corresponding skill implementations.
The calls, results, and associated evidence are recorded in Memory, together with post-action observations and measured motion for physical operations.
The updated records then inform the next decision context, allowing subsequent operations to reflect actual execution outcomes.
This separation allows diverse AVLN tasks to share the same decision and execution mechanism while the model selects and composes skills according to the instruction and interaction context.
The following subsections elaborate the shared skill library
(Sec.
3.2
),
Memory Construction
(Sec.
3.3
),
and the execution loop that connects model decisions with environmental feedback
(Sec.
3.4
).
3.2
Shared Skill Library
AeroPilot organizes reusable skills into four categories: Knowledge, Perception, Physical, and Progress Control.
These skills are exposed through a shared interface, with the available skill schemas denoted by
𝒰
\mathcal{U}
. Each schema specifies the skill’s description, parameters, and invocation constraints, allowing the model to select and combine skills according to the instruction and interaction context rather than following a predefined workflow for each task.
Within this library,
Knowledge
provides on-demand operational guidance for flight control and navigation, including route traversal, target approach, and recovery from unexpected situations.
Perception
is designed to help the model understand the surrounding environment. We provide a pixel-depth skill to measure distances at selected image locations and an inspect-place skill to retrieve place records, which store landmark cues, historical observations, and UAV poses for visited locations.
Physical
translates the model’s movement decisions into UAV motion through two control skills. The translation skill accepts body-frame velocities and an execution duration, and the turning skill accepts a signed relative yaw angle.
Progress Control
helps the model track and manage task progress toward completion. Its skills support creating and updating place records, maintaining task plans with explicit steps and completion states, and reporting task status.
Skill invocation constraints distinguish batchable calls from exclusive calls. Batchable calls, such as pixel-depth queries and inspect-place queries, can be submitted together and run concurrently. Exclusive calls, such as flight actions and place-record updates, must be submitted alone.
Sec.
6
in the supplementary material provides complete skill specifications, operational knowledge entries, and examples of skill inputs and outputs.
Figure 3
:
Memory construction.
History compression retains the latest
K
K
complete interactions, while visual selection limits images to budget
B
B
. Context projection preserves temporal order and call–result links to construct the next decision context.
3.3
Memory Construction
As navigation proceeds, images, UAV poses, model outputs, and execution feedback accumulate, making it difficult to retain all information within a limited model context.
As illustrated in Fig.
3
, AeroPilot organizes this information into a chronological interaction history and constructs the decision context through history compression, recent-history retention, and visual selection, managing context size while preserving relevant information for subsequent decisions.
Interaction History.
The original instruction
I
I
is recorded once at task initialization. The completed interaction at round
t
t
is represented as
𝒯
t
=
(
S
t
,
A
t
,
R
t
)
,
\mathcal{T}_{t}=(S_{t},A_{t},R_{t}),
(1)
where
S
t
S_{t}
contains observations, task state, and available motion information;
A
t
A_{t}
is the execution window containing the selected tool calls and their arguments, with the model’s public action intent stored alongside it; and
R
t
R_{t}
contains the corresponding results. Tool calls and their results are paired by call identifiers, and completed interactions are stored chronologically as the History,
H
t
=
(
𝒯
1
,
𝒯
2
,
…
,
𝒯
t
)
.
H_{t}=(\mathcal{T}_{1},\mathcal{T}_{2},\ldots,\mathcal{T}_{t}).
(2)
History Compression and Recent-History Retention.
The system invokes an MLLM to summarize earlier records when the context exceeds the model’s context window, while retaining the latest
K
K
complete interactions. Compression boundaries lie between complete interactions. The summary covers task progress, key decisions and outcomes, and failures and recovery attempts, while retaining evidence references, execution facts, and loaded knowledge. Once the summary passes structural and reference validation, the compressed history is represented as
M
t
\displaystyle M_{t}
=
Compress
⁡
(
H
t
−
K
)
,
\displaystyle=\operatorname{Compress}(H_{t-K}),
(3)
H
~
t
\displaystyle\widetilde{H}_{t}
=
M
t
⊕
(
𝒯
t
−
K
+
1
,
…
,
𝒯
t
)
,
\displaystyle=M_{t}\oplus(\mathcal{T}_{t-K+1},\ldots,\mathcal{T}_{t}),
where
M
t
M_{t}
summarizes the history through round
t
−
K
t-K
, and
⊕
\oplus
denotes ordered concatenation. If no new summary is accepted,
H
~
t
\widetilde{H}_{t}
retains the previous summary together with all subsequent interactions. If no summary exists,
H
~
t
=
H
t
\widetilde{H}_{t}=H_{t}
.
Visual Selection and Context Projection.
Visual selection uses a shared budget of
B
B
images.
The system pins the initial and current observations when available and retains the latest
L
L
observations.
It allocates the remaining image budget to earlier images selected at logarithmically spaced intervals, with denser coverage of recent history and sparser coverage of distant history
[
35
]
.
The selected images are deduplicated and combined with the retained textual interaction history to construct the decision context. This reduces redundant visual input while preserving the sequence of interactions and their execution outcomes.
Context projection combines the original instruction, history representation, latest state, and selected images into the decision context:
c
t
+
1
=
Project
⁡
(
I
,
H
~
t
,
S
t
+
1
,
𝒱
t
+
1
)
,
|
𝒱
t
+
1
|
≤
B
,
c_{t+1}=\operatorname{Project}(I,\widetilde{H}_{t},S_{t+1},\mathcal{V}_{t+1}),\qquad|\mathcal{V}_{t+1}|\leq B,
(4)
where
S
t
+
1
S_{t+1}
is the latest state available for the next decision and
𝒱
t
+
1
\mathcal{V}_{t+1}
is the selected image set. Projection preserves the chronological order of interactions and the associations between tool calls and their results. The decision context is combined with skill schemas
𝒰
\mathcal{U}
to form the model request:
𝒳
t
+
1
=
Assemble
⁡
(
c
t
+
1
,
𝒰
)
.
\mathcal{X}_{t+1}=\operatorname{Assemble}(c_{t+1},\mathcal{U}).
(5)
3.4
Execution-Grounded Agent Loop
As illustrated in Fig.
2
, AeroPilot connects context construction, model decisions, skill execution, and feedback updates through a shared loop for diverse AVLN tasks. The model selects skills based on the current context, and execution feedback informs subsequent decisions, following the interaction pattern of LLM-based agents
[
46
,
32
]
.
Decision and Action Execution.
At round
t
t
, the shared multimodal model generates an execution window from the model request:
A
t
=
Π
⁡
(
𝒳
t
)
=
(
a
t
,
1
,
…
,
a
t
,
n
t
)
,
A_{t}=\Pi(\mathcal{X}_{t})=(a_{t,1},\ldots,a_{t,n_{t}}),
(6)
where
Π
\Pi
denotes the shared MLLM used without task-specific training,
a
t
,
i
a_{t,i}
denotes a tool call with its arguments, and
n
t
n_{t}
is the number of calls in the window.
Each window contains either batchable calls or a single exclusive call, following the invocation constraints described in the Shared Skill Library. AeroPilot Core validates and executes these calls through the corresponding skill implementations.
After a physical operation, a new observation is obtained for the next decision.
Feedback and Subsequent Decisions.
After execution, the model outputs, tool calls, and corresponding results are recorded as part of
𝒯
t
\mathcal{T}_{t}
in
H
t
H_{t}
. Post-action observations and measured motion are included in the latest state
S
t
+
1
S_{t+1}
. The history and latest state are then used to construct the next model request:
(
I
,
H
t
,
S
t
+
1
)
→
context construction
𝒳
t
+
1
→
Π
A
t
+
1
.
(I,H_{t},S_{t+1})\xrightarrow{\text{context construction}}\mathcal{X}_{t+1}\xrightarrow{\Pi}A_{t+1}.
(7)
The model uses execution feedback to assess task progress and decide whether to continue acting, gather additional information, or update the plan. It may report completion or blockage based on the available observations and feedback, while the core validates the reporting call and its evidence references. Successful skill execution, plan completion states, and history summaries do not by themselves establish task success.
Table 1:
Success rates (%) on UAV-Flow under fixed and open instructions.
Overall is the sample-weighted success rate across 273 cases
per setting; baseline Overall values are recomputed from
the reported per-category rates.
A/D denotes ascent/descent.
Bold and underline indicate the best and second-best values,
respectively, in each setting, including ties.
Method
Approach
Retreat
Pass
Land
Turn
Move
Shift
Rotate
Surround
A/D
Overall
Fixed instructions
CMA-UAV
0
91.67
25.00
0
0
0
0
0
0
0
7.69
Travel-UAV
35.71
100.00
25.00
53.70
20.00
13.33
85.71
46.67
58.33
84.21
52.38
OpenVLA-UAV
45.24
100.00
37.50
46.30
73.33
66.67
77.55
20.00
100.00
89.47
59.34
π
0
\pi_{0}
-UAV
59.52
100.00
50.00
66.67
33.33
60.00
18.37
46.67
58.33
26.32
49.45
WorldVLN
97.62
91.67
40.00
92.59
60.00
100.00
85.71
46.67
58.33
94.74
79.12
AeroPilot (Ours)
†
88.10
75.00
97.50
90.74
100.00
100.00
97.96
100.00
75.00
84.21
92.31
Open instructions
CMA-UAV
0
91.67
25.00
0
0
0
0
0
0
0
7.69
Travel-UAV
42.86
100.00
32.50
40.74
6.67
6.67
75.51
40.00
100.00
78.95
50.18
OpenVLA-UAV
47.62
100.00
55.00
40.74
73.33
60.00
85.71
6.67
100.00
84.21
61.17
π
0
\pi_{0}
-UAV
71.43
100.00
62.50
72.22
80.00
80.00
40.82
60.00
75.00
15.79
62.64
WorldVLN
95.24
91.67
40.00
98.15
53.33
100.00
85.71
33.33
41.67
94.74
78.02
AeroPilot (Ours)
†
80.95
100.00
97.50
85.19
100.00
86.67
97.96
100.00
58.33
89.47
90.11
†
Zero-shot evaluation without training on the target benchmark.
