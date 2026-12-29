# NavHarness: Adaptive Goals for Agentic Vision-Language Navigation

paper_id: arxiv:2609.39915
tier: H
source_used: html_arxiv
warning: none

## Intro

Vision-Language Navigation (VLN) requires an embodied agent to follow natural-language instructions using visual observations
(
Anderson et al., 2018
)
. In continuous environments, the agent must translate route descriptions into physical movement while avoiding obstacles and recognizing when it has reached the destination
(
Krantz et al., 2020
)
. Training on large-scale expert trajectories has driven substantial advances in task-specific policies and navigation foundation models
(
Zhang et al., 2024
;
Cheng et al., 2025
;
Qwen Team, 2026
)
. However, an instruction cannot prescribe the appropriate response to every situation encountered during execution. Following the intended route therefore requires an agent to continually interpret new observations in the context of the instruction and adapt its actions as the environment is revealed.
General-purpose multimodal agents offer a promising basis for such adaptive decision-making. Agent frameworks allow models to interleave reasoning, tool use, and environmental feedback
(
Yao et al., 2023
)
. In VLN, this interaction pattern enables a multimodal model to interpret the current scene, execute movements through navigation tools, and use the resulting observations to guide subsequent decisions. Recent navigation agents have demonstrated the potential of this approach through competitive performance with navigation foundation models
(
Li et al., 2026
;
Zhou et al., 2026
;
Chen et al., 2026
)
. However, deciding what to do at an individual step is only part of the problem. Sustained navigation also requires keeping local execution consistent with the route instruction and managing the information carried forward between decisions.
Two challenges arise in this setting. First,
locally plausible actions do not ensure consistency with the intended route
. Partial observations, detours, and mistaken turns can cause the actual trajectory to diverge from the agent’s assumed progress. Without checking whether an intended local objective has been achieved, the agent may base subsequent decisions on an incorrect interpretation of its progress along the route, allowing deviations to compound over long horizons
(
Zhou et al., 2026
)
. Second,
accumulating interaction history increases inference overhead
. Repeatedly including past observations and tool interactions enlarges the input required for subsequent decisions. Indiscriminate truncation, however, can remove landmarks, corrections, or unfinished objectives that remain necessary for navigation and recovery. An explicit distinction between what has been accomplished and what remains unresolved offers a common basis for addressing both challenges.
To this end, we introduce NavHarness, an agentic VLN framework comprising a Goal Agent, a Verify Agent, a Memory Agent, and a Visuomotor Agent (Figure
1
). To keep local execution aligned with the route instruction, the framework couples
adaptive goal generation with explicit completion verification
. The Goal Agent formulates local goals from the instruction, current observation, and execution history, allowing the immediate objective to reflect the situation actually encountered. Each goal is paired with a verification question that specifies an observable completion condition. At each step, the Visuomotor Agent executes actions toward the goal, while the Verify Agent checks subsequent observations to assess whether that condition has been satisfied. Verification feedback guides whether to continue execution, advance to the next goal, or revise the objective to recover from a deviation while retaining unfinished task state. This separates goal pursuit from completion assessment, grounding progress updates in observed outcomes rather than issued actions alone.
Moreover, we introduce
progress-aware multimodal context compression
to limit the growth of interaction history while preserving information needed for navigation. The Memory Agent uses verified goal completion as a boundary for compression, distinguishing completed interactions that can be summarized from context still needed for ongoing execution. It condenses the multimodal history of completed goals into compact summaries that preserve route progress, relevant landmarks, and corrections, while retaining recent evidence for the active goal and carrying unfinished state forward when goals are revised. Subsequent decisions can thus build on prior progress without repeatedly processing the full sequence of past observations and interactions. By coupling compression boundaries and information retention to verified progress, this design reduces the historical context carried into subsequent decisions while avoiding the loss of unresolved objectives and recovery-relevant evidence that indiscriminate truncation can cause.
We evaluate NavHarness on R2R-CE and RxR-CE, compare framework variants across three model backbones, and analyze context evolution during execution. With GPT-6-Astra as backbone, NavHarness achieves success rates (SR) of 79.0% on R2R-CE and 82.5% on RxR-CE, compared with 74.0% and 76.3%, respectively, for Codex CLI using the same backbone. Analyses of execution traces further show that compression reduces decision input at selected navigation stages. In real-world evaluation, NavHarness achieves 83.3% SR and 1.51 m navigation error across eight challenging routes, each evaluated three times.
Our contributions are threefold:
•
We introduce NavHarness, an agentic VLN framework that couples adaptive local goals with goal-specific completion verification, grounding progress updates in observed outcomes and supporting continued execution and recovery along the intended route.
•
We develop a progress-aware multimodal memory mechanism that uses verified goal completion to define compression boundaries, summarizing completed interactions while preserving the context and unfinished task state needed for subsequent navigation.
•
Experimental results on VLN-CE, and Real-World show that the NavHarness outperforms navigation foundation models which trained on large-scale datasets in a zero-shot setting.

## Method

3.1
Task Formulation and Framework Overview
Figure 2:
NavHarness framework.
Adaptive goals guide execution; observation-based verification provides feedback for the next step and goal revision or advancement. Verified completion triggers multimodal memory compression. The two situations illustrate route following and recovery.
Given an instruction
x
x
and an initial RGB observation
o
0
o_{0}
, an embodied agent must navigate to the specified destination in an unfamiliar environment. At interaction step
t
t
, it selects an action or short action sequence
a
t
a_{t}
using the instruction, current view, and history. Execution returns observation
o
t
+
1
o_{t+1}
and an execution record. Each step may include several low-level movements.
As shown in Figure
2
, NavHarness organizes navigation around adaptive goals with observable completion conditions. The Goal Agent specifies a local goal and its verification question, the Visuomotor Agent executes actions toward the goal, and the Verify Agent assesses the observed outcomes. Verification feedback guides continued execution, goal revision, or advancement to the next goal. Verified completion also defines a boundary for the Memory Agent to compress the corresponding history. The updated memory supplies context for subsequent goal generation, execution, and verification, linking navigation progress to context management.
We denote the active goal by
g
k
g_{k}
and its verification question by
q
k
q_{k}
, where
k
k
indexes goal updates and
t
t
indexes interaction steps. The shared historical context is
c
t
=
(
m
t
,
r
t
)
c_{t}=(m_{t},r_{t})
:
m
t
m_{t}
contains compressed memory and retained visual evidence, while
r
t
r_{t}
contains recent interaction records, including available verification feedback. The original instruction and current observation remain available alongside this context.
3.2
Goal Agent: Adaptive Local Goals
The Goal Agent generates one local goal at a time, grounding it in the encountered situation:
(
g
k
,
q
k
)
=
𝒢
⁡
(
x
,
o
τ
k
,
c
τ
k
)
,
(g_{k},q_{k})=\mathcal{G}(x,o_{\tau_{k}},c_{\tau_{k}}),
(1)
where
τ
k
\tau_{k}
is the interaction step at which goal
k
k
is established. The goal
g
k
g_{k}
specifies a desired navigation outcome, while
q
k
q_{k}
identifies the visual evidence or spatial relation that would support its completion. A goal may span multiple interaction steps, allowing the Visuomotor Agent to adapt its movements to the current view while pursuing the same objective.
When observations or verification feedback indicate that the active goal no longer fits the scene, the Goal Agent formulates a corrective goal from the updated context. Figure
2
illustrates this distinction: a route-following goal directs the agent toward the yellow chair and then to turn left, whereas an unexpected stairway motivates a corrective goal to return to the corridor before resuming the route. The original instruction constrains the revised goal, and unfinished state is carried forward. Goal revision supports recovery without marking an unresolved route stage as complete.
3.3
Verify Agent: Goal-Specific Completion Verification
The Verify Agent assesses goal completion after each interaction step, separating outcome assessment from action generation:
p
t
+
1
=
𝒱
⁡
(
x
,
g
k
,
q
k
,
o
t
+
1
,
c
t
+
1
−
)
.
p_{t+1}=\mathcal{V}(x,g_{k},q_{k},o_{t+1},c_{t+1}^{-}).
(2)
Here,
c
t
+
1
−
c_{t+1}^{-}
includes the latest observation and execution record but excludes the verification judgment being generated. The Verify Agent produces qualitative feedback
p
t
+
1
p_{t+1}
that answers
q
k
q_{k}
, identifies supporting observational evidence, and reports unmet or uncertain conditions. It is instructed to assess completion against the observed outcome, with planned actions and expected landmarks defining the conditions to check. The feedback is then appended to the recent interaction history. For example, in Figure
2
, a question requiring both the green sofa and the doorway to be visible after a turn remains unsatisfied if only the sofa is observed.
For an incomplete goal, the Verify Agent provides feedback on what remains to be achieved, guiding the Visuomotor Agent’s next interaction. A mismatch between the goal and the scene supports goal revision, while verified completion supports advancement and triggers memory compression. For the final goal, the Verify Agent assesses the instructed stopping condition and informs the stop decision. These judgments are based on the observations available during navigation.
3.4
Visuomotor Agent: Goal-Conditioned Execution
The Visuomotor Agent translates the active goal into navigation actions using the current observation, historical context, and verification feedback:
a
t
=
ℰ
⁡
(
x
,
g
k
,
q
k
,
o
t
,
c
t
,
p
t
)
,
a_{t}=\mathcal{E}(x,g_{k},q_{k},o_{t},c_{t},p_{t}),
(3)
where
p
t
p_{t}
is the latest feedback for the active goal and is empty when no such judgment is available. The action interface supports forward movement, left and right turns, and stopping. A single interaction may execute a short sequence of movements before returning to visual assessment.
The resulting observation and execution record provide evidence for the next verification step and subsequent goal updates. The local goal can thus remain stable across several interactions while actions adapt to new observations and progress feedback.
3.5
Memory Agent: Progress-Aware Multimodal Compression
To reduce repeated processing of completed interactions, the Memory Agent compresses historical context at
verified goal-completion boundaries
. Let
b
b
denote a step at which goal completion is verified, and let
H
b
H_{b}
contain the multimodal interaction history accumulated since the previous compression boundary. The agent updates the existing memory
m
−
m^{-}
as
m
+
=
ℳ
⁡
(
x
,
m
−
,
H
b
,
g
k
,
q
k
,
p
b
)
,
m^{+}=\mathcal{M}(x,m^{-},H_{b},g_{k},q_{k},p_{b}),
(4)
where
g
k
g_{k}
is the completed goal,
p
b
p_{b}
is its verification feedback, and
m
+
m^{+}
is the updated memory. The update consolidates the completed stage with earlier navigation history into three components: a summary of previously executed goals that records the traversed route, encountered landmarks, and their spatial relations; the associated verification outcomes; and a visual keyframe from each verification point. Together, these components retain a compact record of navigation progress and its observational evidence to support subsequent goal generation, execution, and verification.
After compression, the updated memory replaces the detailed completed segment in the shared context. Subsequent decisions use this memory alongside the original instruction, current observation, and recent interactions. Evidence for the active goal and unfinished task state remains available.
Appendix
C
formalizes the agent state transitions, verification-driven routing, and history replacement, with the complete interaction loop in Algorithm
1
.
