# ProCompNav: Proactive Instance Navigation with Comparative Judgment for Ambiguous User Queries

paper_id: arxiv:2605.06223
tier: H
source_used: html_arxiv
warning: none

## Intro

LLM-based agents support human-agent collaboration on digital tasks by clarifying user intent when requests are incomplete or ambiguous
[
25
,
28
,
21
]
.
This challenge also arises in agentic robotics, where human requests may leave task goals or preferences unspecified, requiring robots to ask follow-up questions as they plan and act
[
10
,
20
]
.
In human-robot interaction, clarification should help robots accomplish the intended task while limiting user effort.
For example, “Find the cabinet” gives a robot an object category to search for, but several cabinets may fit the request even when the user has a particular one in mind.
What needs to be clarified can then depend on the objects the robot encounters.
We focus on interactive instance navigation
[
23
]
, aiming to identify and reach the intended instance through proactive clarification while keeping user burden low.
Table 1:
Comparison of three disambiguation strategies on CoIN-Bench. We report Success Rate (SR), average total Response Length (RL) per episode, and average Number of Questions (NQ) over episodes with user interaction.
Decision Strategy
Stage
Val Seen
Val Seen Synonyms
Val Unseen
Pool
Compare
SR
↑
\uparrow
RL
↓
\downarrow
NQ
↓
\downarrow
SR
↑
\uparrow
RL
↓
\downarrow
NQ
↓
\downarrow
SR
↑
\uparrow
RL
↓
\downarrow
NQ
↓
\downarrow
(a) Independent Matching
[
23
]
✗
✗
10.5
109.5
1.2
15.3
129.2
1.2
8.9
122.8
1.3
(b) Pooled Independent Matching
✓
✗
17.5
460.2
4.1
22.0
519.2
4.3
13.3
467.7
4.0
(c) Comparative Judgment (Ours)
✓
✓
23.7
4.2
2.2
28.1
4.3
2.2
17.0
4.2
2.3
Figure 1:
Three strategies for instance navigation under an ambiguous user query. (a)
Independent Matching
[
23
]
evaluates each candidate independently. (b)
Pooled Independent Matching
collects multiple candidates, accumulates user responses about each candidate, and applies independent matching. (c)
Comparative Judgment
(Ours) constructs a candidate pool and asks discriminative binary questions based on candidate contrasts.
One approach to identifying the intended instance is
independent matching
, in which the agent asks the user open-ended questions about attributes of each detected candidate (e.g., color) and scores candidates based on the accumulated responses (e.g., blue)
[
23
]
. However, this can lead to premature selection of a distractor sharing many target attributes (
Figure
1
(a)). A natural way to mitigate this is
pooled independent matching
, which collects multiple candidates before making a decision and applies independent matching to each candidate. By accumulating more information, it increases the chance of distinguishing the target from distractors. However, the accumulated information may still be insufficient to distinguish similar distractors, while asking about every candidate substantially increases both the number of questions and the length of user responses (
Figure
1
(b)).
We propose Proactive Instance Navigation with Comparative Judgment (ProCompNav), an interactive instance navigation framework for identifying the user-intended target with robustness to distractors and low user burden.
ProCompNav first constructs a candidate pool, and then disambiguates the target from the pool through Recursive Comparative Judgment (RCJ) (Figure
1
(c)). RCJ iteratively narrows the pool by (i) selecting an attribute (e.g., material) and its value (e.g., metal) that divide the remaining candidates into two groups, (ii) asking the user whether the target has that value, and then (iii) removing candidates inconsistent with the answer.
ProCompNav improves robustness to distractors by asking questions on attribute-value pairs that distinguish candidates even when they share many other attributes.
ProCompNav also reduces user burden in two ways. First, each discriminative question can eliminate multiple candidates with a single answer, reducing the number of questions needed. Second, ProCompNav asks its questions consecutively after collecting candidates, reducing repeated, disruptive interruptions that draw users’ attention back to the agent
[
6
,
2
]
.
We summarize our contributions as follows:
(1) We propose ProCompNav, an interactive instance navigation framework that identifies the user-intended target despite distractors while reducing user burden. We achieve this by our core component, RCJ, which compares candidates, makes discriminative binary questions, and removes candidates inconsistent with user answers.
(2) We evaluate ProCompNav on navigation benchmarks and in two human studies.
On interactive CoIN-Bench, ProCompNav improves success rate while reducing response length.
It also achieves the highest success rate among evaluated methods on the non-interactive TextNav benchmark.
In our human studies, participants preferred ProCompNav’s binary questions to open-ended questions and its batched delivery to interleaved interaction (
Appendix
R
).
ProCompNav shows how agentic robots can use their own observations to guide dialogue, helping people clarify their intent with brief answers.

## Method

We study an interactive instance navigation task in an unknown 3D environment, where a robot starts from an arbitrary location and must identify the user-intended target instance
T
∗
T^{*}
. The robot navigates using RGB-D observations with a restricted
30
∘
30^{\circ}
field of view (FOV).
At the beginning of each episode, the robot receives minimal natural language input: an open-vocabulary category-
c
c
(e.g., “cabinet”).
Let
𝒪
c
\mathcal{O}_{c}
denote the set of all instances of category-
c
c
in the environment (unknown to the robot). The target is unique,
T
∗
∈
𝒪
c
T^{*}\in\mathcal{O}_{c}
, and the remaining instances are distractors
𝒟
=
𝒪
c
∖
{
T
∗
}
\mathcal{D}=\mathcal{O}_{c}\setminus\{T^{*}\}
.
Since the category-
c
c
may not uniquely specify an instance,
T
∗
T^{*}
can be indistinguishable from the distractors
𝒟
\mathcal{D}
with minimal information.
To resolve such ambiguities, the robot can engage in a natural language dialogue with the user during navigation, without exchanging any visual information
[
23
]
.
At each timestep, the robot can take four discrete actions:
move_forward
,
turn_left
,
turn_right
, and
stop
, and may optionally ask a free-form natural-language question.
An episode terminates when the robot executes
stop
or the predefined episode horizon is reached.
Success is declared if the robot executes
stop
within distance
r
r
of
T
∗
T^{*}
, within the horizon.
Because distractors
𝒟
\mathcal{D}
and
T
∗
T^{*}
share many attribute-value pairs, (pooled) independent matching
[
23
]
is reliable only when the available target information suffices to distinguish
T
∗
T^{*}
from
𝒟
\mathcal{D}
.
We instead identify
T
∗
T^{*}
through
comparative judgment
: the robot accumulates a candidate pool of category-
c
c
instances and, at each round, prunes it with an attribute-value pair that splits the pool into two non-empty groups, until only
T
∗
T^{*}
remains.
