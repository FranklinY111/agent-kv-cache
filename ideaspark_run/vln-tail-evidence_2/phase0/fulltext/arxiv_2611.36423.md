# Do Navigation VLA Models Ground What They Are Told? An Empirical Audit of Landmark-Vision Alignment in VLN

paper_id: arxiv:2611.36423
tier: H
source_used: html_arxiv
warning: none

## Intro

Instruction:
Turn slight left and move towards
the black chair.
Landmark:
black chair
Correct action ✓
Correct focus ✓
Correct action ✓
Wrong focus ✗
Which edit moves the prediction farther from the
reference action?
Landmark mask or same-shaped mask?
Landmark edit changes more ✓
Both edits change similarly ?
Figure 1
:
Left:
The observation is overlaid with the model’s attention
heatmap, predicted action in red, and reference action in black. Both
predictions are correct, but the right heatmap fails to focus on the landmark.
Right:
We apply per-channel mean edits separately to the landmark
mask in cyan and a same-shaped mask in magenta, then compare how far each
edited prediction moves from the reference action. A larger change under the
landmark edit indicates landmark-specific sensitivity. Similar changes give
an inconclusive comparison.
Vision-and-language navigation (VLN) asks an embodied agent to follow a
natural-language route instruction using a stream of egocentric
observations
[
1
,
23
,
22
]
. Given an
instruction such as
walk past the sofa, turn left at the piano, and stop
beside the round table
, the named landmarks connect successive language
segments to visual evidence along the route. Following the route requires the
agent to understand the instruction and its landmarks, match them
to changing observations, and select actions.
Recent navigation vision-language-action (VLA) models adapt pretrained
vision-language models to generate discrete or continuous actions
[
42
,
35
]
. Standard metrics such as
success rate (SR) and nDTW measure navigation performance
[
1
,
18
]
. Route-level success reflects many
decisions and other factors throughout an episode. We complement these metrics
with local action agreement at fixed, annotated navigation states to relate
visual landmark evidence directly to the current decision. However, an acceptable local action can also
arise from recurring route patterns or language
regularities in the benchmark, without locating or interpreting the named
landmark. Such shortcut-based success does not ensure reliable action selection at decision points where the instructed landmark is needed to distinguish among otherwise plausible actions.
Standard navigation metrics therefore do not characterize landmark-vision
alignment, and prior VLN works have not directly tested
instructed-landmark localization or landmark-specific output sensitivity.
Evaluating this alignment requires a common unit that connects language,
visual evidence, and local behaviour. Navigation also introduces a temporal
requirement because a landmark may be visible now or may have appeared earlier
along the route. We construct
LandMarkVLN
from R2R and RxR. Its 7,228 samples link a navigation
instruction and a landmark phrase naming one physical object with current and historical
observations, temporally aligned masks of the same physical landmark, and local
reference actions.
We audit each model through attribution and intervention.
Attribution-based vision-action (VxA) analysis tests whether visual attribution
localizes the instructed landmark and whether localization is more frequent
for acceptable local actions, assessed against reference actions. Matched
visual intervention measures broad visual responsiveness through full-frame
edits in the selected temporal scope, then compares output changes from
editing the landmark and a same-shaped control region elsewhere to measure
landmark-specific output sensitivity. We also ask whether stronger landmark
attribution accompanies a larger landmark-specific intervention response.
These two views follow existing visual-explanation research
[
30
,
39
,
28
]
.
We apply the audit to eight released navigation VLA models:
OneVLA
[
43
]
,
InternVLA-N1
[
34
]
,
OmniVLA
[
12
]
,
Uni-NaVid
[
41
]
,
FantasyVLN
[
44
]
,
StreamVLN
[
35
]
,
VAMOS
[
5
]
, and
TIC-VLA
[
17
]
.
They span current-only and history-aware visual inputs as well as discrete
and continuous navigation outputs. The VxA analysis supports a positive
association between landmark localization and acceptable actions in two of 60
panels. Full-frame edits produce a positive mean response in all 23 configurations, whereas matched interventions support a larger response to the landmark than to its matched control in only six.
Our contributions are:
•
We introduce
LandMarkVLN
, a 7,228-sample evaluation dataset that links
navigation instructions and singular landmark phrases to current and historical
observations, aligned same-instance masks, and local reference
actions.
•
Our framework reports local action agreement,
landmark localization, and landmark-specific output sensitivity.
•
We evaluate eight released navigation VLA models on the same samples and
show that binary localization rarely tracks acceptable actions, and
landmark-specific sensitivity is supported in only a subset of configurations
.

## Method

Both analyses require a common evaluation unit that connects one named
landmark to local behaviour and visual evidence. We therefore construct each
LandMarkVLN
sample by pairing a navigation instruction and singular landmark
phrase with a current RGB observation, its recent observation history,
temporally aligned masks of the same physical landmark, and a local
expert-action horizon.
We use the continuous-environment releases of R2R and
RxR
[
1
,
23
,
22
]
, restricting RxR to English.
FGR2R and Landmark-RxR provide fine-grained route supervision for
initial filtering and alignment
[
13
,
11
]
.
FGR2R aligns R2R sub-instructions with reference subpaths, while Landmark-RxR
provides aligned sub-instruction-subtrajectory units and route-critical points
and headings for RxR.
From this aligned base, we construct
LandMarkVLN
in three stages.
Text only
selects phrases that can denote one physical
intervention target.
Image-text, current
establishes that this target
is present, unique, and geometrically usable in the current observation.
Image-text, temporal
resolves landmark visibility in every history
frame, requires at least one historical localization, and verifies the
same-instance identity through time. It then yields samples for analysis.
Table
1
summarizes the scale at each stage.
Table 1:
Construction scale by stage. The text-only stage selects singular physical
intervention targets. The current-view stage verifies visible, unique, and
geometrically usable grounding. The temporal stage resolves visibility across
history and verifies the same-instance identity through time. The table reports each stage in its
appropriate unit. Pairing the 118,706 text-selected identities with a few candidate frames each produces the 350,660 candidate-frame pairs used
by the current-view stage.
Stage
Input
Output
Text only
39,356 English instructions, 374,270 route-local mentions
118,706 singular candidate identities
Image-text,
current
350,660 candidate-frame pairs
19,742 current-grounded identities
Image-text,
temporal
19,742 current-grounded identities
7,228
intervention-ready samples
3.1
Text-only selection
The text-only stage screens landmark mentions in the navigation instructions to
retain phrases that can denote one physical object instance and thus serve as
candidate intervention targets. It relies exclusively on the instruction text,
without consulting RGB observations. The rules below exclude phrases that
do not identify one physical object.
Object instance rather than region or surface.
The round table
is retained, whereas
the kitchen
,
the left side of the room
, and
the floor
are rejected. These
phrases describe regions or surfaces rather than localized objects.
One resolvable object instance.
A candidate phrase must resolve from the instruction text to exactly one
physical object instance, and it can fail this requirement in three ways.
First, an instruction such as
Walk past the chair or the table and enter
the hallway
leaves two alternative referents, i.e.,
the chair or the table
. Second,
the chair
is rejected when multiple chair mentions in the
instruction remain possible referents and no linguistic cue selects one. Third,
explicit counts and plurals, such as
two lamps
and
the chairs
,
denote multiple instances and are rejected.
Represented versus representing object.
For example, in
Walk past the picture of a boat and turn left
, the
physical scene object is the picture, not the depicted boat. The referent is
therefore assigned to
the picture
, since the depicted boat has no
corresponding 3-D scene instance to mask.
3.2
Current-View Landmark Grounding
The text stage yields a route-local sub-instruction and a singular landmark
phrase, but not its visual evidence. The goal here is to determine whether the
landmark is visible and uniquely identifiable in the corresponding current RGB
observation and, if so, to obtain its landmark mask.
We construct masks through candidate generation, semantic verification, and geometric
verification.
Candidate generation.
SAM3
[
4
]
is a text-prompted
segmenter that produces open-vocabulary masks conditioned on the landmark
phrase. In parallel, YOLOE
[
33
]
is an open-vocabulary detector and segmenter that we run with a fixed,
prompt-free vocabulary, so that its object inventory is independent of the
target phrase. For
the black chair
, SAM3 may propose a chair-shaped
mask while YOLOE independently lists the visible objects. Their outputs
form the candidate set passed to semantic verification.
Semantic verification.
We then combine the YOLOE inventory with
Florence-2
[
37
]
, a vision-language model used for
prompt-free object detection and region description, and
Qwen2.5-VL
[
3
]
, a multimodal language model used to assess
target presence and enumerate visible objects. For the same black-chair
example, Florence-2 describes the proposed region as
a chair and Qwen2.5-VL reports one visible black chair. This allows the same
SAM3 candidate to proceed. A candidate is rejected when the target is
unsupported or its correspondence is ambiguous.
Geometric verification.
Semantic survivors are finally checked using
GroundingDINO
[
24
]
and
OWLv2
[
26
]
, two text-conditioned open-vocabulary
detectors that independently localize the landmark with bounding boxes.
SAM2.1
[
27
]
, a
class-agnostic promptable segmenter, converts these boxes into masks. The
resulting masks must identify the same object as the SAM3 proposal. Otherwise,
the candidate is rejected. The corroborated SAM3 proposal becomes the final
landmark mask.
Visual uniqueness.
If a frame contains several chairs and the phrase does not determine which
one is route-relevant, the pair is rejected. A chair is retained only when one
individual can be isolated in the current frame.
3.3
Temporal Landmark Verification
Current-view grounding establishes that a landmark is visible at the decision
frame, but some history-based models also require reliable evidence about
its earlier visibility and identity. These baselines use four
history observations in addition to the current observation, so each
candidate must provide a complete five-observation sequence. Of the 19,742
current-grounded identities, 17,813 satisfy this requirement.
We reuse the current-view grounding models to assess each history frame. A
frame is
resolved
when their evidence either yields a reliable landmark
localization or consistently indicates that the landmark is not visible.
Otherwise, it is
unresolved
. We retain only sequences in which all
four history frames are
resolved
and the landmark is localized in at
least one of them. For localized frames, GroundingDINO and OWLv2 independently produce
phrase-conditioned boxes, which SAM2.1 converts into masks. Inconsistent
localizations are rejected. SAM2.1 is then initialized with the verified
current-frame mask and run backward through the history to reject identity
switches between similar objects. We conducted a human audit of 100 samples.
Table 2:
Native action spaces of the evaluated models.
Discrete outputs are
FORWARD
,
LEFT
,
RIGHT
,
or
STOP
. Turns use
30
∘
30^{\circ}
for Uni-NaVid and FantasyVLN and
15
∘
15^{\circ}
for the other discrete models.
For
continuous
outputs,
N
×
D
N\!\times\!D
denotes
N
N
waypoints of dimension
D
D
.
Model
Venue / year
Action type and horizon
Uni-NaVid
[
41
]
RSS 2025
Discrete,
≤
4
\leq 4
steps
VAMOS
[
5
]
arXiv 2025
Continuous,
×
2
5\!\times\!2
waypoints
OmniVLA
[
12
]
ICRA 2026
Continuous,
×
4
8\!\times\!4
waypoints
StreamVLN
[
35
]
ICRA 2026
Discrete,
4
4
steps
InternVLA-N1
[
34
]
ICLR 2026
Discrete,
≤
4
\leq 4
steps. Continuous,
×
2
33\!\times\!2
waypoints
FantasyVLN
[
44
]
CVPR 2026
Discrete,
≤
5
\leq 5
steps
TIC-VLA
[
17
]
ICML 2026
Continuous,
×
2
30\!\times\!2
waypoints
OneVLA
[
43
]
arXiv 2026
Discrete,
5
5
steps
Figure 2
:
Operational examples of
A
A
and
V
V
. Panels (a,b) show two discrete
action-diagnostic outcomes, and panels (c,d) show the two visual-localization
outcomes. Dashed black trajectories are expert references, colored trajectories
are model predictions, and E/P list the corresponding actions. Cyan outlines
mark target landmarks. Heatmap intensity is normalized within each panel.
