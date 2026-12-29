# LifelongCrossNav: Persistent 3D Semantic Memory for Cross-Floor Multi-Object Navigation

paper_id: semanticscholar:a613e0dc7b77ffd5efe954f7b23f81214601375e
tier: T2
source_used: html_arxiv
warning: none

## Intro

Object-Goal Navigation (ObjectNav) requires an embodied
agent to explore an unseen environment and navigate to an
instance of a specified object category. Recent advances in
open-vocabulary perception, semantic mapping, and
frontier-based exploration have substantially improved target
search in unseen scenes
(
Duan et al., 2022
;
Sun et al., 2025
;
Liu et al., 2025
)
. However, most existing studies
remain centered on single-object navigation in planar or
single-floor environments, whereas real indoor agents may
need to search for multiple objects in sequence and
move between floors, as illustrated in Fig.
1
.
Figure 1.
Conceptual illustration of sequential multi-object ObjectNav
in a multi-floor environment. The agent navigates from Start to Goal 1 (
TV
), Goal 2 (
bed
), and Goal 3 (
toilet
) in order. The colored trajectories denote consecutive object-goal subtasks, including cross-floor traversal through the staircase.
Conceptual multi-floor indoor environment containing an agent
start position and three sequential object goals: a television,
a bed, and a toilet. Colored trajectories illustrate consecutive
navigation subtasks, including traversal through a staircase.
Existing research largely addresses these requirements
separately. Cross-floor methods model stairs, floor
transitions, or floor-level reasoning, but generally consider
only one object goal
(
Gong et al., 2026
;
Zheng et al., 2026
)
. Multi-object
navigation instead retains environmental information across
a sequence of object goals
(
Wani et al., 2020
;
Busch et al., 2025
)
. In this setting, the
agent receives only the current object goal, and the next one
is revealed after the current object-goal subtask is completed.
Following prior lifelong embodied-navigation settings
(
Khanna et al., 2024
)
, we use
lifelong
to denote
persistent operation across sequential object-goal queries in
the same environment: the scene and accumulated memory are
retained as new goals are issued. This setting concerns
cross-goal memory reuse.
Nevertheless, existing multi-object methods primarily rely on
planar representations or avoid goal sequences that require
stair traversal. Planar maps may collapse vertically
overlapping spaces, while single-object cross-floor methods
need not preserve queryable semantic observations for future
object goals. A unified solution must therefore support both
vertical traversability and persistent semantic memory.
To address this gap, we present
LifelongCrossNav
, a framework for sequential
multi-object ObjectNav in unknown multi-floor indoor
environments. It maintains a shared sparse 3D voxel
representation that combines support-aware geometry with
goal-independent vision-language features. The stored
features can be re-queried when a new object goal is issued,
while a unified navigation policy coordinates same-floor
exploration, stair traversal, semantic retrieval, and final
target-object approach through mode-aware 3D planning.
We further introduce
HM3D-MFMON
, a benchmark for
sequential multi-object navigation in multi-floor HM3D
scenes. To handle multiple valid target object instances and
agent-dependent subtask starting positions, we adopt a
post-hoc stage-wise shortest-path protocol and conditional
metrics that evaluate agents reaching each successive
object-goal subtask.
Our contributions are threefold:
•
We introduce HM3D-MFMON, comprising 927
three-goal episodes from 36 multi-floor HM3D scenes,
including 288 Cross-Floor-Required episodes, together
with a post-hoc evaluation protocol for multi-instance
sequential navigation.
•
We propose LifelongCrossNav, which unifies
support-aware 3D voxel mapping, persistent
vision-language memory, stair-aware navigation, and
historical semantic retrieval in a closed-loop system.
•
Experiments demonstrate improved multi-object and
cross-floor navigation over a persistent planar semantic memory baseline.
A cross-target memory ablation further demonstrates
that persistent memory reuse improves navigation efficiency
across sequential object goals.

## Method

Task Formulation
Each episode is defined by an ordered sequence of
K
K
object
goals
(
g
1
,
…
,
g
K
)
(g_{1},\ldots,g_{K})
. Following sequential multi-object
navigation, the agent receives only the current object goal
g
k
g_{k}
; the next object goal
g
k
+
1
g_{k+1}
is revealed and
activated only after the current object-goal subtask has been
successfully completed
(
Wani et al., 2020
)
.
At each time step
t
t
, the agent receives an egocentric RGB
observation
I
t
I_{t}
, a depth observation
D
t
D_{t}
, the 6-DoF
camera pose
T
t
T_{t}
, and the current object goal
g
k
g_{k}
. The
discrete action space contains
MoveForward
,
TurnLeft
,
TurnRight
,
LookUp
,
LookDown
, and
Stop
.
MoveForward
advances the agent by
0.25
0.25
m, while turning and camera
pitch actions change the corresponding orientation by
30
∘
30^{\circ}
. A subtask is successful when the agent issues
Stop
within the success threshold of a valid target
object instance.
Within an episode, LifelongCrossNav retains the 3D geometric
map, stair states, and goal-independent vision-language voxel
features across object goals. When a new object goal is
issued, its text embedding and query-conditioned similarity
field are recomputed, while the POIs, navigation path, and
goal-verification states associated with the previous object
goal are reinitialized. An overview of LifelongCrossNav is
shown in Fig.
2
.
Figure 2.
Overview of LifelongCrossNav. Given RGB-D observations,
the agent pose, and the current goal text, the system jointly
updates a support-aware 3D voxel map and persistent 3D
semantic memory. The geometric branch constructs multi-floor
traversability from observed surfaces, ray-cast free space,
and semantic-geometric stair evidence, while the semantic
branch lifts and fuses goal-independent vision-language
features into 3D surface voxels. The unified navigation policy
selects among Basic Frontiers, Stair Frontiers, History POIs,
and Live POIs and performs mode-aware 3D planning for basic
exploration, stair exploration, POI navigation, and final
object approach. After the current object goal is completed,
the accumulated environmental memory is retained and the next
object goal is activated.
Overview of LifelongCrossNav. RGB-D observations, camera
pose, and goal text are processed by support-aware 3D voxel
mapping and persistent semantic-memory branches. Their outputs
are used by a unified navigation policy for frontier exploration,
stair traversal, semantic-POI navigation, and final target approach.
Support-Aware 3D Voxel Mapping
LifelongCrossNav represents the environment using a sparse
3D voxel map. In contrast to planar projection, this
representation preserves height and distinguishes vertically
overlapping rooms, corridors, landings, and staircases.
Inspired by traversability-aware ray-casting approaches
(
Zheng et al., 2026
)
, the map combines RGB-D
geometry, vertical support relationships, and stair-semantic
evidence to represent executable connections across floors.
RGB-D Projection and Sparse Voxelization.
Valid depth pixels are back-projected into the camera
coordinate system, transformed into the world frame using
the 6-DoF camera pose, and quantized into sparse voxels.
Depth-ray endpoints provide observed surface evidence,
whereas intermediate ray locations provide free-space
evidence. Only observed voxels and locally inferred
navigation states are stored, allowing the map to grow
incrementally with the explored space.
Support-Aware Voxel Types.
The navigation map abstracts the observed space into four
functional voxel types:
Occupied
,
Traversable
,
Stair
, and
Unsupported
. Occupied voxels
represent observed surfaces, including walls, furniture,
floors, and stair candidates that have not yet been confirmed.
For each ray-observed free-space voxel, the system searches
downward within a local vertical range. Free space with
reliable support is classified as Traversable, whereas free
space without observed support is classified as Unsupported
and provides geometric evidence for potential downward
transitions.
Stair voxels represent stair surfaces confirmed jointly by
semantic and geometric observations. SegFormer-B2
(
Xie et al., 2021
)
extracts a pixel-level stair mask,
which is lifted into 3D using depth and camera pose and
verified through local height variation, step trends, spatial
continuity, and support relationships. Stair voxels are updated
only after the system enters
Stair Explore
, where they
form an explicit traversable connection between floors.
Persistent 3D Semantic Memory
LifelongCrossNav stores goal-independent vision-language features
in the same sparse 3D coordinate system and re-queries them
whenever the active object goal changes.
Dense Vision-Language Feature Encoding.
We adopt SED-based dense vision-language encoding
(
Xie et al., 2024
)
. Given the current RGB observation, the
encoder produces a
24
×
24
×
768
24\times 24\times 768
spatial feature
map aligned with the CLIP text-embedding space. The feature
map is bilinearly upsampled to the depth resolution, and each
valid depth pixel is associated with a local-contextual visual
feature.
Feature Lifting and Cumulative Fusion.
Pixel features are lifted to the 3D surface voxels reached by
their corresponding depth rays. Features are assigned only
to observed surfaces and are not propagated through
free-space voxels. When multiple pixels in the same frame
are quantized into voxel
𝐯
\mathbf{v}
, their features are
aggregated using observation-quality weights:
(1)
𝐟
¯
𝐯
(
t
)
=
∑
p
∈
𝒫
𝐯
q
p
​
𝐟
p
∑
p
∈
𝒫
𝐯
q
p
+
ϵ
,
\bar{\mathbf{f}}_{\mathbf{v}}^{(t)}=\frac{\sum_{p\in\mathcal{P}_{\mathbf{v}}}q_{p}\mathbf{f}_{p}}{\sum_{p\in\mathcal{P}_{\mathbf{v}}}q_{p}+\epsilon},
where
𝒫
𝐯
\mathcal{P}_{\mathbf{v}}
is the set of pixels assigned
to voxel
𝐯
\mathbf{v}
,
𝐟
p
\mathbf{f}_{p}
is the corresponding
visual feature, and
q
p
q_{p}
reflects the observation quality.
Let
𝐅
𝐯
(
t
−
1
)
\mathbf{F}_{\mathbf{v}}^{(t-1)}
and
C
𝐯
(
t
−
1
)
C_{\mathbf{v}}^{(t-1)}
denote the stored feature and
accumulated confidence, and let
c
𝐯
(
t
)
c_{\mathbf{v}}^{(t)}
denote
the confidence of the current per-frame observation.
Multi-view observations are fused using a cumulative weighted
average:
(2)
𝐅
𝐯
(
t
)
\displaystyle\mathbf{F}_{\mathbf{v}}^{(t)}
=
C
𝐯
(
t
−
1
)
​
𝐅
𝐯
(
t
−
1
)
+
c
𝐯
(
t
)
​
𝐟
¯
𝐯
(
t
)
C
𝐯
(
t
−
1
)
+
c
𝐯
(
t
)
,
\displaystyle=\frac{C_{\mathbf{v}}^{(t-1)}\mathbf{F}_{\mathbf{v}}^{(t-1)}+c_{\mathbf{v}}^{(t)}\bar{\mathbf{f}}_{\mathbf{v}}^{(t)}}{C_{\mathbf{v}}^{(t-1)}+c_{\mathbf{v}}^{(t)}},
C
𝐯
(
t
)
\displaystyle C_{\mathbf{v}}^{(t)}
=
C
𝐯
(
t
−
1
)
+
c
𝐯
(
t
)
.
\displaystyle=C_{\mathbf{v}}^{(t-1)}+c_{\mathbf{v}}^{(t)}.
Query-Conditioned 3D Retrieval.
When an object goal is activated, its text embedding is
compared with the stored surface-voxel features using cosine
similarity. The resulting responses form a query-conditioned
3D similarity field without rebuilding the geometric or
semantic map. High-response historical regions are grouped
using 3D neighborhood clustering, after which the Top-
K
K
candidates are retained as History POIs and assigned nearby
reachable navigation positions.
Unified Navigation Policy
The unified policy selects navigation targets from Basic
Frontiers, Stair Frontiers, History POIs, and Live POIs.
These candidates support three navigation modes:
Basic Explore
,
Stair Explore
, and
POI Navigation
.
Candidate Navigation Points.
Basic Frontiers denote the three planar candidate types used
during ordinary exploration, as shown in Fig.
3
. Traversable Frontiers are formed
at boundaries between Traversable voxels and unknown space.
Descend Frontiers are extracted near boundaries between
Traversable and Unsupported voxels and indicate potential
downward transitions. Ascent Frontiers are generated from
stair-semantic evidence, RGB-D step geometry, and
multi-frame consistency, with their navigation positions
remaining on the current exploration plane near a potential
ascending entrance.
Figure 3.
Basic Frontier types and their default priority:
① Traversable, ② Descend, and
③ Ascent. The dashed staircase denotes
unexplored cross-floor structure.
Schematic illustration of three exploration-frontier types:
traversable frontiers toward unknown same-floor space,
descend frontiers near unsupported regions, and ascent
frontiers near candidate stair entrances.
Stair Frontiers are direction-aware advancing boundaries
extracted from the currently confirmed stair-voxel cluster.
Their heights change with the observed staircase, allowing
the agent to continue exploring upward or downward within
the stair structure.
History POIs are obtained by querying the persistent
vision-language voxel memory with the current goal text,
thereby supporting semantic retrieval beyond a fixed detector
label set. Live POIs are generated through a configurable
target-detection interface. We employ
D-FINE
(
Peng et al., 2025
)
for the six HM3D
ObjectNav target categories, which are covered by
MS-COCO, and can switch to YOLO-World
(
Cheng et al., 2024
)
for queries outside this category
set. MobileSAM
(
Zhang et al., 2023
)
extracts the detected-object mask, while
depth and pose recover its 3D location.
Hierarchical Mode Switching and 3D Planning.
Reliable current target evidence and reachable POIs are
prioritized over unexplored geometric candidates. When no
valid semantic candidate is available, Basic Explore first
visits Traversable Frontiers on the current floor. Descend and
Ascent Frontiers are considered only after no reachable
ordinary frontier remains. Once a stair entrance has been
verified, the policy activates Stair Explore and follows
Stair Frontiers until a new landing is reached. An active stair
session retains control so that stair traversal is not
interrupted by ordinary frontiers or unrelated semantic
candidates.
All modes use a common 3D A* planner but differ in
admissible voxel types and graph connectivity. Basic Explore
uses a strict 26-neighbor graph over the current traversable
region. POI Navigation uses the regular graph together with
previously established stair connectivity when the selected
POI lies on another floor. Stair Explore admits confirmed
Stair voxels and expands the endpoint neighborhood within a
fixed physical radius to connect staircase observations that
may be sparse in the voxel map.
Final Target-Object Approach and Verification.
Once stable target-object evidence is obtained, the detected
mask is projected into 3D and a nearby safe observation
position is selected. During the approach, the system updates
the detection and verifies the target object using detection
confidence, mask quality, visibility, viewing direction,
3D distance, and SED similarity.
The final SED check requires the mean of the top 20%
text–region similarities within the object mask to reach
0.15. Rejected candidates are temporarily suppressed,
and the agent resumes navigation.
Reaching either a History POI or a Live POI
does not by itself complete the subtask; a current
target-object observation must still pass the verification
criteria. After successful verification, the next object goal
is activated while the geometric map, stair structure, and
goal-independent semantic memory are retained. If
verification fails, the system returns to candidate selection
and continues exploration.
