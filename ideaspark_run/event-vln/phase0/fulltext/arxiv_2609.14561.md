# GLAM: Training a latent world model over global spatiotemporal memory for active exploration and navigation

paper_id: arxiv:2609.14561
tier: H
source_used: html_arxiv
warning: none

## Intro

Object-goal navigation requires an embodied agent to find an instance of a specified object category in an unfamiliar environment from partial egocentric observations. The target may initially be unobserved or leave the field of view as the agent moves, making navigation depend on both accumulated spatial knowledge and decisions about where to explore next. Semantic exploration methods demonstrate the value of explicit maps, object-related priors, and map-grounded subgoal selection
(
Chaplot et al., 2020a
;
Ramakrishnan et al., 2022
;
Yokoyama et al., 2024
)
. These advances motivate a predictive use of memory: beyond retrieving what has already been observed, an agent should anticipate the evolution of observed spatial memory associated with further goal-directed motion.
Latent world models offer a representation-level approach to this problem. Joint-embedding prediction and pretrained-feature dynamics show that future states can be modeled without making pixel reconstruction the primary learning objective
(
Assran et al., 2023
;
Zhou et al., 2025
)
. More broadly, predictive spatial representations have long been linked to flexible navigation and planning in cognitive-map accounts
(
Stachenfeld et al., 2017
;
Pfeiffer & Foster, 2013
;
Behrens et al., 2018
)
. These developments motivate a concrete question for object-goal navigation:
how can future spatial-memory prediction and goal-directed waypoint planning be learned jointly from a persistent, spatially indexed map?
We present
GLaM
, a goal-conditioned latent world model that jointly predicts future map representations and robot-centric waypoint latents from global spatiotemporal memory. Here, global memory refers to an online representation of the explored environment rather than a complete or pre-built scene map. Given historical map tokens, a navigation goal, and the current robot pose, a shared backbone processes visual and waypoint queries in a single forward pass. The map branch predicts future visual-semantic map features, while the waypoint branch predicts a latent navigation plan. This formulation places spatial prediction and waypoint supervision in a common learning framework without requiring future RGB reconstruction.
The design is functionally motivated by cognitive-map accounts that connect structured spatial memory with prospective navigation
(
Stachenfeld et al., 2017
;
Pfeiffer & Foster, 2013
)
. As illustrated in Figure
1
, we use persistent spatial representation and memory-based prediction as computational design principles rather than claiming a direct implementation of biological neural circuits. At the system level, we integrate
GLaM
into
GLaM Nav
, which combines online mapping, goal-conditioned memory retrieval, observation-based target verification, and geometric motion control. Predicted representations provide prospective context, whereas real observations remain the source of memory updates and target verification.
Training uses expert-controlled ObjectNav trajectories collected in Habitat over HM3D scene assets
(
Savva et al., 2019
;
Yadav et al., 2023a
)
. We construct temporally aligned samples containing historical map tokens, future map targets, and expert waypoints at multiple prediction intervals. A waypoint encoder–decoder is pretrained through reconstruction and then frozen, providing a latent supervision space and a corresponding decoding interface. The world model is trained with masked regression objectives for future-map features and waypoint latents. Its predictions therefore concern future observations and plans represented in the expert data, rather than unrestricted counterfactual outcomes for arbitrary action sequences.
We evaluate the resulting navigation system against a reproduced BSC-Nav baseline
(
Ruan et al., 2026
)
on the same HM3D-ObjectNav evaluation subset. As reported in Table
1
,
GLaM Nav
increases success rate from 78.50% to 86.89% and SPL from 47.70% to 48.35%. We also provide qualitative real-world demonstrations of online exploration, goal navigation, and reuse of previously acquired spatial memory. These experiments assess the navigation performance of the integrated system and the feasibility of reusing its spatial memory with real sensing and motion.
Our contributions are threefold: (i) a map-grounded latent model that jointly predicts future spatial-memory features and goal-conditioned waypoint latents; (ii) a training formulation combining multi-timescale trajectory supervision with a pretrained waypoint-latent interface; and (iii) an integrated navigation system evaluated through a matched-episode simulation comparison and qualitative real-world demonstrations.

## Method

Figure 2:
Overview of the
GLaM Nav
architecture for active exploration and object-goal navigation. The system closes the loop among sensory encoding, mapping, memory retrieval, structured spatiotemporal memory,
GLaM
-based latent prediction, and action execution. Real RGB-D observations update memory, while the learned predictive module supplies future map tokens and latent plans that guide navigation decisions.
Figure
2
illustrates the overall organization of
GLaM Nav
. At the system level,
GLaM Nav
integrates four interacting parts: perception and retrieval, structured spatiotemporal memory, the
GLaM
predictive module, and a planning-and-control layer that grounds latent predictions into executable motion. Throughout the paper,
GLaM
refers to the learned latent world model, whereas
GLaM Nav
refers to the complete navigation system built around that model.
The
Perception, Retrieval, and Goal Verification
module is responsible for perceptual encoding, working-memory querying, and target verification. It receives RGB-D observations, the agent pose, and the motion state, and converts them into semantically useful latent features. These features are projected into the global map structure used by the rest of the system. The same module also retrieves goal-relevant map context and decides whether the target has already been verified in current observation or memory. If verified, the system navigates directly toward the retrieved location. Otherwise, it triggers predictive exploration and planning.
The
Spatiotemporal Memory Module
is responsible for memory construction, storage, updating, and retrieval. Selected latent visual features, depth-projected coordinates, instance information, and robot poses are organized into a sparse spatial memory that combines landmark memory with graph-voxel memory. During memory updating, the system compares new observations with existing memory and decides whether the corresponding units should be added, fused, or refreshed. During retrieval, semantic information together with its associated latent features is used to identify the most relevant candidate navigation locations from the current memory.
The
GLaM
backbone
is the predictive core of
GLaM Nav
. It takes historical map tokens, the navigation goal, and the current robot pose as input and predicts future map representations together with latent waypoint plans. The model does not reconstruct future RGB frames. Instead, following the latent-space learning logic of the original Cog-WM design, it predicts high-level latent map representations and uses those predictions to support planning. In this formulation,
GLaM
jointly learns two outputs: future spatial-memory prediction and goal-conditioned waypoint-latent prediction. The first output estimates how global memory is expected to evolve over future horizons. The second output represents navigation plans in a robot-centric latent space that can later be decoded into waypoint increments.
The
Planning Expert
receives retrieved map context and the future map and waypoint predictions produced by
GLaM
. It proposes or grounds a feasible subgoal in the current observed map and sends executable commands to the low-level controller. This preserves a clear boundary between latent prediction and physical control:
GLaM
predicts future map structure and navigation intent, while the rest of
GLaM Nav
remains responsible for geometric execution, reachability checking, and collision-aware motion.
The full navigation loop is as follows.
GLaM Nav
first surveys its surroundings and updates the online map. It then retrieves relevant regions from landmark memory and graph-voxel memory based on the goal. If the goal has already been verified, the system navigates directly to that location. Otherwise, it uses
GLaM
to predict future map context and waypoint latents from the current memory state, decodes the waypoint plan, and executes the selected motion branch. After execution, the system updates memory with real observations only, verifies the goal again, and repeats the exploration–retrieval cycle until success or termination.
