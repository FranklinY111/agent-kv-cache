# From Reactive to Map-Based AI: Tuned Local LLMs for Semantic Zone Inference in Object-Goal Navigation

paper_id: semanticscholar:7d908794a772643985e0bb5adbb73e6e06aeb47e
tier: T2
source_used: html_arxiv
warning: none

## Intro

I-A
Motivation
In recent years, Object-Goal Navigation (ObjectNav) has emerged as a fundamental challenge in service robotics, requiring an agent to locate and navigate to a target object category within an unknown indoor environment
[
1
]
. Efficient exploration in such settings is inherently difficult due to the lack of prior spatial knowledge and the infinite search space. Traditionally, these tasks have been addressed using geometric exploration strategies, such as frontier exploration
[
2
]
, or deep reinforcement learning (DRL) methods
[
3
]
.
Fig. 1:
Concept of the proposed memory-driven planning. Compared to (a) traditional observation-driven planning, which often results in myopic and redundant behaviors due to the lack of spatial memory, our approach transitions toward (b) map-conditioned planning. By integrating a hybrid semantic map with LLM-based reasoning, the agent achieves (c) efficient object-goal navigation through spatially-grounded decision-making and systematic exploration.
However, these approaches often lack semantic “commonsense”—the ability to predict, for instance, that a “kettle” is more likely to be found in a “zone” containing a “stove”
[
4
]
. In our framework, such a location is described not by architectural room labels, but by the aggregate set of observed objects, which serves as a powerful cue for identifying target-related contexts.
The integration of Large Language Models (LLMs) has introduced powerful zero-shot reasoning capabilities to robotics
[
5
]
. Yet, as illustrated in Fig.
1
, most existing LLM-based navigation agents rely on a ”reactive” paradigm, where actions are generated sequentially based only on current observations
[
6
]
. This often leads to sub-optimal, myopic behaviors, such as repetitive visits to the same area and a lack of systematic coverage. To address these limitations, this study proposes a transition from reactive AI to “Map-Based AI,” which externalizes exploration history and spatial structure into a hybrid map to ensure both semantic efficiency and exploration completeness
[
7
]
.
I-B
Problem Statement
Classical geometric-based exploration focuses on maximizing map coverage by targeting frontiers (boundaries between known and unknown space)
[
8
]
. While effective for mapping, these methods are “semantic-blind” and may exhaustively search irrelevant zones, leading to excessive path lengths
[
9
]
. Conversely, while LLMs provide semantic guidance, without an explicit spatial memory (map), they struggle with long-term consistency
[
10
]
. The fundamental problem lies in the lack of a framework that seamlessly integrates high-level semantic reasoning with low-level metric and topological representations of the environment, where locations are defined and distinguished by their functional object clusters
[
11
]
.
I-C
Contribution
To bridge the gap between reactive reasoning and systematic mapping, this paper makes the following contributions:
1.
LLM-based Semantic Zone Inference:
We propose a method to infer semantic zone categories and target existence probabilities by verbalizing observed object sets using a fine-tuned Llama-2 model via Low-Rank Adaptation (LoRA)
[
12
]
. We introduce the concept of a “zone” as a spatial unit described by its constituent objects, which provides a more robust cue for ObjectNav than traditional room labels.
2.
Hybrid Topological-Grid Mapping:
We implement a dual-layer mapping system that manages space as a graph of nodes (zones) and edges (transitions), allowing the robot to perform high-level planning over semantic contexts rather than just geometric coordinates
[
13
]
.
3.
Empirical Validation in AI2-THOR:
We demonstrate through extensive simulations that our map-based approach significantly outperforms traditional frontier exploration and reactive LLM baselines in terms of Success weighted by Path Length (SPL)
[
14
]
.

## Method

III-A
System Overview
The proposed framework is designed to transition from a reactive “observation-to-action” paradigm to a structured “map-based reasoning” paradigm
[
5
]
. The system architecture, illustrated in Fig.
2
, follows a decoupled design consisting of two primary modules: the
Decision-Making Module
(DMM) and the
Environment Interaction Module
(EIM)
[
26
]
.
The EIM handles low-level tasks, including controlling the agent within the AI2-THOR simulator
[
18
]
, performing 360-degree panoramic scans, and pre-processing visual data into semantic labels
[
27
]
. In contrast, the DMM manages high-level cognitive tasks, such as maintaining the hybrid topological-grid map
[
13
]
, performing LLM-based semantic zone inference
[
12
]
, and executing global path planning via the A* algorithm
[
28
]
and TSP-based optimization
[
29
]
. This asynchronous communication via a file-based Inter-Process Communication (IPC) ensures that the high-latency LLM inference does not bottleneck the real-time perception and control loop
[
21
]
.
III-B
Perception Layer
The perception layer transforms raw RGB-D observations into structured semantic information required for mapping and reasoning. This involves semantic correlation analysis and spatial noise filtering.
III-B
1
Semantic Scoring via SBERT
To evaluate the relevance of observed objects to the search target, we utilize Sentence-BERT (SBERT) to compute semantic embeddings. Let
w
t
​
a
​
r
​
g
​
e
​
t
w_{target}
be the embedding of the target object category and
w
o
​
b
​
s
w_{obs}
be the embedding of a detected object label. The semantic similarity score
S
S
is defined as the cosine similarity:
S
⁡
(
w
t
​
a
​
r
​
g
​
e
​
t
,
w
o
​
b
​
s
)
=
w
t
​
a
​
r
​
g
​
e
​
t
⋅
w
o
​
b
​
s
|
w
t
​
a
​
r
​
g
​
e
​
t
|
​
|
w
o
​
b
​
s
|
S(w_{target},w_{obs})=\frac{w_{target}\cdot w_{obs}}{|w_{target}||w_{obs}|}
(1)
This allows the agent to prioritize frontiers near objects that are functionally related to the target (e.g., a “stove” when searching for a “kettle”) based on the linguistic commonsense embedded in SBERT.
III-B
2
Spatial and Visual Filtering
To ensure the reliability of the semantic map, we implement a multi-stage filter. A detected object instance
o
i
o_{i}
is only integrated into the map if it satisfies both the visual and spatial constraints:
•
Pixel Constraint:
A
​
r
​
e
​
a
​
(
o
i
)
≥
τ
p
​
i
​
x
​
e
​
l
Area(o_{i})\geq\tau_{pixel}
(e.g., 400 pixels), ensuring the object is large enough for reliable identification.
•
Distance Constraint:
D
​
i
​
s
​
t
​
(
o
i
)
≤
τ
d
​
i
​
s
​
t
Dist(o_{i})\leq\tau_{dist}
(e.g., 1.5 meters), preventing the inclusion of noisy or misaligned detections from distant observations.
Objects that pass these filters are registered in the
Object Manager
with their 3D coordinates and associated zone IDs. In our approach, a zone is defined by the unique set of objects detected within a spatial cluster, rather than by architectural boundaries.
III-C
Reasoning Layer: LLM Integration
The reasoning layer serves as the “cognitive engine” that translates discrete object observations into high-level semantic contexts
[
5
]
.
III-C
1
LoRA-based Fine-tuning
To adapt a general-purpose LLM (Llama-2-7b-chat) to the specific spatial logic of indoor environments, we employ Low-Rank Adaptation (LoRA)
[
12
]
. By fine-tuning on a dataset of object-zone co-occurrence patterns within AI2-THOR
[
18
]
, the model learns to infer the most probable semantic zone category even from sparse visual cues. This domain-specific adaptation minimizes hallucinations and ensures that the inferred semantic priors are grounded in robotic navigation constraints, where a zone is characterized by the functional clusters of objects detected therein.
III-C
2
Semantic Inference Process
The Decision-Making Module (DMM) constructs a natural language prompt
P
P
by verbalizing the set of filtered objects
O
=
{
o
1
,
o
2
,
…
,
o
n
}
O=\{o_{1},o_{2},\dots,o_{n}\}
currently associated with the agent’s location
[
19
]
. The prompt is structured to elicit two key outputs:
1.
Zone Category (
Z
e
​
s
​
t
Z_{est}
):
The semantic label of the current area defined by observed objects (e.g., “Kitchen Area”).
2.
Target Existence Probability (
P
t
​
a
​
r
​
g
​
e
​
t
P_{target}
):
A scalar value
[
0
,
1
]
[0,1]
representing the likelihood of finding the target object in
Z
e
​
s
​
t
Z_{est}
[
20
]
.
These values are then integrated as attributes of the corresponding node in the topological map
[
13
]
.
III-D
Mapping Layer: Topological-Grid Hybrid Map
A key contribution of this work is the dual-layer mapping approach that ensures both geometric precision and semantic abstraction
[
8
]
.
III-D
1
Metric Layer (Occupancy Grid)
The low-level metric map is an occupancy grid used for obstacle avoidance and local path planning
[
28
]
. The agent updates this grid using depth sensor data at each step
[
14
]
. We employ the A* algorithm over this grid to generate collision-free paths to specific coordinates within a zone or towards identified frontiers
[
11
]
.
III-D
2
Topological Layer (Semantic Graph)
The high-level topological map represents the environment as a graph
𝒢
=
(
𝒱
,
ℰ
)
\mathcal{G}=(\mathcal{V},\mathcal{E})
[
13
]
. In our framework, this layer abstracts the environment into a collection of semantic zones rather than rigid architectural rooms.
•
Nodes (
𝒱
\mathcal{V}
):
Each node
v
∈
𝒱
v\in\mathcal{V}
represents a distinct semantic zone. A new node is instantiated or updated whenever the agent detects a significant shift in the observed object set, which serves as a semantic signature for the current location
[
23
]
.
•
Edges (
ℰ
\mathcal{E}
):
Edges represent traversable connections between adjacent zones. This allows the agent to reason about zone-to-zone connectivity, effectively pruning the search space by bypassing zones with low
P
t
​
a
​
r
​
g
​
e
​
t
P_{target}
based on their object-driven semantic descriptions
[
25
]
.
III-D
3
Object Manager
The
Object Manager
serves as the bridge between the two layers
[
30
]
. It stores each detected object
o
i
o_{i}
as a tuple
(
𝐱
i
,
l
i
,
v
I
​
D
)
(\mathbf{x}_{i},l_{i},v_{ID})
, where
𝐱
i
\mathbf{x}_{i}
is the 3D coordinate in the metric layer,
l
i
l_{i}
is the semantic label, and
v
I
​
D
v_{ID}
is the associated topological node ID (Zone ID)
[
24
]
. This structure enables the agent to remember “what” was found “where,” which is crucial for the verbalization process in subsequent reasoning steps
[
31
]
.
