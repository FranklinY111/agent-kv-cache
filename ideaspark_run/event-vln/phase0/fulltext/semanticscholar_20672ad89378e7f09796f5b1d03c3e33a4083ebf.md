# VLN-PE: Memory-Enhanced Task Progress Estimation for Object-Oriented Vision and Language Navigation

paper_id: semanticscholar:20672ad89378e7f09796f5b1d03c3e33a4083ebf
tier: T2
source_used: failed
warning: fetch failed across all paths; intro filled with abstract; method empty

## Intro

In object-oriented Vision and Language Navigation (VLN), embodied agents must autonomously explore unfamiliar environments to localize distant targets using high-level instructions. Beyond basic cross-modal perception, this demands human-like metacognitive decision-making. Specifically, tracking task execution progress to prevent redundant exploration remains a fundamental bottleneck in this domain. To this end, we propose a memory-enhanced VLN model based on task progress estimation (VLN-PE) to improve the agent's navigation performance in previously unseen environments. Specifically, we first propose an adaptive hybrid pooling mechanism that identifies and preserves task-relevant visual cues while suppressing redundant environmental observations, enabling the construction of semantically coherent topological nodes for more robust spatiotemporal memory. Second, inspired by human spatial cognition, we propose a task progress estimation method that aligns visual landmarks with instructions to dynamically evaluate execution progress, thereby improving decision-making and reducing redundant exploration. On the challenging REVERIE and SOON benchmark datasets, VLN-PE outperforms state-of-the-art methods, particularly on the RGSPL metric, demonstrating its ability to accurately locate distant target objects with superior path efficiency.

## Method


