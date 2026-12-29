# DyGRAV: Dynamic Grounding and Relational Reasoning for Vision-Language Navigation

paper_id: semanticscholar:29c568ffc8f2ebf92efb4a8bc3f218b92bdfc679
tier: T2
source_used: pdf_paper_url_pymupdf
warning: none

## Intro



## Method

“visual imaginations”) or leverage NeRF-style foresight to guide
future steps. These directions improve robustness to instruction drift
and long temporal horizons, but they generally assume the visual
evidence is already well grounded; when two similar objects
compete locally, a targeted resolver is still required. Causal and
counterfactual formulations. GOAT [13] reframes VLN via causal
adjustments to reduce spurious perception–language shortcuts,
while counterfactual learning strategies [21] improve instruction
fidelity. These are predominantly training-time interventions; at
inference, they do not decide when to expend additional compute to
answer “which object does this phrase refer to?”. VLMs as static
cues. Works that draw on CLIP/VLM signals [17,18] typically bake
them into the backbone or use them for exploration, treating the
VLM as a feature rather than a callable tool. Consequently, there is
no principled policy to query VLMs only when a specific phrase is
ambiguous or to fuse such evidence in a compute-aware manner.
DyGRAV uses uncertainty-triggered, budget-aware VLM calls fused

into the policy together with IRSG updates when relations matter.
This design complements long-horizon navigation [14], visual
imagination and lookahead [15,16], and causal and counterfactual
learning [13,21]. Section 4 and Table 1, Table 2 and Table 3
evaluate the resulting grounding and efficiency trade-offs.
[image]
Table 1. R2R validation results compared with leading methods on
val_seen and val_unseen splits.
[image]
Table 2. R2R validation results and multi-modal efficiency metrics
on the val_unseen split.
[image]
Table 3. Zero-shot cross-dataset transfer from R2R to the RxR
benchmark (val_unseen split). Without target-domain fine-tuning,
DyGRAV demonstrates superior transfer and budget compliance.
2.4. Core VLN Agents, Structured State, and Diagnostics
Baselines and structured state. Canonical sequence-to-sequence
agents [1] and Transformer-based agents such as HAMT [12], DUET
[4], and TD-STP [5] drive strong performance on R2R/RxR, but
their cross-modal attention remains largely global/static at test time.
Structured-state and memory-based approaches [3,9,22] enrich
context, as do geometry-aware methods like GeoVLN [6]. Dynamic
and schema-guided scene-graph reasoning [19,20] provides
complementary mechanisms for structured spatial reasoning;
DyGRAV focuses specifically on budget-aware, phrase-conditioned
expert activation within navigation. Diagnostics of fine-grained
failure. RxR provides dense spatiotemporal alignments for
investigating instruction grounding [11]. Our evaluation focuses on
attributes, look-alikes, and compositional relations, where the
proposed mechanism is intended to resolve ambiguous evidence.
The question addressed here is when to invoke additional reasoning
within a constrained control loop.
DyGRAV follows this design: (i) detect phrase-level uncertainty, (ii)
actively query a VLM on a compact candidate set, (iii) refresh an

instruction-scoped IRSG, and (iv) do so under an explicit per-step
budget with reportable efficiency metrics. Relative to backbone
navigation agents [4,5,6,12] and structured-state and mapping
approaches [3,8,9], DyGRAV’s event-driven, budgeted reasoning
closes a significant portion of the fine-grained gap while keeping
latency bounded.
3. Materials and Methods
We propose DyGRAV, which is a dynamic, uncertainty-aware
framework that augments a strong VLN backbone with two
adaptively triggered reasoning modules: Contextual VLM Querying
and IRSG. These modules are governed by a budget-aware gating
mechanism that activates them only when (i) phrase-level
grounding uncertainty is high and (ii) the per-step computational
budget permits. This section describes the whole pipeline: backbone
notation, detecting grounding uncertainty, Contextual VLM
Querying, the IRSG, the budget-aware gate, and the training
objectives and inference loop. Figure 1 illustrates the overview of
the DyGRAV framework.
3.1. Notation and Backbone
At each timestep t ∈ [ 1 , T ] , the embodied agent observes a
panoramic view represented by region features V t = { v t ( k ) } k
= 1 K , where v t ( k ) ∈ R d v , K denotes the number of visual
regions, and R d v denotes the d v -dimensional real vector space.
The instruction is tokenized as w 1 : n = { w 1 , … , w n } and
encoded into embeddings aligned with visual features. The policy
maintains a hidden state h t ∈ R d h summarizing past observations
and actions. The backbone produces action logits o t ∈ R | A | ,
region attentions p t ( k ) , and phrase alignments q t ( i ) . Noun or
attribute spans are represented as P = { [ i s ( p ) , i e ( p ) ] } p =
1 P . For each phrase–region pair ( p , k ) , α t ( p , k ) denotes the
cross-modal attention, and U t ( p ) the associated grounding
uncertainty, which is composed of entropy U t ent ( p ) and margin
U t gap ( p ) weighted by λ ent and λ gap . Threshold τ t , margin δ
, and decay β control dynamic querying and temporal stability. The
queried candidate set C t ( p ) contains the top-M regions for phrase

p. Their features are encoded by f img and f text , producing cosine
scores s k ( p ) and normalized probabilities π k ( p ) under
temperature γ . The fused attention is denoted by α ^ t ( p , k ) with
weighting factor β t . Grounded entities form a relational graph G t
= ( N t , E t ) , where nodes N t represent detected objects and
edges E t model relations with probability ρ u , v ( r ) . The model
tracks a remaining compute budget R t and expected cost c ^ m per
module m, which is adjusted by the gating ratio δ R t .
3.2. Detecting Grounding Uncertainty
Let α t ( p , k ) ∈ [ 0 , 1 ] be the normalized cross-modal alignment
between phrase p and region k among the K candidates at step t
(top-K after NMS), because using top-K after NMS de-duplicates
overlapping boxes, so the entropy/margin reflects true semantic
ambiguity between distinct regions instead of artifacts from
duplicate proposals. We extract two complementary signals:
U t ent ( p ) = H { α t ( p , k ) } k = 1 K = − ∑ k = 1 K α t ( p , k
) log α t ( p , k ) + ε ,
(1)
U t gap ( p ) = α t ( p , k 2 ★ ) − α t ( p , k 1 ★ ) ,
(2)
where k 1 ★ = arg max k α t ( p , k ) and k 2 ★ is the runner-up.
Entropy U t ent detects diffuse attention (uncertainty spread across
many regions); the top-2 margin U t gap detects brittle ties (near–
indistinguishable best candidates).
Calibration and fusion: We map each signal into a common,
budget-aware scale via affine calibration learned on a small held-
out set:
U ˜ t ( · ) ( p ) = a ( · ) U t ( · ) ( p ) + b ( · ) , ( · ) ∈ { ent , gap } .
(3)
The fused score is
U t ( p ) = λ ent U ˜ t ent ( p ) + λ gap U ˜ t gap ( p ) ,
(4)
with λ ent , λ gap ≥ 0 , λ ent + λ gap = 1 chosen by a grid search
that respects the per-step compute budget.
Trigger rule and stability: A phrase is flagged ambiguous if
U t ( p ) > τ t , and ( t − t last ( p ) ) ≥ Δ ,
(5)
where Δ is a cool-down (in steps) and τ t is either a fixed threshold

or an adaptive quantile (e.g., 80th percentile of { U t ( p ) } over
phrases at step t) to keep the expected trigger rate within budget.
We use a two-step hysteresis to avoid oscillations: an expert is
activated when U t ( p ) > τ t + δ and deactivated only after U t ( p
) < τ t − δ for κ consecutive steps. We also maintain an EMA for
robustness:
U ¯ t ( p ) = β U ¯ t − 1 ( p ) + ( 1 − β ) U t ( p ) ,
(6)
and apply the rule to U ¯ t ( p ) .
Computing U t ent is O ( K ) ; U t gap is O ( K ) via a single pass
that tracks the top-2. We set ε = 10 − 6 to stabilize log, clamp α to
[ 10 − 6 , 1 ] , and break ties in ( k 1 ★ , k 2 ★ ) deterministically.
In practice, entropy dominates for cluttered scenes (many moderate
α ), while the margin dominates for look-alikes (two high α ). This
complementary design ensures the gate reacts to both diffuse and
confusable uncertainty modes without exceeding the compute
budget.
3.3. Contextual VLM Querying
For an ambiguous phrase p, we build a compact candidate set C t (
p ) from top- K ′ attention regions after NMS de-duplication. With
CLIP-style VLM encoders [17], f img , f text , we compute
s k ( p ) = cos f img ( v t ( k ) ) , f text ( w i s : i e ) ,
(7)
π k ( p ) = softmax s k ( p ) / γ ,
(8)
and fuse with backbone alignment via
α ^ t ( p , k ) = ( 1 − β t ) α t ( p , k ) + β t π k ( p ) ,
(9)
where β t ∈ [ 0 , 1 ] is predicted dynamically from [ U t ( p ) ,
budget , cooldown ] . Prior to triggering ( β t = 0 ), backbone
attention α t ( p , k ) is diffuse across look-alike candidate regions
(e.g., distinguishing a white-pillow chair from a green-pillow chair).
Upon triggering ( U t ( p ) > τ t ), the targeted VLM query scores
all candidates against the phrase, producing π k ( p ) . The dynamic
fusion in Equation (9) shifts probability mass sharply to the
matching visual region, resolving visual ambiguity on-the-fly. This
procedure is detailed in Algorithm 1.

Algorithm 1 Contextual VLM Querying and Fusion
Require: Attention α t ( p , k ) , uncertainty U t ( p ) , budget R t ,
candidates C t ( p )
  1:
if  U t ( p ) > τ and expected cost c ^ VLM ≤ δ R t
 then
  2:
Compute cosine scores s k ( p ) = cos ( f img ( v t (
k ) ) , f text ( w i s : i e ) )
  3:
π k ( p ) ← softmax ( s k ( p ) / γ ) over k ∈ C t ( p
)
  4:
α ^ t ( p , k ) ← ( 1 − β t ) α t ( p , k ) + β t π k (
p ) ;   renormalize over k
  5:
Update pooled context c t ( p ) and policy state
  6:
end if
3.4. Incremental Relational Scene Graphs (IRSG) as
Relational Memory
Rather than running full offline graph solvers, the IRSG operates as
an instruction-scoped lightweight relational memory. Algorithm 2
maintains G t = ( N t , E t ) with nodes storing object descriptors,
confidence scores, and bounding boxes. Node capacity is capped at
K-cap = 12 regions selected by CLIP score or bounding box area
with a Time-To-Live of TTL = 5 steps. When new proposals arrive,
unmatched objects enter the node set, while stale nodes exceeding
TTL are evicted via Least Recently Used (LRU) rules.
Edges ( u , v , r ) model pairwise spatial relations r, encompassing
horizontal (left_of, right_of), vertical (above, below), proximity
(near, next_to), and containment (in). Relations are predicted using
relative geometric bounding-box centers ( Δ x , Δ y ) and
normalized distances d = dist / diag A :
•  Horizontal: left_of/right_of assigned when | Δ x | > 0.5 | Δ
y | .

•  Vertical:  above / below assigned when | Δ y | > 0.5 | Δ x |
.
•  Proximity: next_to assigned when normalized distance d <
0.15 ; near assigned when d < 0.5 .
•  Containment:  in assigned when one bounding box encloses
another.
When an instruction contains ambiguous referents (e.g., multiple
chairs), the IRSG generates hypothesis nodes (node_hyp_i) for
competing referents. Grounding uncertainty triggers hypothesis
pruning (_prune_hypotheses), evaluating edge consistency and CLIP
scores to discard invalid node hypotheses and refine edge
probabilities ρ u , v ( r ) . Relational queries (e.g., “chair next to
window”) select the node pair maximizing π u ( chair ) π v (
window ) ρ u , v (next_to). Relational edge predictions are evaluated
against ground-truth bounding box relationships, achieving a
Relational Precision ( P rel ) of 81.45%, Relational Recall ( R rel ) of
77.10%, and overall Relational F1 (Rel.F1) of 79.22%.
Algorithm 2 Incremental Relational Scene Graph (IRSG) Update at
step t

Require: Proposals { v t ( k ) } k = 1 K , instruction tokens w 1 : n
, current graph G t − 1 = ( N , E ) , phrase spans P , budget state
R t
  1:
Extract noun/attr spans P t ⊆ P referenced by current
clause
  2:
Track/Insert nodes: match proposals to N by
embedding IoU; insert unmatched up to N max = 12
(LRU eviction, TTL = 5)
  3:
Attributes: for nodes u ∈ N , update A u via phrase-
conditioned head
  4:
if exists ambiguous phrase p and budget allows then
  5:
select candidates C t ( p ) ; query VLM; fuse scores
→ refine node attributes relevant to p
  6:
end if
  7:
Relations: recompute among top-M nodes using
geometry and spatial classifier
Types: left_of, right_of, above, below, in, near,
next_to
  8:
Prune inconsistent hypothesis nodes via joint relation-
CLIP consistency scoring
  9:
return  G t
3.5. Budget-Aware Gate and Cost Control
To ensure the agent respects its per-step computational budget, a
budget-aware gate g θ ( u t ) governs expert activation. At each
decision step, the gate considers triggering an expert module m ∈ {
VLM , IRSG } only if the following apply:
1. The expected computational cost c ^ m does not exceed the
remaining quota, i.e., c ^ m ≤ δ R t .

2. The phrase uncertainty U t ( p ) exceeds the trigger threshold
τ t .
Computational Cost and Latency Regulation: To balance
reasoning fidelity with computational efficiency, the gate monitors
phrase uncertainty U t ( p ) alongside remaining episode budget R t
. When uncertainty exceeds threshold τ t (∼8.08% of steps in the
full model), the system invokes Contextual VLM scoring to resolve
fine-grained visual referents and updates the instruction-scoped
relational memory (IRSG). Because the IRSG operates via
lightweight bounding-box geometry and LRU hypothesis pruning
(incurring only ∼3.8 ms overhead on triggered steps), combining
both modules does not double inference latency. Instead, the full
model incurs only a minor + 4.88  ms/step overhead over VLM-
only (230.16 ms vs. 225.28 ms). Furthermore, a mandatory cool-
down period (cool_down_steps = 2) suppresses consecutive
escalations, ensuring that ∼92% of steps execute purely on the low-
latency fast backbone (∼210 ms/step).
Budget Overrun Hard-Block Mechanism and Episode
Compliance: To enforce computational limits and prevent excessive
episode budget overruns, if the remaining episode budget R t falls
below the minimum expert cost c ^ m or the cumulative step latency
reaches the episode budget ceiling B max , the gate forces
force_module = 0 (‘none’). All subsequent expert activations are
hard-blocked, and the agent completes execution solely via the fast-
path backbone policy π 0 . Importantly, we distinguish average
computational efficiency (∼230.44 ms/step) from strict episode-
level budget compliance (97.33% in Table 2). While the hard-block
mechanism deterministically prevents subsequent expert
invocations, physical deployment on non-real-time operating
environments is subject to slight kernel execution jitter,
asynchronous CUDA queue latency, and single-step tail latencies
during the specific step in which an expert is triggered immediately
before the quota check. Consequently, 97.33% of episodes complete
fully within the allotted computational ceiling, demonstrating high
empirical budget adherence rather than an infallible zero-jitter real-
time guarantee.
3.6. Training Objectives and Inference Loop

DyGRAV is optimized under a multi-objective loss that balances
navigation accuracy, semantic grounding, relational reasoning, and
computational efficiency:
L = L nav + λ q L query + λ r L rel + λ s L sparse ,
(10)
where L nav is the primary navigation objective (cross-entropy and
RL loss). The auxiliary term L query ( λ q = 0.1 ) supervises
phrase-to-region grounding. The relational term L rel ( λ r = 0.1 )
uses BCE loss over edge predictions in the IRSG. The regularization
term L sparse ( λ s = 0.4 ) penalizes unnecessary expert
activations. Dual ascent optimizes the budget multiplier λ ( λ init
= 0.1 , λ lr = 0.01 ) to enforce target per-step budget constraints.
At inference time, the backbone first computes action logits and
phrase uncertainties U t ( p ) . The budget-aware gate evaluates R t
and U t ( p ) . If triggered, the chosen expert updates cross-modal
attention α ^ t ( p , k ) or relational graph context, which refines
action logits o t . If the budget is exhausted, fast-path backbone
execution ensures uninterrupted navigation.
3.7. Benchmarks and Training Protocol
We evaluate DyGRAV within the Matterport3D simulator across
standard VLN datasets and a fine-grained evaluation benchmark:
•  Room-to-Room (R2R) [1]: Canonical benchmark
comprising 21,567 instructions across 90 Matterport3D
buildings (train: 14,025 instructions across 61 scans;
val_seen: 1020 instructions across 61 scans; val_unseen: 2349
instructions across 11 unseen scans; test: 4173 instructions
across 18 unseen scans). R2R serves as our primary training
and in-domain evaluation benchmark (Table 1, Table 2 and
Table 4).
•  RxR Dataset [11]: A large-scale multilingual benchmark
containing 126,069 instructions across English (en-US/en-
IN), Hindi (hi-IN), and Telugu (te-IN), spanning 60 training
environments (79,467 instructions), 58 val_seen
environments (8813 instructions), 11 val_unseen
environments (13,652 instructions), and 17 test
environments (12,249 instructions). RxR is evaluated for out-
of-domain zero-shot transfer (Table 3) and real-time sensor-

pipeline budget scaling (Section 4.6).
•  Fine-Grained Benchmark (RxR-FG): A diagnostic subset of
2450 navigation instructions filtered from RxR val_unseen
using semantic dependency parsing to isolate phrases
requiring fine-grained attribute disambiguation (e.g.,
“ceramic bowl” vs. “plastic bowl”) and spatial prepositions
(e.g., “chair next to window”) paired with Matterport3D
ground-truth 3D bounding boxes and relational annotations.
•  REVERIE [23]: A related high-level goal navigation
benchmark (21,702 instructions referencing 4136 paths and
865 target objects across 90 environments). While REVERIE
emphasizes remote object localization from high-level
commands rather than fine-grained trajectory grounding, its
statistics are documented here for contextual reference
across embodied AI benchmarks.
[image]
Table 4. Ablation study of DyGRAV components on R2R val_unseen
split.
Training uses a staged protocol: Stage 1 (Run 2A) pretrains feature
representations with CLIP ViT-B/16; Stage 2 (Run 2B) fine-tunes
visual inputs with YOLOv10n proposals (conf = 0.25, NMS = 0.5);
Stage 3 (Run 3) applies dual-ascent budget adaptation. Models are
trained using AdamW ( lr = 1 × 10 − 4 , weight decay 0.05,
cosine scheduler, 2k warmup steps, batch size 64) for 50 epochs
with early stopping patience 5. Evaluation reports mean and 95%
confidence intervals across 3 fixed random seeds { 2025 , 2026 ,
2027 } .
