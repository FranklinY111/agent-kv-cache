# Route Memory That Plans What It Can Afford to Revisit

**Method.** Joint Revisit Planning (JRP)

## Motivation
**Problem framing.** When a user can clarify a reference partway through a route, the last cheap opportunity to inspect a landmark may precede the first moment the agent knows why it matters. Suppose the agent must reach a lounge and then return to a doorway beside a painting or a plant. The user will say which later. Swapping the decorations can change the correct stop while leaving the view in the lounge, the geometry and every retained record identical. A preference reply alone cannot locate the decoration.

RecurNav makes earlier views and poses searchable, but a front camera records only the headings the agent actually takes. LookStep can select a relevant event and still lose it through queue eviction. STEGNav distinguishes recent decisions, and CoReMem maintains spatial coverage, yet a later reference may depend on an incidental passage through a familiar place. A repeated visit can recover a static detail only if the original passage still points to the right place.

The controller must decide whether it can afford to move before the reply. ESearch-R1 gives asking, retrieving and moving distinct costs. Here the key question is whether the same remaining allowance pays for all the checks a particular answer would require. Doorways at opposite ends of a corridor could each be affordable to revisit alone while their combined trip is too long. A shared viewpoint could instead settle several checks with a single scan.

**Why now.** STEGNav and LookStep provide concrete ways to distinguish recent events and select writes. More recently, RecurNav exposes route history to a frozen vision-language model (VLM), and CoReMem separates a budgeted map representation from visual history. These interfaces make it possible to isolate the decision to discard evidence from the choice of map or language summary. With a local frozen VLM and a simulator that charges for changes of view, the proposed comparison can vary how the controller prices a future revisit while holding the execution planner fixed.

**Why prior work stopped.**
- `semanticscholar:d0c212558112a44720fb195292748f1ac859d46e` (arXiv 2026-11): RecurNav records a view and camera pose at each physical step and lets the agent query earlier events, evidence or frames.
  - _Did not do_: The described queries leave open which clues to capture or preserve before a later clarification under paid front-camera turns.
  - _Structural reason_: A history query can return only what the camera captured and the agent kept.
- `arxiv:2609.02350` (arXiv 2026): LookStep learns when to write an event and which role it serves, then removes the oldest entries when memory fills.
  - _Did not do_: Its eviction rule does not test whether the agent could recheck all the lost details for a given reply.
  - _Structural reason_: Entry age gives no measure of the travel shared by several inspections or the detours needed to reach them.
- `arxiv:2608.28279` (arXiv 2026): STEGNav keeps repeated decisions distinct in recent history and stores positively verified outcomes as long-term anchors.
  - _Did not do_: These rules leave open how to preserve an incidental passage for a later reference before the user chooses a target.
  - _Structural reason_: A passage can matter after its short-term record expires even though it never qualified as a verified outcome.
- `semanticscholar:a3eb4170c9e3cfd26590d88e75851a60201c034f` (arXiv 2026-12): CoReMem budgets map tokens for geometry, objects and regions and supplies visual history alongside the map.
  - _Did not do_: Its map budget leaves the cost of retaining or recovering a visit-specific observation outside that allocation.
  - _Structural reason_: A retained spatial region can support the same map geometry whether or not a past view reveals the requested attribute.
- `semanticscholar:72fe115d50a99dc753a08ddf9873e33b9b37bad6` (arXiv 2025-12): ESearch-R1 assigns distinct costs to navigation, questions and memory access in a common decision space.
  - _Did not do_: The retrieval interface leaves open how to decide whether a future answer will still be actionable after a record is removed.
  - _Structural reason_: The price of a lookup says little about the physical trip required when the lookup lacks decisive evidence.
- `semanticscholar:5b8272ba5916f2d9131eb50e6c811fd39cc0d813` (arXiv 2026-06): TANDEM can request a direction hint derived from a shortest-path clip and occupancy metadata.
  - _Did not do_: That form of assistance leaves open how to obtain the necessary visual evidence when users can only clarify what they mean.
  - _Structural reason_: The direction service has route information unavailable to a user who knows only the intended reference.
- `arxiv:2610.15362` (arXiv 2026): LERR-Nav keeps summaries of completed strategies and reduces the retention budget for older image and map pairs.
  - _Did not do_: Its age rule does not compare older views by how their removal changes the combined trip required after clarification.
  - _Structural reason_: A strategy summary can survive after the visual detail that distinguishes a particular visit has disappeared.

**What changes when the gap closes.** A RecurNav-style controller could decide to turn for a side view while the clue is still cheap to inspect, or keep moving because the remaining checks share an affordable trip. An interactive agent in the setting studied by ESearch-R1 could identify when a preference question would narrow the checks enough to make that trip feasible.

## Method
**Pipeline.** A frozen VLM proposes a route step and lists the references still consistent with the instruction and any actual replies. The controller links each reference to ordered visits, recorded observations and places where the camera might recover a missing detail. Before moving, it chooses which packets to keep and whether to inspect now by planning what each reply would still require after the step. If the remaining allowance cannot cover every alternative, a question can narrow the list. At a dependent turn or stop, the agent retrieves the evidence, completes necessary checks and acts only on a grounded destination.

### Background
*Map the surroundings from the front camera.*

1. **Map the views the agent actually takes** (`S1`)
   - Run Habitat-Sim on a single floor at its motion increments. Use ORB-SLAM3 in RGB-D mode for camera poses and build a common collision map. Project the frozen local Qwen2.5-VL-7B-Instruct model’s landmark boxes with valid depth into a semantic bird’s-eye view (BEV). Give the model the instruction, current view, public reply status, map, visit index, retrieved evidence and remaining budgets. Only the controller commits typed state changes.
   - _Why:_ Localization supplies geometry and corrected poses. The semantic map gives a landmark a place to revisit, while the front camera limits the evidence to executed headings.

### Visit records and evidence storage
*Keep track of what still needs checking for each visit.*

2. **Index each passage and its pending checks** (`S2`)
   - Have the VLM parse ordered route clauses, a finite set H of explicit possible intents and the next waypoint or STOP. Each intent specifies a clause, landmark class and visible attribute. During route progress, open a visit on entry into a landmark’s approach region and close it on exit. Calibrate the radius r on training trajectories to separate consecutive landmarks. Store the clause, traversal order, entry pose, patch in keyframe coordinates and approach waypoint. Tag inspection excursions separately so they cannot advance route ordinals. Reproject after pose corrections and suspend disputed links until rechecked. For each intent, link every eligible registered visit to its attribute test, including those with unknown readings.

*For each possible intent h, Vₕ contains every registered visit eligible under its clause and landmark class. Pair each visit ID i with the requested attribute aₕ, even when the attribute is unreadable.*
$$ Q_h=\{(i,a_h)\mid i\in V_h\},\qquad h\in H \tag{1} $$

   - _Why:_ Returning can reveal a static detail, but the later view alone cannot reconstruct when the agent originally passed it.
3. **Reserve space for the visit ledger** (`S3`)
   - Charge the semantic layer, plan, active ledger and indexes against persistent bytes B before deriving the remaining capacity M for fixed-format evidence packets. Store a witnessed match or explicit mismatch with its source crop and pose. Missing, ambiguous or disputed reads remain unknown. Discard redundant packets for the same key first, and retire a finished key only after the last clause that references it. Flag ledger overflow as unresolved. The localizer exposes only geometry and corrected poses, with no searchable image archive.

*B is the persistent byte cap, b is the measured space for the semantic layer, plan, ledger and indexes, and p is the fixed packet size in bytes. A ledger that cannot fit leaves the reference unresolved.*
$$ M=\left\lfloor\frac{B-b}{p}\right\rfloor,\qquad b\le B,\quad p>0 \tag{2} $$

   - _Why:_ A proposed deletion must expose the actual cost of losing a reading while preserving the visit link needed to replace it.

### Joint revisit planning
*Choose what to keep by planning how to recover missing evidence.*

4. **Predict which checks a scan could cover** (`S4`)
   - Build a graph of reachable positions and headings using legal turns and steps through observed free space. For each pose v, put a key in the predicted scan set C(v) only when its mapped patch projects inside the camera frustum, depth rays are clear and projected area exceeds the readability bound A calibrated on training data. Exclude unknown geometry and failed pose–key pairs until the map changes. A doorway can supply a patch while its decoration remains unreadable.
   - _Why:_ A turn in place may expose several details at once, whereas other checks require walking to a different approach. The forecast can be wrong.
5. **Plan the inspections and the records to keep together** (`S5`)
   - Run breadth-first search over pose and a bit mask of covered keys. Turns and forward steps change pose. A scan adds all of C(v) at unit cost. From x enumerate walks P that return to x within remaining inspection allowance R, keeping the cheapest per coverage set. At the same pose, prune a state if a superset of its coverage was reached at equal or lower cost, since unwanted packets can be declined. For each P enumerate sets S of at most M packets from existing reads, current reads and provisional reservations for scans on P. From y repeat the closed-walk search for each intent’s remaining keys. After a reply, packets irrelevant to that intent can be dropped. Assign infinite cost if its complete list cannot fit M or no walk fits the allowance left by P. Among feasible choices prefer shorter P, lower worst revisit cost, more retained valid packets and finally stable ID order.

*K(S) lists the keys represented in the proposed retained packets, including provisional reservations during planning. W must return to the proposed next pose y. Count each turn, forward step and scan once. An empty walk costs zero and an infeasible minimum is infinite. A forecast reserves space only.*
$$ D_h(y,S)=\min_{W:y\leadsto y}\left\{|W|\;\middle|\;Q_h\setminus K(S)\subseteq\bigcup_{v\in\operatorname{scans}(W)} C(v),\quad |Q_h|\le M\right\} \tag{3} $$


*The same walk P from the current pose x and the same retained set S must work before the reply. Each possible reply can then use its own joint walk within the remaining inspection allowance R. This assumes the reply can arrive before those checks.*
$$ P:x\leadsto x,\qquad |S|\le M,\qquad |P|+\max_{h\in H}D_h(y,S)\le R \tag{4} $$

   - _Why:_ The agent must commit to the same records and early inspections before it knows the reply. Once the reply selects a list, all missing checks on that list must fit a single trip. Search grows exponentially with competing keys, limiting this design to short lists.

### Inspections, questions and stopping
*Act on the plan and verify the destination against observations.*

6. **Inspect before leaving only when needed** (`S6`)
   - For a common route step, commit S and advance when the selected P is empty. Otherwise free slots by dropping packets outside S, execute P including its return to x, debit the actions and store only requested actual reads. Mark failed pose–key pairs and finish the planned return after a failed scan. If motion is blocked, interrupt the walk and replan from the actual pose. Recompute with observed outcomes before departure. For an unmapped waypoint, have the VLM select a reachable frontier of known free space toward the clause and apply the same check to each step of the shortest known path.
   - _Why:_ A feasible empty walk permits immediate progress. An inspection can change the map or fail to reveal the expected detail, so a reservation alone cannot justify departure.
7. **Ask when clarification could make a plan fit** (`S7`)
   - If no shared plan covers every alternative, ask which named attribute or reference the user intends when a reply is available, the question budget permits it and the answer could narrow differing lists. Filter H only after an actual answer, then recompute immediately, including any needed scan. Do not repeat an unanswered question until availability changes. Without an answer, maximize the number of affordable alternatives, apply the same tie rules, perform the selected inspection and release a common step with the uncovered risk recorded.
   - _Why:_ A user can identify the relevant checks. The agent must still acquire the corresponding physical evidence, and an unanswered request supplies none.
8. **Resolve the reference before turning or stopping** (`S8`)
   - Retrieve evidence by clause, visit order and test key. If all alternatives already imply the same grounded waypoint, pass it to the VLM. Otherwise ask about the unresolved preference when possible, then search from x for the required inspections without deferring any missing check. End inspection when none is missing. A unique witnessed match after checking competing visits releases the waypoint for VLM replanning or permits STOP on verified arrival. Conflicting, absent or unresolved evidence cannot confirm STOP. Report failure when no admissible action remains.
   - _Why:_ A user’s choice identifies the intended attribute, while the observations must distinguish which visit actually matches. The independent target annotation is reserved for scoring.

### Resource limits for comparison
*Apply equal limits to every policy.*

9. **Enforce the same limits throughout each rollout** (`S9`)
   - Vary persistent storage B, initial inspection allowance R, primitive action limit L, model-call limit F and question limit U within the deployment envelope on development routes, then freeze them for each comparison. Apply the limits from the start. Every turn and translation consumes L. Inspection turns, steps and scans consume R. Every VLM invocation, including scans and reads, consumes F, and each attempted question consumes U. Reject actions over budget and count exhaustion as failure.
   - _Why:_ A policy that inspects early must bear its extra motion and calls, and unsuccessful runs must remain in the comparison.

## Reviewer concerns
- **Concern [non_blocking]:** Paper-pointed threat: semanticscholar:5bd32fc6a39ef4648012f6e0fbc6532b162abc8d (collision_hits). EvoLife already lets an agent move, seek clarification and reuse place-linked observations and dialogue. Its retrieved abstract leaves open whether deleting a record triggers a joint inspection plan for each later answer before the next step. That is the candidate’s testable distinction. STEGNav already connects recent decisions to spatial costs, and the older alias hits on overlapping neighborhoods and two-stage orienteering cover shared visits and recourse separately. None of these excerpts establishes the same retention and departure rule. Semantic Scholar supplied both windows. Unavailable arXiv, OpenAlex and OpenReview searches weaken the recent ten-month check for concurrent work on delayed clarification and eviction. Coverage cannot establish priority.
  - **Response:** The distinction in `core_mechanism` is that the controller recomputes the joint inspection cost for each possible reply after a proposed deletion and uses it to choose both the retained set and the next action. The review’s `verdict_rationale` identifies a corridor where the individual and joint decisions differ, and `falsification_prediction` tests whether that difference affects stops. EvoLife already combines interaction with place-linked memory, and the retrieved excerpts and incomplete search coverage leave priority open.
- **Concern [non_blocking]:** Un-retrieved mechanism family flagged by the audit (parametric knowledge, not in the retrieved pool): Check recoverable robust optimization and covering tours under uncertain demand using “recoverable robust covering tour” and “two-stage robust set cover with routing”. — novelty vs this family is UNVERIFIED; run a targeted scoop-check on that vocabulary before investing.
  - **Response:** A targeted review of recoverable robust covering tours and two-stage robust set cover with routing must check whether prior work already couples bounded retention of visit evidence and pre-departure action to the joint replacement trip for each possible reply. The distinction remains unverified until that comparison is made.

## Research status

Research proposal — not experimentally validated. Pipeline checks do not prove novelty or mathematical correctness.

Retrieval was incomplete: channels that returned nothing: 0-6mo: arxiv (unavailable); 0-6mo: openreview (unavailable); 6-24mo: openalex (unavailable) | channels that returned nothing: 0-10mo: arxiv (unavailable); 0-10mo: openalex (unavailable); 0-10mo: openreview (unavailable)

## Grounding of claims about prior methods

- C1: RecurNav records views and poses per physical step for later queries. — holds: semanticscholar:d0c212558112a44720fb195292748f1ac859d46e
- C2: LookStep uses learned event selection with FIFO eviction. — holds: arxiv:2609.02350
- C3: STEGNav retains distinct recent decisions and verified long-term events. — holds: arxiv:2608.28279
- C4: CoReMem separates its BEV representation budget from visual history. — holds: semanticscholar:a3eb4170c9e3cfd26590d88e75851a60201c034f
- C5: ESearch-R1 prices navigation, user questions and retrieval together. — holds: semanticscholar:72fe115d50a99dc753a08ddf9873e33b9b37bad6
- C6: TANDEM has access to route-level assistance. — holds: semanticscholar:5b8272ba5916f2d9131eb50e6c811fd39cc0d813
- C7: LERR-Nav combines strategy summaries with a sparse visual window. — holds: arxiv:2610.15362

## Main contribution

Under matched resource caps and delayed clarification, using the joint cost of revisiting missing clues to choose what to retain and when to leave should improve correct stops over pricing each clue separately, especially when each trip fits alone but the combined trip does not.

## Minimal falsification

Use the same frozen Qwen2.5-VL-7B-Instruct and controller in Habitat-Sim on R2R-CE unseen routes, separately reporting the prevalence of suitable original instructions and results on a small manually checked variant set with a common route prefix, independently annotated landmark approaches and scripted intent-only replies available early or at a public checkpoint. Replay identical observations until the intervention, then let each policy generate its own views, counting correct stops by the independently marked target approach region and reporting path length, turns, calls, questions and overflows under matched caps. With the controller fixed, compare language summaries, spatial BEV and BEV with visit links, then hold the visit representation fixed to compare FIFO versus planned eviction and direct VLM tool selection with explicit pending tests versus planned inspection. For the key intervention replace $D_{h}$ by the maximum of the separate single-key trip costs over missing keys, keeping the real execution planner and all other inputs unchanged. Predict lower correct-stop rate under this control where independently mapped separate trips each fit but the joint trip exceeds the allowance, with a smaller gap for shared views, and reject the proposed explanation if that split disappears or the explicit-test baseline matches it.

## Resources and feasibility

Original estimate: Local frozen-weight inference only, with no paid API calls. Estimate campaign GPU-days G by profiling complete paired rollouts on the available 80GB-class hardware including repeat runs, map updates and controls before setting scope. Count CPU search latency and manual route, reply and stop-region checks separately. Feasibility depends on profiling, scene access and eligible route yield.

Current estimate: Unknown total GPU-days. Illustratively, 10,000 complete rollouts at 2–30 GPU-minutes each would take about 14–208 GPU-days. Paid API cost is zero.

User ceiling: 80GB-class GPUs (A100/H100), up to 8 concurrent (one node), $\approx 150$ GPU-days over 5 months, plus ~\$10k inference/API budget for the full falsification campaign

Status: infeasible. Repeated local Qwen calls across prefixes, legal intents, reply schedules, controls and repeat runs drive GPU time. At 10,000 rollouts the inferred 150 GPU-day ceiling allows 21.6 GPU-minutes per rollout before development overhead. These are sensitivity examples. Neither rollout count nor throughput has been measured. Profile full runs with map updates and account separately for exponential CPU search, scene access and manual checks of routes, replies and stop regions.

Change: The local model and full comparison scope are unchanged. The illustration gives a break-even point while hardware profiling and eligible route yield remain outstanding.

## Open questions

Map input for the representation controls: The VLM sees the map and visit index. A language-only or spatial-only arm could inadvertently read the full visit history through those fields.

Association after pose correction: Nearby entrances may overlap after correction. The text suspends disputed links but leaves the dispute criterion open.

Byte accounting during a walk: A new map update can reduce the packet capacity between reserving a scan and storing it.

Expiry of a failed read: An unrelated change to a distant cell could re-enable a failed scan if every map update counts.

Definition of the comparison groups: The set of missing keys changes when a policy chooses its retained records. Grouping by that later set would condition the comparison on the intervention.

Current read versus paid inspection: A frame already facing west may supply a result before an explicit scan. The departure decision changes if a second read is free.

Worst cost in a partial plan: If any alternative is unreachable, the worst cost across all alternatives is infinite even when two plans protect the same number of replies.

Final checks when the user cannot answer: The text specifies consensus and a selected list. Different live lists with missing evidence leave the required final checks ambiguous if no answer arrives.

Stationary scan accounting: Turns and translations explicitly consume the primitive limit. The treatment of a stationary scan under that limit affects comparisons with direct tool choice.

