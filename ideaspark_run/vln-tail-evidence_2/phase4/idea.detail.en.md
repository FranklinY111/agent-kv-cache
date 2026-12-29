# Choosing Views Before Asking for Clarification at Navigation Forks

**Method.** Shared First View (SFV)

## Motivation
**Problem framing.** In partially observed instruction following, the same history can fit several layouts and several user intentions. Until a distinguishing fact arrives, these possibilities give an agent the same basis for action. A fact can settle the next decision, help only in combination with another fact, or leave the decision unchanged. A successful trajectory with low cost can look the same in all these cases, even for a policy that would ignore a changed answer.

Consider a navigator told to pass a landmark, take the opening nearest the user’s preferred picture or vase, then continue to a stated stopping place. An archived view might locate both objects beside the same opening. If they lie beside different openings, the user can identify the preferred object, while the agent must still recover its position. A failed lookup leaves all these possibilities open.

ESearch-R1 prices recall, movement and questions together. NavProbe can hand an updated task state to its navigation policy with some questions unresolved, and TANDEM allows route hints. An open question can coexist with useful partial evidence. Forcing the first retrieval to return unknown is a stronger stress test introduced here. The user can disclose only a named preference. The controller must decide whether a stored view, a new sightline or a question can help it commit before it exhausts the resources needed to move.

**Why now.** AgenticNav makes a past view addressable by decision point and heading, and ST-VLN lets an agent preview its surroundings in place. NavProbe illustrates how a memory check can change a subgoal. These interfaces make it practical to compare archived and prospective views on a common approach using calibrated depth and poses. With a frozen visual model and a scripted preference, one can vary what the user would say while holding the observable approach fixed, including cases outside LandMarkVLN’s requirement of a unique current landmark.

**Why prior work stopped.**
- `arxiv:2512.18571` (arXiv 2025): ESearch-R1 combines Navigate, Ask and GetMemory in a trajectory reward that subtracts accumulated costs from sparse task success.
  - _Did not do_: Its reported tendency to consult memory first leaves open whether a view should start a best affordable search for every possible reply.
  - _Structural reason_: Matching return and cost on the observed trajectory can conceal different decisions under a changed reply.
- `arxiv:2609.27526` (arXiv 2026): NavProbe interprets retrieved evidence, finalizes task updates even if questions remain open at the retrieval limit and passes the assessment to a navigation policy.
  - _Did not do_: The handoff leaves open how to choose between another sightline and clarification of a private preference.
  - _Structural reason_: Its waypoint, vertical movement, backtracking and stopping actions provide no channel for the user to identify the intended description.
- `semanticscholar:5b8272ba5916f2d9131eb50e6c811fd39cc0d813` (arXiv 2026-06): TANDEM allows a route or layout answer derived from a shortest-path clip and occupancy information.
  - _Did not do_: Success with that assistance leaves open whether the agent can recover the right exit when the reply only names a landmark.
  - _Structural reason_: The respondent can supply spatial information that would otherwise have to come from the agent’s observations.
- `arxiv:2605.06223` (arXiv 2026): ProCompNav uses an attribute and value to split observed candidate instances into nonempty groups and prunes the pool until the target remains.
  - _Did not do_: The split criterion leaves open when several surviving instances already justify the same turn.
  - _Structural reason_: A split can distinguish instances even when every member of both groups has the same nearest opening.
- `semanticscholar:326859d7521c131d54271859d7fa3cee5f85b5a6` (arXiv 2026-10): ST-VLN uses memory to choose a waypoint or an in-place panoramic preview.
  - _Did not do_: This choice leaves open when to seek a preference after exhausting useful views.
  - _Structural reason_: Identical images can accompany different private preferences, so a preview alone cannot distinguish those intentions.
- `semanticscholar:34593867c84d9e075bfdf14a04b253f143543ce0` (arXiv 2026-06): AgenticNav retrieves a past RGB image by decision point and view and adds it to the prompt.
  - _Did not do_: Addressable recall leaves open which stored or prospective view best separates locations that would change the next turn.
  - _Structural reason_: The archive indices alone encode neither how far apart rival bearings will appear nor which exits they imply.
- `arxiv:2611.36423` (arXiv 2026): LandMarkVLN selects a singular, resolvable phrase and requires unique visible grounding in the current view for its intervention.
  - _Did not do_: The selection leaves out forks where ambiguous intent or an off-screen landmark prompts the agent to seek evidence.
  - _Structural reason_: The eligibility checks remove precisely the cases where the agent may need to acquire a view before choosing a branch.

**What changes when the gap closes.** A navigator with AgenticNav’s recall or ST-VLN’s preview could check whether one more look might settle a turn for all remaining intentions. A system that revises subgoals as in NavProbe could retain rival locations after a miss and ask for the user’s preference when the best searches diverge.

## Method
**Pipeline.** At a fork, SFV maps visible openings and gives each named landmark description a set of possible positions from earlier images. If all candidates imply the same exit, the agent can continue immediately. Otherwise it ranks sequences of archived images, in-place looks and revisits separately for each possible user reply, keeping room to return to the fork. It takes a shared first view or, when none exists, asks which description the user meant if it can. After each return it checks the exit again, then follows the remaining route or records failure if it cannot proceed.

### Background
*Build a map and image archive from the shared approach.*

1. **Map the approach and the fork** (`S1`)
   - Replay the shared approach in Habitat-Sim. Connect visited poses by the segments actually traversed. At the pause pose P, use frozen Qwen2.5-VL-7B-Instruct with greedy decoding to mark visible navigable openings by floor pixels and parse the explicit alternative descriptions and their coarse nouns. Back-project valid floor pixels to local exit waypoints and connect each to P by a straight segment observed to be free. Keep the world frame fixed during inspection.
   - _Why:_ A common observable history gives each preference variant the same basis for its first decision. The graph limits return planning to observed connections. The policy sees no hidden map, route advice or scoring labels.

### Possible exits
*Check whether the remaining locations already settle the turn.*

2. **Keep plausible locations and test the exit** (`S2`)
   - Query the frozen model on prefix frames using only each coarse noun. Back-project every valid box center with depth through the intrinsics and measured pose onto the floor plane. Give each matching description d the finite set $S_{d}$ of these points. Apply S6’s detail rule to the current view for free. Keep all ties among the nearest opening centers by Euclidean distance. Check whether the union U of those openings across all live descriptions is a singleton. Count an invalid overall schema, fewer than two usable openings, any empty support or a contradictory update as an unresolved failure.

*For each candidate x, keep every nearest opening in E. A single opening in U settles the turn only if every remaining description has candidates.*
$$ b(x)=\underset{e\in E}{\operatorname{arg\,min}}\ \lVert x-e\rVert_2,\qquad E_d=\bigcup_{x\in S_d} b(x),\qquad U=\bigcup_{d\in I} E_d \tag{1} $$

   - _Why:_ A unique exit can be justified by several instances. Correctness still needs a candidate for the true landmark whose nearest opening is correct and whose projections agree with valid readings.

### View selection under a budget
*Rank affordable views in sequence by how well they can separate competing locations.*

3. **Predict which views can separate rival locations** (`S3`)
   - For each d form ordered pairs whose combined nearest openings include multiple exits, including self-pairs at ties. List `Retrieve(i)` for archived frame i, `Observe(h)` for a fresh heading h here and `Explore(v,h)` for a trip to a visited approach pose v ending at h. Aim new views at surviving points, rounding to the nearest simulator turn increment and resolving halfway ties toward increasing heading modulo a full turn. Exclude tried viewpoints and use each pose and heading at most once per sequence. Use measured archive poses and planned new poses to compute bearings. A point x is predicted visible if it projects into the horizontal field and no observed obstacle segment at camera height blocks the ray. Treat unknown space as provisionally clear. Credit the ordered pair (x, y) only when x is predicted visible and the circular bearing gap exceeds $2\epsilon $. Give zero credit when either point coincides with the camera.

*Each ordered pair can leave several exits possible. A location tied between openings also pairs with itself, so a single surviving point can still leave the exit unresolved.*
$$ R_d=\{(x,y)\in S_d\times S_d\mid |b(x)\cup b(y)|>1\} \tag{2} $$


*For defined bearings, $\delta $ is the shorter circular distance. Camera a must have a predicted clear view of x. A positive reading there could exclude y even if y is hidden. Set W to zero if the camera coincides with either point.*
$$ W_a(x,y)=\mathbf{1}\!\left\{V_a(x)\ \land\ \delta\bigl(\theta_a(x),\theta_a(y)\bigr)>2\varepsilon\right\} \tag{3} $$

   - _Why:_ Several visible rivals can fall on nearly the same ray. A reading from x could rule out y even if the reverse detection is impossible. A self-pair at an exit tie earns no separation credit.
4. **Rank affordable sequences for each description** (`S4`)
   - Enumerate sequences p of distinct viewpoints, including the empty sequence. Before fitting each sequence, reserve a turn and a question for Ask whenever several descriptions remain, Ask is enabled and question capacity remains. Every skill call uses a turn. Retrieve spends recall capacity and leaves the agent in place. Observe and Explore consume new views. Simulate pose changes only for physical calls and charge shortest observed graph walks for Explore and Navigate. For each d, check that p, any reserved Ask and a final Navigate from the resulting pose through P to each possible exit for d fit the remaining caps, testing exits separately. For each rival pair sum W over p and cap the count at m + 1. Sort these counts in ascending order and maximize the list lexicographically. Break ties by fewer calls, then less travel including the return to P. Retain the first calls of all tied winners. An empty winner or no feasible plan yields no first call.

*Count opportunities for each ordered pair in sequence p, cap each count at m + 1 and sort from smallest to largest. Maximizing this list lexicographically favors backups for the weakest distinctions first.*
$$ C_d(p)=\operatorname{sort}_{\uparrow}\!\left(\left(\min\left\{m+1,\sum_{a\in p} W_a(x,y)\right\}\right)_{(x,y)\in R_d}\right) \tag{4} $$

   - _Why:_ The ranking favors backup opportunities for the least covered pairs and accounts for travel back from a revisit. Reservations protect the planned exit on the current graph. Blocked motion and later route costs can still prevent completion.

### Shared views and clarification
*Try a common first view or ask when possible, then update the decision.*

5. **Take a shared view or clarify intent** (`S5`)
   - For a settled exit, issue Navigate if the actual remaining budget permits and record failure otherwise. For an unresolved exit, intersect the sets $F_{d}$ over I. Choose from the intersection by fixed tool name, then pose, heading and frame order. If it is empty, even when no view survives, use Ask if several descriptions remain and an enabled question is affordable. Charge the call. The scripted respondent discloses only the preselected description, reducing I to that description. A refusal preserves I and disables further questions. Recheck the exit and replan. With one description use the same rule with Ask disabled. If no common view or usable question remains and the exit is unresolved, stop unresolved.

*For each description, take the first calls of all tied best plans after comparing coverage, calls and travel. An empty plan supplies no call. An unresolved exit and an empty intersection F trigger the clarification rule.*
$$ F_d=\{p_1\mid p\in\mathcal{P}_d^\star,\ |p|>0\},\qquad F=\bigcap_{d\in I}F_d \tag{5} $$

   - _Why:_ A shared first call starts a best affordable plan for every possible answer even if later views differ. No hidden preference enters the choice before a reply.
6. **Update from the image actually returned** (`S6`)
   - Execute the selected visual call, debit actual costs and retire the tried viewpoint even on silence. From that single image ask the same frozen model for a box or unknown for each detailed description. For a unique valid box, convert its horizontal center to bearing z in that image’s actual camera frame. Keep candidates within circular distance $\epsilon $ of z, including equality, and preserve points at the camera center as unknown. Missing, multiple or invalid boxes leave the corresponding set intact. Refresh pose and map after motion. On blocked motion spend the attempted call, disable the failed segment and replan. Recheck S2’s failure and exit conditions after each return, rebuilding the search if still needed.

*Apply the bearing test only for a unique valid box with measured bearing z in the actual image. Keep points at camera center c without evaluating their bearing. Unknown readings preserve the full prior set for that description.*
$$ S'_d=\{x\in S_d\mid x=c\ \lor\ \delta\bigl(\theta_{\mathrm{obs}}(x),z_d\bigr)\leq\varepsilon\} \tag{6} $$

   - _Why:_ If x produced a reading within $\epsilon $ and the actual bearing gap to y exceeds $2\epsilon $, the circular triangle inequality puts y more than $\epsilon $ from the reading. A planned view can miss, and pose error or a false positive can invalidate the inference.

### Route execution and evaluation
*Check actual crossings and stops and compare question counts.*

7. **Execute the turn and score the full route** (`S7`)
   - Follow the observed graph back to P and move to the chosen waypoint with the shared turn-and-forward controller. Continue the remaining clause with the same greedy image-to-floor-waypoint or stop policy and remaining B in every arm. Log actual poses, stops and charges. Independent annotators use simulator geometry to check landmark identities, portal crossings, ordered checkpoints and terminal regions. Keep scoring fields private. Credit only actual crossings in the required order followed by a stop in the required region within budget. Retain unresolved starts and premature budget exhaustion as failures.
   - _Why:_ Choosing the intended waypoint can still lead to a missed crossing or an incorrect stop. Within each predeclared held-out fork stratum, compare paired differences in completion indicators and questions per start, averaging variants within a fork and then weighting forks equally.

## Reviewer concerns
- **Concern [non_blocking]:** Paper-pointed threat: arxiv:2512.18571 (lit_table). ESearch-R1 reports a learned tendency to consult memory before interrupting the user. This already explains why a controller could save questions against immediate clarification. The proposed extra decision is to require a first camera that maximizes affordable directed coverage under every possible reply. The retrieved paper does not establish that rule. An illustrative case uses two descriptions with the same two coarse candidates on different exits, $\epsilon  =$ 3°, m = 0 and B = (5 calls, 2 recalls, 0 new views, 6 m, 1 question), with both exits reachable within 6 m. If the only two archived views show both points at separations of 12° and 3°, their directed scores are (1,1) and (0,0) respectively. Both descriptions select the 12° view, but a policy choosing a best view for any one description would do so too. The informative comparison is where the best first calls disagree. A missing arXiv, OpenAlex and OpenReview search weakens coverage of recent VLN controllers over ten months. A Semantic Scholar rate limit on adaptive decision region determination weakens the four-year search for earlier decision-based test selection. Priority remains open.
  - **Response:** The review’s `verdict_rationale` recognizes that ESearch-R1 already reports recall before asking and that shuffling W tests only the sightline prediction. The revised `falsification_prediction` changes just the intersection in S5 to a union, holding observations, W, reservations, tie-breaking, exit test, fallback, paired starts and B fixed. A tie on ordered completion and questions per start where nonempty first-call sets are initially disjoint would leave the value of requiring agreement unestablished, and the local comparisons make no claim to reproduce ESearch-R1.
  - *Fields changed to address:* `gap_closure[0].how_closed`, `falsification_prediction`, `core_mechanism_steps`, `core_mechanism_steps`
- **Concern [non_blocking]:** Un-retrieved mechanism family flagged by the audit (parametric knowledge, not in the retrieved pool): Check equivalence class determination in active learning under the terms “edge cutting active learning” and “cost-sensitive equivalence class determination”. — novelty vs this family is UNVERIFIED; run a targeted scoop-check on that vocabulary before investing.
  - **Response:** A targeted review of edge cutting in active learning and cost-sensitive equivalence class determination must check whether those rules already yield the joint decision in `core_mechanism_steps`, including directed bearing tests, unchanged support on silence, return costs and a common best first call across possible preferences. Priority remains open until that comparison establishes a specific difference.
  - *Fields changed to address:* `gap_closure[0].how_closed`, `falsification_prediction`, `core_mechanism_steps`, `core_mechanism_steps`

## Research status

Research proposal — not experimentally validated. Pipeline checks do not prove novelty or mathematical correctness.

Retrieval was incomplete: channels that returned nothing: 0-6mo: openreview (unavailable) | channels that returned nothing: 0-10mo: arxiv (unavailable); 0-10mo: openalex (unavailable); 0-10mo: openreview (unavailable); 0-48mo: semanticscholar_alias_collision (1/10 queries failed: 'adaptive decision region determination': HTTP Error 429: )

## Grounding of claims about prior methods

- C1: ESearch-R1 unifies search, memory and questioning under a cost-aware trajectory objective. — holds: arxiv:2512.18571
- C2: NavProbe uses retrieval to revise task state and hands the resulting assessment to a navigation skill policy. — holds: arxiv:2609.27526
- C3: TANDEM supports route information in its question protocol. — holds: semanticscholar:5b8272ba5916f2d9131eb50e6c811fd39cc0d813
- C4: ProCompNav uses comparative pruning of an instance pool. — holds: arxiv:2605.06223
- C5: ST-VLN includes a preview option for acquiring missing visual evidence. — holds: semanticscholar:326859d7521c131d54271859d7fa3cee5f85b5a6
- C6: AgenticNav supports selective retrieval of archived visual observations. — holds: semanticscholar:34593867c84d9e075bfdf14a04b253f143543ce0
- C7: LandMarkVLN selects uniquely resolvable current landmarks for intervention. — holds: arxiv:2611.36423
- C8:  — holds: none; not decided by the available text: arxiv:2609.27526

## Main contribution

Taking a view that starts a best affordable search for every possible reply may save questions without lowering ordered route completion when the alternatives lead to the same exit.

## Minimal falsification

In Habitat-Sim use scene-disjoint R2R-CE prefixes with a small hand-checked set of alternate reachable continuations, clear, same-exit and different-exit instructions, and a scripted intent-only respondent, comparing frozen Qwen2.5-VL-7B-Instruct under free skill choice, fact records, records with unresolved conditions, the naive policy and this controller with matched sensors, skill interfaces and B. Have independent annotators check landmark identities, portal crossings, ordered route checkpoints and terminal regions from simulator geometry, keeping all scoring fields private and scoring actual ordered crossings followed by a stop in the required region. Clone identical prefixes, vary only the hidden preference until asked, pair decisive answers with equally formatted incidental preference changes that leave the required exit unchanged, and separately force the first Retrieve to return unknown for every arm that calls it. Predict fewer questions without lower completion than immediate clarification on same-exit forks, higher completion than visibility ranking on the forced-miss condition, and more pairs completing both variants with the correct changed or preserved exit than under free choice. For the negative control permute the predicted W rows across available cameras within skill type at each planning state using a fixed shared random ordering, keeping actual bearings, feasibility and updates intact, and reject the sightline explanation if completion on missed-lookup forks with differing view geometries does not fall. In a matched control, replace only the intersection of best first-view sets with their union, retain W, tie-breaking, reservations, the exit test, fallback, observations, paired starts and B, and compare ordered completion and questions per start on the same forks, especially those with disjoint nonempty sets before any call, where a tie on both outcomes would leave the benefit of requiring agreement across replies unestablished.

## Resources and feasibility

Original estimate: Local inference only with frozen Qwen2.5-VL-7B-Instruct weights and no paid API calls. Full GPU-days G on 80GB-class hardware are unknown pending timing of frame indexing, calibration and all paired runs including repeats. Bound the campaign by the phase-one planning envelope, with CPU search and simulator time tracked separately. Include manual continuation authoring, visibility checks and independent route annotation in the pilot workload. Access to Matterport3D scenes and compute remains unconfirmed.

Current estimate: Unknown GPU-days for the full campaign. Local inference incurs no paid API charges.

User ceiling: 80GB-class GPUs (A100/H100), up to 8 concurrent (one node), $\approx 150$ GPU-days over 5 months, plus ~\$10k inference/API budget for the full falsification campaign

Status: unknown. The inferred ceiling of about 150 GPU-days provides roughly 13 million GPU-seconds. As a scale check, one million model calls averaging 1 or 10 GPU-seconds each would consume about 12 or 116 GPU-days. Neither the count nor the rate has been measured. Time prefix indexing, calibration, all paired policies, both controls, forced misses, continuation and repeats on the intended hardware. Track simulator time and ordered search separately, since longer plans can multiply CPU work. Scene access, continuation authoring, visibility checks and independent annotations also remain unconfirmed.

Change: The revised comparison adds the union control. There are still no timings or confirmed run counts for the full design, so the original uncertainty remains.

## Open questions

Which opening pixels give usable exits?: A valid depth at an opening does not establish that the whole straight path to it was observed free.

How will the model outputs be validated?: A malformed overall response ends the run, while an invalid individual detail box preserves the candidates. Those outcomes depend on where parsing fails.

How is the bearing allowance calibrated?: The geometric implication assumes a correct projection and bounded error. Disjoint calibration walks alone do not specify how to estimate the allowance or assess violations.

When are two observations the same viewpoint?: The same pose and heading can appear under different skill names or frame indices. Small pose discrepancies can also change whether a retired view returns.

Which pose supplies an in-place look after a simulated revisit?: An Explore call can change the origin of a later Observe call. A row computed at the pause can then refer to a different ray.

What information reaches each comparison policy?: Free choice, fact records and records with open conditions name three policies. Their prompts, record updates and access to indexed observations can affect the first call before any answer.

How are interrupted trips recorded?: Blocked motion spends the call and disables the failed segment. A partial traverse may leave the agent between graph nodes, without a final image.

How is the shared continuation charged and scored?: The planner reserves the exit move. Further waypoint decisions and the final stop can still exhaust the cap. A waypoint alone cannot verify a crossing.

Which paired starts inform each control?: An arm may never retrieve. Some forks offer no distinct rows to shuffle or have identical first-call sets, leaving little opportunity for a control to change behavior.

