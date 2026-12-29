# Route Memory That Plans What It Can Afford to Revisit

**Method.** Joint Revisit Planning (JRP)

## Motivation
An indoor navigator may pass its last cheap chance to see a clue before the user tells it which clue matters. For example, suppose it must reach a lounge and then return to the doorway beside either a painting or a plant. The user will choose later. Swap the two decorations and the correct stop changes. If neither detail was recorded, the map geometry, the view from the lounge and every saved record could look identical. Hearing “the painting” still leaves the navigator wondering which door.

Recent systems make it possible to study what to keep while holding the map and the route planner fixed. RecurNav lets a vision-language model (VLM) with fixed weights search past views and camera positions and orientations. CoReMem stores map information separately from visual history. A simulator can charge for turning the front camera, so we can vary how the navigator estimates the cost of looking again.

A search can only find views the camera took and memory kept. LookStep selects events to save but drops the oldest when full. LERR-Nav gives older images and maps less space. STEGNav distinguishes recent decisions, yet an incidental passage may never qualify for long-term storage. Even a detailed map can preserve a doorway without showing its decoration. TANDEM can request a direction hint, but here the user can only clarify a preference. ESearch-R1 charges separately for asking, retrieving and moving. The cost of a lookup still tells us little about the trip needed when a clue is missing.

Two doors at opposite ends of a corridor might each be within reach, yet checking both could take more actions than remain. Elsewhere one scan might cover both. Estimating the whole trip for each possible reply could tell the navigator when to turn for a side view now, when it can move on and when asking the user might shorten the list enough to finish.

## Method
### Background
*Map the surroundings from the front camera.*

1. Use Habitat-Sim’s standard movements on one floor. Feed front camera color and depth images, camera calibration and motion feedback into mapping. Use ORB-SLAM3 to estimate camera position and heading, together called pose x, and build a shared obstacle map. Run Qwen2.5-VL-7B-Instruct locally with fixed weights. Where depth is valid, project its landmark boxes onto an overhead map with landmark labels. Give the model the instruction, current view, public reply status, map, visit index, retrieved evidence and remaining budgets. It proposes actions. Only the controller updates the structured records.
   - _Why:_ The map shows where to return. The camera supplies evidence only from directions it actually faced.

### Visit records and evidence storage
*Keep track of what still needs checking for each visit.*

2. Use the instruction and replies so far to identify ordered route clauses, a finite set H of possible intents and the next waypoint or stop action (STOP). For each intent, specify the clause, landmark type and visible feature. Use training routes to choose an approach radius r that separates successive landmarks. Open a visit on entry and close it on exit. Record the clause, order, entry pose, landmark patch relative to a reference frame and approach waypoint. Keep inspection trips out of the route count. After pose corrections, project patches again and suspend disputed links pending verification. For each intent h, pair every eligible visit with the feature to check, even if unreadable. This gives a checklist Qₕ and either a proposed next pose y shared by all intents or a decision still to make.

*For each possible intent h, Vₕ contains every registered visit eligible under its clause and landmark class. Pair each visit ID i with the requested attribute aₕ, even when the attribute is unreadable.*
$$ Q_h=\{(i,a_h)\mid i\in V_h\},\qquad h\in H \tag{1} $$

   - _Why:_ A return trip may reveal a static detail. Only the visit record ties it to the right passage in the instruction.
3. From the persistent storage limit B bytes, subtract the measured size b of the labelled map layer, plan, active visit log and indexes. Count how many whole evidence packets of p bytes each fit in the remaining space. Call this capacity M. Each packet records an observed match or clear mismatch with its image crop and pose. Leave missing, ambiguous or disputed readings unknown. Remove duplicate packets for the same check first. Retire a completed check only after its last referring clause. If the log overflows, flag the reference as unresolved. The localization system supplies only geometry and corrected poses, with no searchable images.

*B is the persistent byte cap, b is the measured space for the semantic layer, plan, ledger and indexes, and p is the fixed packet size in bytes. A ledger that cannot fit leaves the reference unresolved.*
$$ M=\left\lfloor\frac{B-b}{p}\right\rfloor,\qquad b\le B,\quad p>0 \tag{2} $$

   - _Why:_ The visit link must survive a deletion so the planner can estimate how to replace the lost evidence.

### Joint revisit planning
*Choose what to keep by planning how to recover missing evidence.*

4. Connect reachable positions and headings by allowed turns and steps through space observed to be clear. At each pose v, predict which checks one scan could cover. Include a check in C(v) only if its patch falls inside the camera view, depth shows a clear line of sight and its image area exceeds a threshold A calibrated on training data. Exclude unknown geometry and previously failed pose and check combinations until the map changes.
   - _Why:_ A single turn may expose several clues. Others require walking closer. Even when a doorway is visible, its decoration may still be hard to read.
5. Starting at x, search in order of increasing action count for trips P that return to x within the remaining inspection allowance R. Track pose and a yes or no flag for each covered check. Each turn, forward step or scan costs one action. A scan adds all predicted checks at that pose. Keep the cheapest trip for each set. At the same pose, skip a state if another already covers at least the same checks for no more cost. Extra readings can be declined.

For each trip, try every choice S of up to M packets from saved readings, current readings and slots reserved for planned scans. From y, search again for the shortest trip back to y that covers all remaining checks for each possible reply h. Call its cost Dₕ. It is zero if nothing is missing and infinite if the complete list cannot fit in M slots or the trip exceeds what remains of R after P. Once the user chooses, unrelated packets can go. Prefer a plan that works for every reply. Break ties by shorter P, then lower worst return cost, more valid packets kept and finally a fixed identifier order. Record which replies each plan can still accommodate.

*K(S) lists the keys represented in the proposed retained packets, including provisional reservations during planning. W must return to the proposed next pose y. Count each turn, forward step and scan once. An empty walk costs zero and an infeasible minimum is infinite. A forecast reserves space only.*
$$ D_h(y,S)=\min_{W:y\leadsto y}\left\{|W|\;\middle|\;Q_h\setminus K(S)\subseteq\bigcup_{v\in\operatorname{scans}(W)} C(v),\quad |Q_h|\le M\right\} \tag{3} $$


*The same walk P from the current pose x and the same retained set S must work before the reply. Each possible reply can then use its own joint walk within the remaining inspection allowance R. This assumes the reply can arrive before those checks.*
$$ P:x\leadsto x,\qquad |S|\le M,\qquad |P|+\max_{h\in H}D_h(y,S)\le R \tag{4} $$

   - _Why:_ The same early trip and records must serve every possible reply. If the user chooses before the final checks, only that reply’s list needs to be completed, but the whole list must fit one trip. The number of combinations grows exponentially, limiting the search to short lists.

### Inspections, questions and stopping
*Act on the plan and verify the destination against observations.*

6. If P is empty, keep S and take the shared step. Otherwise free slots outside S, carry out P, charge its actions and store only requested results actually seen. After a failed scan, mark the failed check at that pose and complete the return to x. If blocked, stop the trip and replan from the actual pose. Recompute before leaving with the updated map, readings and counters. For an unmapped waypoint, have the model choose a reachable edge of known free space toward the goal and check each step of the shortest known path there.
   - _Why:_ A reservation only sets aside space. A scan can fail or change the map.
7. If no plan works for every reply, ask which feature or reference the user means only if a reply is available, the question allowance U permits it and the answer could narrow the lists. Only an actual reply narrows H. Replan immediately on receipt, including any scans needed. Wait for availability to change before repeating an unanswered question. Without a reply, protect as many alternatives as possible, use the same tie rules, perform the selected inspection and take the shared step, recording which alternatives are at risk.
   - _Why:_ A reply can identify what to check. The navigator still has to see it.
8. Look up evidence by clause, visit order and check. If all alternatives already point to the same verified waypoint, give it to the model. Otherwise ask about the preference if possible and plan all outstanding inspections from x without further delay. Stop inspecting when none remain. Once competing visits have been checked and exactly one observed match remains, let the model replan toward it or allow STOP after verifying arrival. Missing, conflicting or unresolved evidence cannot justify STOP. Report failure if no allowed action remains.
   - _Why:_ The observations identify the matching visit. The independently labelled target region is for scoring only.

### Resource limits for comparison
*Apply equal limits to every policy.*

9. Try different storage limits B, initial inspection allowances R, motion limits L, model call limits F and question limits U on development routes within deployment constraints. Fix the same limits for each comparison from the start. Charge every turn and movement to L, inspection turns, steps and scans to R, every model call including scans and reads to F and every question attempt to U. Reject actions over budget. Log remaining allowances, path length, turns, calls, questions, overflows and failures. Count exhaustion as failure.
   - _Why:_ Early inspections cost movement and model calls. Unsuccessful runs must count too.

