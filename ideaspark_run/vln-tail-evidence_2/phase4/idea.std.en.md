# Choosing Views Before Asking for Clarification at Navigation Forks

**Method.** Shared First View (SFV)

## Motivation
A navigator can finish a route cheaply even if it would ignore an answer that should change its next turn. For example, imagine an instruction to pass a landmark, take the opening nearest whichever the user prefers, a picture or a vase, and continue to a specified stopping place. An earlier image might show both beside the same opening. If they are beside different openings, the user can name the preferred object, and the navigator still needs to locate it. A failed lookup leaves both possibilities open.

AgenticNav can retrieve an image by decision point and direction. ST-VLN lets the navigator look around in place. With camera positions, directions and calibrated depth, we can compare earlier views with views the navigator could take next. We can keep the visual model and approach fixed and change only the scripted preference. This includes cases where the current image cannot uniquely identify a landmark, which LandMarkVLN excludes from its intervention.

ESearch-R1 weighs the costs of recall, movement and questions against success. Seeing that it often checks memory first leaves a choice open. Which image would be worth checking for every possible reply? NavProbe can revise a subgoal while some questions remain open, but its navigation actions give the user no way to name a preference. TANDEM allows route or layout hints. Here the user can only name a landmark. ProCompNav narrows down object identities, though even distinct objects may justify the same turn.

The navigator could check whether one more look would help whichever object the user prefers, while saving enough resources to move. We propose testing this by forcing the first lookup to return no information. The navigator keeps all plausible locations after a miss and can ask when the best searches no longer share a first view.

## Method
### Background
*Build a map and image archive from the shared approach.*

1. Replay the same R2R-CE approach in Habitat-Sim with calibrated front color and depth images and measured camera positions and orientations. Index the frames and connect visited positions along the actual path. At pause P, use frozen Qwen2.5-VL-7B-Instruct, choosing the most likely token each time, to mark floor pixels at visible walkable openings and read the alternative landmark descriptions I and their general nouns. Use valid pixels and depth to locate opening centers E. Connect each to P by a straight path observed to be clear. Keep the coordinate system fixed.
   - _Why:_ Each preference starts with the same observations. Return paths use observed connections. Hidden maps, route hints and scoring labels stay private.

### Possible exits
*Check whether the remaining locations already settle the turn.*

2. Search earlier frames with the same model using only the general nouns. Use depth, camera calibration and measured pose to map each valid detection box center to a floor position. Collect the matching points in $S_{d}$ for each description d. Apply the step 6 (Run the selected call) detail check to the current view at no charge. For each point keep every opening center tied for shortest straight-line distance. Collect these exits as $E_{d}$ per description and combine them into U. Record unresolved failure for an invalid overall response format, fewer than two usable openings, any empty candidate set or a contradictory update. If U contains one exit, go to step 5 (If one exit is settled).

*For each candidate x, keep every nearest opening in E. A single opening in U settles the turn only if every remaining description has candidates.*
$$ b(x)=\underset{e\in E}{\operatorname{arg\,min}}\ \lVert x-e\rVert_2,\qquad E_d=\bigcup_{x\in S_d} b(x),\qquad U=\bigcup_{d\in I} E_d \tag{1} $$

   - _Why:_ Several objects can justify one turn. A correct decision still relies on retaining a candidate for the true landmark with the right nearest exit and projections consistent with valid readings.

### View selection under a budget
*Rank affordable views in sequence by how well they can separate competing locations.*

3. For each d, list ordered pairs of points that together allow more than one nearest exit. Pair a point with itself if exits tie. Consider recalling frame i with `Retrieve(i)`, looking here in direction h with `Observe(h)` or returning to visited pose v facing h with `Explore(v,h)`. Aim new views at remaining points. Round to the nearest simulator turn step, rounding halfway cases toward increasing heading around the circle. Exclude tried views and never repeat a position and heading in a plan. Use measured poses for old images and planned poses for new ones. Predict x is visible if it falls in the horizontal field of view and no observed obstacle at camera height blocks its sightline. Treat unknown space as clear for now. In table W for d, give a call credit for (x, y) only if x is predicted visible, neither point is at the camera and their directions differ by more than $2\epsilon $ along the shorter arc. Set the angular allowance $\epsilon $ on separate calibration walks.

*Each ordered pair can leave several exits possible. A location tied between openings also pairs with itself, so a single surviving point can still leave the exit unresolved.*
$$ R_d=\{(x,y)\in S_d\times S_d\mid |b(x)\cup b(y)|>1\} \tag{2} $$


*For defined bearings, $\delta $ is the shorter circular distance. Camera a must have a predicted clear view of x. A positive reading there could exclude y even if y is hidden. Set W to zero if the camera coincides with either point.*
$$ W_a(x,y)=\mathbf{1}\!\left\{V_a(x)\ \land\ \delta\bigl(\theta_a(x),\theta_a(y)\bigr)>2\varepsilon\right\} \tag{3} $$

   - _Why:_ Two visible points may line up. Seeing x could exclude even a hidden y, so the reverse order can score differently. A point paired with itself always scores zero.
4. On development routes set a nonnegative integer m for allowed missed views and limits B on calls, recalls, new views, metres moved and questions. For each d try every order of distinct views, including doing nothing. If several descriptions remain and questions are enabled with quota left, reserve one call and one question for `Ask`. Every tool uses a call. Recall uses one recall without moving. Looking and revisiting each use a new view. Simulate only physical pose changes. Charge revisits and `Navigate` by shortest known paths. Check the plan, reservation and final move from the resulting pose via P to each possible exit separately. All must fit. Count each pair’s opportunities in W up to m + 1. Sort counts from low to high and prefer the larger count at the first difference. Break ties by fewer calls, then less travel including the return to P. Keep all tied best plans $P_{d}*$ and their first calls $F_{d}$. An empty plan or no feasible plan offers no call.

*Count opportunities for each ordered pair in sequence p, cap each count at m + 1 and sort from smallest to largest. Maximizing this list lexicographically favors backups for the weakest distinctions first.*
$$ C_d(p)=\operatorname{sort}_{\uparrow}\!\left(\left(\min\left\{m+1,\sum_{a\in p} W_a(x,y)\right\}\right)_{(x,y)\in R_d}\right) \tag{4} $$

   - _Why:_ This gives backups first to pairs with the fewest chances and leaves room to return and exit on the known map. A blocked path or the rest of the route can still exhaust resources.

### Shared views and clarification
*Try a common first view or ask when possible, then update the decision.*

5. If one exit is settled, check the actual remaining B and call `Navigate` for step 7 (Return along known paths to $P and\dots )$ if affordable. Otherwise record failure. If undecided, find the views common to all $F_{d}$ in I. Pick one for step 6 (Run the selected call) in fixed order by tool name, pose, heading and frame. If none is shared, even if no view remains, pay for `Ask` when multiple descriptions remain and asking is enabled and affordable. The script names only the preselected description. Keep only that description. A refusal keeps I unchanged and disables further questions. Check the exit again and replan. With one description disable questions. Stop unresolved if neither a shared view nor a question is available and the exit is still uncertain.

*For each description, take the first calls of all tied best plans after comparing coverage, calls and travel. An empty plan supplies no call. An unresolved exit and an empty intersection F trigger the clarification rule.*
$$ F_d=\{p_1\mid p\in\mathcal{P}_d^\star,\ |p|>0\},\qquad F=\bigcap_{d\in I}F_d \tag{5} $$

   - _Why:_ The first view can start a best affordable plan for every answer even if later views differ. The hidden preference cannot affect this choice before a reply.
6. Run the selected call, charge actual costs and retire the view even if it yields nothing. For each detailed description ask the frozen model for a box or unknown from that image alone. For exactly one valid box, convert its horizontal center to direction z using the actual camera pose. Keep points within $\epsilon $ of z along the shorter arc, including equality. Keep points at the camera as unknown. Missing, multiple or invalid boxes leave that description’s set intact. Update pose and map after motion. If blocked, charge the attempt, disable the failed segment and replan. After each return repeat the step 2 (Search earlier frames with the $same\dots )$ checks and rebuild the search if needed.

*Apply the bearing test only for a unique valid box with measured bearing z in the actual image. Keep points at camera center c without evaluating their bearing. Unknown readings preserve the full prior set for that description.*
$$ S'_d=\{x\in S_d\mid x=c\ \lor\ \delta\bigl(\theta_{\mathrm{obs}}(x),z_d\bigr)\leq\varepsilon\} \tag{6} $$

   - _Why:_ With correct projections, a reading within $\epsilon $ of x must lie more than $\epsilon $ from y if their actual directions differ by more than $2\epsilon . A$ planned view may miss. Pose errors and false detections can break this inference.

### Route execution and evaluation
*Check actual crossings and stops and compare question counts.*

7. Return along known paths to P and use the shared turn-and-forward controller to reach the chosen waypoint. With remaining B, every policy follows the remaining instruction by choosing the most likely floor waypoint or stop from the image. Log actual poses, stops and costs. Independent annotators use simulator geometry to check landmarks, openings crossed, ordered checkpoints and stopping regions. Only the evaluator sees these labels. Score one for crossing in order and stopping in the required region within budget. Count unresolved starts and early exhaustion as failures.
   - _Why:_ A chosen waypoint alone cannot establish a crossing or correct stop. Record completion and questions per start and check changed and unchanged exits in pairs. Within each prespecified held-out group average paired differences across variants of each fork, then weight forks equally.

