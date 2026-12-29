Research brief. Inherit AOrchestra (I,C,T,M), same model M for the main experiment. Main problem: a direct tool-capable single LLM learns WHEN and HOW, within a user interaction, to allocate a temporary subagent, versus AOrchestra as principal baseline. Objective is success under cost or savings at equal success. In official τ²-bench v1.0.1 retail/airline/telecom text each business call is globally serialized. Main alone talks to user; fair comparison for mutations required. Never let models see gold tasks. Public official refs https://github.com/sierra-research/tau2-bench/tree/v1.0.1/data/tau2/domains. Retail train 0 and 1 check preferences for two items, same order with differing fallback.
Analytic lens execution receipt {"planned_shard_ids":["P","D"],"completed_shard_ids":["P","D"],"failed_shard_ids":[],"planned_unit_ids":["P1","P2","P3","D1","D2"],"covered_unit_ids":["P1","P2","P3","D1","D2"],"uncovered_unit_ids":[],"coverage_complete":true,"separate_generator":"G1-G8, /root/possibilities; native inherited model (no additional model selected)"}
Candidates consolidated (same mechanism merged, IDs preserved, no feasibility eliminations). Each has prior_work arXiv IDs and a so_what.
X  Train a shared policy on matched per-prefix continuations. At matched proposed subtask(s) phi, execute in current agent (same decomposition and self tools, shared history, evidence highlighted) or a private context with delegated subgoal and scoped evidence, or take an ordinary direct action/obtain information and reconsider later. Compare to a direct policy without proposal overhead as well. Use actual reward minus full-tree cost or constrained frontier to compare margins; allow zero children. Does delegating add anything after controlling for explicit planning, extra compute and delayed information? Neighbors 2602.03786 2605.06639 2609.00967 2612.28759 2609.09233. One HOW variant returns conditional evidence without deciding user-dependent alternatives. 
P1/G1  Delay delegation until one extra question or query may make it worthwhile vs never/now. 2609.24290 2610.12655. Timing option value.
P2  Learn selected evidence or full inherited context. 2610.08647 2602.03786. Loss of conditions vs duplicative work.
P3/G4 Filter/delay stale advice after dual-control user changes versus simple invalidation. 2610.00041 2506.07982. Errors from staleness.
D1 Resource and task structure sweep, compare equal-budget single, one-shot helper, iterative worker at same concurrency. 2612.28759 2512.08296. Autonomy vs compute.
D2/G2 Matched direct/tuple and manual or generated repair contrast under same state. 2605.14483 2609.00967. Failure caused by bad plan or no value in delegation?
G3 Blind verifier vs seeing candidate. 2609.20474. Anchoring effects on correction.
G5 Model overlap with user idle time. 2601.10560 2610.32429. Break-even delay in asynchronous deployment only.
G6 Save one call for first irreversible write vs early uncertainty. 2609.20474. Opportunity cost of early delegation.
G7 2 short action samples as trigger. 2609.00967. When can disagreement beat a depth heuristic after its cost?
G8 Agent returns a concrete policy counterexample vs open recommendation. 2609.20474. Reduced false corrections.
Other landscape arXiv IDs 2602.13262 SELFCEST, 2605.02801 survey, 2604.17009 ParaManager, 2606.09730 SearchSwarm, 2611.17041 LEAD-RL, 2511.21689 ToolOrchestra (inc. tau2), 2605.19099 DecisionBench (tau-bench), 2608.30661 SwarmBench, 2610.22869 MS-Eval, 2606.31174 ClawArena-Team, 2610.10263 coding concurrency, 2612.02273 read-only delegation, 2602.02276 Kimi K2.5, 2611.08905 permissions, 2606.05670 protocol, 2610.22174 Mosaic. No claim these are the only neighbors.
=== NOVELTY VERDICT LIMITS (these bound how you judge, never how widely you search) ===
Search exhaustively; judge calibrated. Two failures waste months equally:
passing an idea a published paper already contains, and killing a viable idea
because the territory has neighbors.
1. Proximity is information, not a verdict. Someone working nearby goes in the
   report; it is not by itself a reason to reject.
2. ABANDON has exactly one qualification: a specific published paper already
   contains this result — name that paper. No named paper, no ABANDON.
3. Crowded-but-deltaed is PROCEED: state the delta in one sentence a reviewer
   could verify. Thin or contested delta is PROCEED WITH CAUTION — say what
   would make it carry, not why it should die. CAUTION is not a safe middle:
   if you cannot name the specific thing that makes the delta thin, the
   verdict is PROCEED.
4. Concurrent or competing work is not a veto. That is a race — report it and
   let the user decide whether to run it.
5. A direct attack on a central problem is legitimate novelty when nobody has
   executed it well. "This area is hot" does not mean "this area is taken."
6. This check is an early gate, never the last one — more triage, pilots, or
   external review still stand between any idea and a paper, whatever order
   this run uses. A wrongly passed idea dies cheaply at one of them; a wrongly
   killed idea is never seen again. When torn between two verdicts, choose the
   more permissive one.
Say plainly when an idea clears the check. Do not manufacture overlap.
