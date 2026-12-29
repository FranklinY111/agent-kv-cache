**PROCEED for X + P1/G1.** The combination clears the early novelty check. I found no paper learning whether to execute an identical proposed subtask inline, delegate it privately, or take a productive action and reconsider during a continuing user interaction. The testable delta is whether a policy can predict *where the private-context advantage over inline work changes sign after an observation*, then exploit it on unseen tasks at equal total cost.

**Closest work.** [MARGENT §3](https://arxiv.org/html/2612.33775v1) already branches from a common manager state, measures delegation value and distills shortest successes. Its alternative is terminal commitment on multiple-choice tasks, with three frozen role specialists. [What Do Additional Agents Buy? §4 and C.4](https://arxiv.org/html/2612.28759v1) already serializes identical prompts and tools in one context, following [OneFlow](https://arxiv.org/abs/2601.12307). [Mosaic](https://arxiv.org/html/2610.22174v1) trains subagent forking using changes in gold-answer predictability. [CLEAT](https://arxiv.org/abs/2610.12655) pairs ask/proceed trajectories. These preclude broad priority claims for each component.

**Strongest objection.** Gains could come entirely from planning, summarization, or clarifying. An apparent oracle that selects winners from single noisy continuations exaggerates learnability. [SearchHorizonBench](https://arxiv.org/abs/2610.34714) demonstrates the gap between predicting success and predicting incremental gain.

**Decisive pilot.** Sample prefixes independently of whether a model proposed delegation. Clone simulator, user and database state. Cross inline/private execution with now/after one useful question or read. Freeze the subgoal and matched tools within each pair, append new evidence symmetrically, and include zero-proposal direct execution. Repeat continuations with independent evaluation seeds. Use the same model, serialized calls, main-only writes and user contact, equal total budget including proposals, cache charges, handoff and merging. Benchmark against adapted AOrchestra, optimized direct, inline with compaction, and best fixed timing. Split by task family. Require held-out gains versus the best no-fork policy with identical clarification access. If clarification alone wins, report that finding.

**Information per pilot, descending**

- **A** — X, P1/G1, D2/G2. I would run these three, using blinded tuple repair on a subset to diagnose a null.
- **B** — P2, D1, G6. Valuable controls. [Preregistered handoffs](https://arxiv.org/abs/2612.04274) already tests full versus brief visibility and return formats.
- **C** — P3/G4, G8, G3, G7. Narrower diagnostics contingent on error prevalence.
- **D** — G5. Needs genuine asynchronous timing beyond the serialized benchmark.
