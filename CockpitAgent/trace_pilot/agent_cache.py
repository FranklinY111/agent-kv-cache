"""Agent-resident llama.cpp slots with LRU or workflow-aware replacement."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import inf
import time

from trace_pilot.context_engine import ContextEngine, elapsed, token_hash
from trace_pilot.engine import LocalEngine, common_prefix


AGENT_POLICIES = ("none", "lru", "kvflow")


@dataclass
class _Slot:
    client: LocalEngine
    agent: str | None = None
    public_ids: list[int] = field(default_factory=list)
    last_used: int = 0


class AgentSlotEngine:
    """A sequential workflow with exclusive use of the configured slots."""

    def __init__(self, port, slots):
        if slots < 1:
            raise ValueError("Agent cache requires at least one slot")
        self.context = ContextEngine(port)
        self.slots = [_Slot(LocalEngine(port, slot_id=i, tokenizer=self.context.tokenizer)) for i in range(slots)]
        self.step_index = 0

    def _select_slot(self, step, policy):
        if policy == "none":
            return self.slots[0]
        for slot in self.slots:
            if slot.agent == step.agent:
                return slot
        for slot in self.slots:
            if slot.agent is None:
                return slot
        # Evict the farthest upcoming agent. Use LRU for ties or for the LRU baseline.
        return max(self.slots, key=lambda slot: (step.distances.get(slot.agent, inf) if policy == "kvflow" else 0,
                                                 -slot.last_used))

    def plan_agent(self, step, messages, session, policy, *, grammar=None, max_tokens=96):
        if policy not in AGENT_POLICIES:
            raise ValueError(f"Unknown agent cache policy: {policy}")
        start = time.perf_counter()
        ids, public_ids, dropped = self.context.build(step.system, messages, max_tokens)
        build_ms = elapsed(start)

        slot = self._select_slot(step, policy)
        client = slot.client
        old_agent = slot.agent
        evicted = old_agent if policy != "none" and old_agent != step.agent else None
        other_session = client.session != session
        shared_n = common_prefix(slot.public_ids, public_ids)
        setup_start = time.perf_counter()
        trimmed = None

        try:
            if old_agent is None or (other_session and (policy == "none" or not shared_n)):
                client.reset(session)
            elif other_session:
                if common_prefix(client.previous, ids) > shared_n:
                    # Retain only the public intersection before handing the slot to another session.
                    # As in ContextEngine.prepare(), the sampled token is outside the resulting prompt KV.
                    trimmed = client.complete(public_ids[:shared_n], client.session, True, max_tokens=1)
                client.session = session

            setup_ms = elapsed(setup_start)
            q = client.complete(ids, session, policy != "none", grammar=grammar, max_tokens=max_tokens)
            if (other_session or public_ids != slot.public_ids) and q["cache_n"] > shared_n:
                raise RuntimeError("Agent slot reused KV beyond the shared public prefix")
        except Exception:
            slot.agent, slot.public_ids = None, []
            client.session, client.previous = None, []
            raise

        slot.agent, slot.public_ids = step.agent, public_ids
        self.step_index += 1
        slot.last_used = self.step_index
        trim_prefill_n = trimmed["prompt_n"] if trimmed else 0
        if q["cache_n"]:
            path = "agent_resident" if old_agent == step.agent and not other_session else "public_prefix"
        else:
            path = "full"

        q.update(agent=step.agent, steps=dict(step.distances), slot=client.slot_id, evicted_agent=evicted,
                 public_system=step.system, messages=deepcopy(messages), policy=policy,
                 public_hash=token_hash(public_ids), public_n=len(public_ids), private_n=len(ids) - len(public_ids),
                 public_cache_n=min(q["cache_n"], len(public_ids)), dropped_old_messages=dropped,
                 cache_path=path, switched_session=other_session, trimmed_public_n=shared_n if trimmed else 0,
                 trim_prefill_n=trim_prefill_n, trim_prefill_ms=trimmed["prompt_ms"] if trimmed else 0.0,
                 build_ms=build_ms, setup_ms=setup_ms,
                 end_to_end_ms=elapsed(start))
        q["effective_ttft_ms"] = (build_ms + setup_ms + q["wall_ms"] - q["query_ms"] + q["ttft_ms"]
                                  if q["ttft_ms"] is not None else None)
        return q
