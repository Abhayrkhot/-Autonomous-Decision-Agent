"""Decision agent: input guardrails, the bounded tool loop, evaluation, persistence.

With a model provider configured the model chooses which tools to call, with which
arguments and in what order; otherwise the deterministic policy drives the same
loop. Either way the run is recorded step by step (tool, arguments, outcome,
observation, latency), so every decision can be audited and replayed.
"""

import asyncio
import time
from uuid import uuid4

from app.embeddings import Reranker
from app.evaluator import evaluate
from app.guardrails import validate_request
from app.knowledge import KnowledgeStore
from app.loop import Limits, Policy, run_loop
from app.models import AgentRequest, AgentResponse
from app.planner import ScriptedPolicy
from app.provider import PROMPT_VERSION, ModelPolicy
from app.search import Retriever
from app.storage import RunRecord, RunStore
from app.telemetry import AGENT_RUNS, AGENT_SECONDS, tracer
from app.tools import AgentContext, OutcomeHistory, ToolRegistry, default_registry


class DecisionAgent:
    def __init__(
        self,
        store: RunStore,
        registry: ToolRegistry | None = None,
        provider: ModelPolicy | None = None,
        knowledge: KnowledgeStore | None = None,
        history: OutcomeHistory | None = None,
        reranker: Reranker | None = None,
        limits: Limits | None = None,
        deadline: float = 90,
    ) -> None:
        if deadline <= 0:
            raise ValueError("Agent deadline must be positive")
        self.store, self.provider, self.history = store, provider, history
        self.retriever = Retriever(knowledge, reranker)
        self.registry = registry or default_registry()
        self.limits, self.deadline = limits or Limits(), deadline

    def policy(self, request: AgentRequest) -> Policy:
        return self.provider or ScriptedPolicy(request)

    async def run(
        self, request: AgentRequest, owner_id: str = "local"
    ) -> AgentResponse:
        mode = "model" if self.provider else "deterministic"
        started, outcome = time.perf_counter(), "error"
        with tracer.start_as_current_span("agent.run") as span:
            span.set_attribute("ada.agent_mode", mode)
            try:
                response = await self._run(request, owner_id)
                span.set_attribute("ada.run_id", str(response.run_id))
                span.set_attribute("ada.agent_steps", len(response.steps))
                outcome = "completed"
                return response
            finally:
                AGENT_RUNS.labels(mode, outcome).inc()
                AGENT_SECONDS.labels(mode).observe(time.perf_counter() - started)

    async def _run(self, request: AgentRequest, owner_id: str) -> AgentResponse:
        validate_request(request)
        context = AgentContext(request, owner_id, self.retriever, self.history)
        policy = self.policy(request)
        async with asyncio.timeout(self.deadline):
            result = await run_loop(policy, context, self.registry, self.limits)
        decision = result.decision
        retrieved = sorted(
            context.evidence.values(), key=lambda item: (-item.score, item.document_id)
        )
        generation = (
            {
                "model": self.provider.model,
                "prompt_version": PROMPT_VERSION,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "turns": result.turns,
                # No provider price schedule is assumed; cost is intentionally not fabricated.
                "cost_usd": None,
            }
            if self.provider
            else None
        )
        response = AgentResponse(
            run_id=uuid4(),
            interpreted_objective=request.objective,
            plan=decision.plan,
            recommended_action=decision.action,
            message=decision.message,
            follow_up=decision.follow_up,
            retrieved_context=retrieved,
            steps=result.steps,
            policy=policy.name,
            generation=generation,
            citations=decision.citations,
            evaluation=evaluate(request.objective, decision.message, retrieved),
        )
        await self.store.save(
            RunRecord(owner_id=owner_id, request=request, response=response)
        )
        return response
