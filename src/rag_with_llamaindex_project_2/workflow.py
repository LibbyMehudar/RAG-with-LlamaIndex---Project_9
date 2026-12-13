"""Stage B: the RAG pipeline as an event-driven LlamaIndex Workflow.

Flow:

    StartEvent
       │
    validate_input ──(invalid)──────────────────────────────► StopEvent
       │ QueryEvent
    retrieve
       │ RetrievedEvent
    rerank
       │ RankedEvent
    evaluate ──(no / weak results, attempts left)──► RewriteEvent
       │                                                │
       │                                           rewrite_query
       │                                                │ QueryEvent ──► retrieve ...
       ├──(no results, no attempts left)───────────────────► StopEvent
       │ SynthesizeEvent
    synthesize ──────────────────────────────────────────► StopEvent
"""

from __future__ import annotations

from llama_index.core.llms import ChatMessage
from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from pydantic import BaseModel, Field

from .config import get_llm
from .rag import (
    RERANK_TOP_N,
    format_sources,
    get_retriever,
    get_synthesizer,
    postprocess,
)

MIN_QUESTION_CHARS = 3
MAX_QUESTION_CHARS = 1000
CONFIDENT_SCORE = 0.5  # top rerank score below this = low confidence
MAX_REWRITES = 1  # how many extra searches from a different angle

NO_ANSWER = "לא נמצא מידע רלוונטי בתיעוד של הפרויקט."


# ---------- State: shared by all steps of one run ----------


class RAGState(BaseModel):
    question: str = ""
    rewrites: int = 0
    queries_tried: list[str] = Field(default_factory=list)


# ---------- Events: the data passed from one step to the next ----------


class QueryEvent(Event):
    query: str
    previous_nodes: list[NodeWithScore] = Field(default_factory=list)


class RetrievedEvent(Event):
    query: str
    nodes: list[NodeWithScore]
    previous_nodes: list[NodeWithScore] = Field(default_factory=list)


class RankedEvent(Event):
    nodes: list[NodeWithScore]


class RewriteEvent(Event):
    reason: str
    nodes: list[NodeWithScore]  # weak results, kept and merged after the next search


class SynthesizeEvent(Event):
    nodes: list[NodeWithScore]
    low_confidence: bool = False


REWRITE_PROMPT = (
    "A search in project documentation (Claude Code / GitHub Copilot md files about a "
    "Python expense-tracker CLI) returned weak results.\n"
    "Original question: {question}\n"
    "Queries already tried: {tried}\n"
    "Write ONE new search query from a different angle: use other wording, "
    "technical terms and English keywords (the docs are in Hebrew and English). "
    "Return only the query text."
)


def merge_nodes(*groups: list[NodeWithScore]) -> list[NodeWithScore]:
    """Union of node lists, keeping the highest score per node, best first."""
    best: dict[str, NodeWithScore] = {}
    for group in groups:
        for n in group:
            current = best.get(n.node.node_id)
            if current is None or (n.score or 0) > (current.score or 0):
                best[n.node.node_id] = n
    return sorted(best.values(), key=lambda n: n.score or 0, reverse=True)


class RAGWorkflow(Workflow):
    @step
    async def validate_input(
        self, ctx: Context[RAGState], ev: StartEvent
    ) -> QueryEvent | StopEvent:
        question = (ev.get("question") or "").strip()
        if len(question) < MIN_QUESTION_CHARS:
            return StopEvent(result="נא לכתוב שאלה (לפחות כמה מילים).")
        if len(question) > MAX_QUESTION_CHARS:
            return StopEvent(
                result=f"השאלה ארוכה מדי (מעל {MAX_QUESTION_CHARS} תווים). נא לקצר."
            )
        async with ctx.store.edit_state() as state:
            state.question = question
            state.queries_tried = [question]
        return QueryEvent(query=question)

    @step
    async def retrieve(self, ev: QueryEvent) -> RetrievedEvent:
        nodes = await get_retriever().aretrieve(ev.query)
        return RetrievedEvent(
            query=ev.query, nodes=nodes, previous_nodes=ev.previous_nodes
        )

    @step
    async def rerank(self, ctx: Context[RAGState], ev: RetrievedEvent) -> RankedEvent:
        # Rerank against the ORIGINAL question, also after a rewrite
        state = await ctx.store.get_state()
        nodes = postprocess(ev.nodes, state.question)
        return RankedEvent(nodes=merge_nodes(ev.previous_nodes, nodes)[:RERANK_TOP_N])

    @step
    async def evaluate(
        self, ctx: Context[RAGState], ev: RankedEvent
    ) -> SynthesizeEvent | RewriteEvent | StopEvent:
        state = await ctx.store.get_state()
        top_score = (ev.nodes[0].score or 0) if ev.nodes else 0
        can_retry = state.rewrites < MAX_REWRITES

        if not ev.nodes:
            if can_retry:
                return RewriteEvent(reason="no results", nodes=[])
            return StopEvent(result=NO_ANSWER)

        if top_score < CONFIDENT_SCORE:
            if can_retry:
                return RewriteEvent(
                    reason=f"low confidence ({top_score:.2f})", nodes=ev.nodes
                )
            return SynthesizeEvent(nodes=ev.nodes, low_confidence=True)

        return SynthesizeEvent(nodes=ev.nodes)

    @step
    async def rewrite_query(self, ctx: Context[RAGState], ev: RewriteEvent) -> QueryEvent:
        state = await ctx.store.get_state()
        # Cohere removed the "generate" (complete) API, so use chat
        prompt = REWRITE_PROMPT.format(
            question=state.question, tried=" | ".join(state.queries_tried)
        )
        response = await get_llm().achat([ChatMessage(role="user", content=prompt)])
        new_query = (response.message.content or "").strip().strip('"') or state.question
        async with ctx.store.edit_state() as s:
            s.rewrites += 1
            s.queries_tried.append(new_query)
        return QueryEvent(query=new_query, previous_nodes=ev.nodes)

    @step
    async def synthesize(self, ctx: Context[RAGState], ev: SynthesizeEvent) -> StopEvent:
        state = await ctx.store.get_state()
        response = await get_synthesizer().asynthesize(state.question, nodes=ev.nodes)
        text = str(response).strip()
        if not text or text.lower() == "empty response":
            return StopEvent(result=NO_ANSWER)

        parts = [text]
        if ev.low_confidence:
            parts.append(
                "⚠️ *רמת הביטחון בתשובה נמוכה: המקורות שנמצאו קשורים לשאלה רק באופן חלקי.*"
            )
        if len(state.queries_tried) > 1:
            parts.append("🔁 *חיפוש נוסף:* " + " | ".join(state.queries_tried[1:]))
        parts.append("**מקורות:**\n" + format_sources(ev.nodes))
        return StopEvent(result="\n\n".join(parts))


async def run_workflow(question: str, verbose: bool = False) -> str:
    workflow = RAGWorkflow(timeout=180, verbose=verbose)
    return str(await workflow.run(question=question))
